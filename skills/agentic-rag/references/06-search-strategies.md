# Search Strategies for RAG

Guide to implementing vector, graph, and hybrid search strategies for RAG systems.

## Search Strategy Comparison

| Strategy | Best For | Latency | Accuracy | Cost |
|----------|----------|---------|----------|------|
| **Vector** | Conceptual questions | Fast (50-100ms) | High for semantic | Low |
| **Graph** | Entity relationships | Medium (100-200ms) | High for facts | Medium (LLM) |
| **Hybrid** | Comprehensive coverage | Medium (100-150ms) | Highest | Low |
| **Full-Text** | Exact keyword matches | Very Fast (20-50ms) | Medium | Very Low |

## Vector Search

### Implementation

```python
async def vector_search(
    embedding: List[float],
    limit: int = 10
) -> List[Dict[str, Any]]:
    """
    Perform vector similarity search using cosine distance.

    Args:
        embedding: Query embedding vector
        limit: Maximum results

    Returns:
        List of matching chunks ordered by similarity
    """
    async with db_pool.acquire() as conn:
        # PostgreSQL vector format: '[1.0,2.0,3.0]'
        embedding_str = '[' + ','.join(map(str, embedding)) + ']'

        results = await conn.fetch(
            "SELECT * FROM match_chunks($1::vector, $2)",
            embedding_str,
            limit
        )

        return [
            {
                "chunk_id": row["chunk_id"],
                "content": row["content"],
                "similarity": row["similarity"],
                "document_title": row["document_title"],
                "document_source": row["document_source"]
            }
            for row in results
        ]
```

### SQL Function

```sql
CREATE OR REPLACE FUNCTION match_chunks(
    query_embedding vector(1536),
    match_count INT DEFAULT 10
)
RETURNS TABLE (
    chunk_id UUID,
    document_id UUID,
    content TEXT,
    similarity FLOAT,
    metadata JSONB,
    document_title TEXT,
    document_source TEXT
)
AS $$
BEGIN
    RETURN QUERY
    SELECT
        c.id,
        c.document_id,
        c.content,
        1 - (c.embedding <=> query_embedding) AS similarity,
        c.metadata,
        d.title,
        d.source
    FROM chunks c
    JOIN documents d ON c.document_id = d.id
    WHERE c.embedding IS NOT NULL
    ORDER BY c.embedding <=> query_embedding
    LIMIT match_count;
END;
$$ LANGUAGE plpgsql;
```

### Distance Metrics

```sql
-- Cosine distance (recommended for normalized embeddings)
ORDER BY c.embedding <=> query_embedding

-- L2 distance (Euclidean)
ORDER BY c.embedding <-> query_embedding

-- Inner product (for non-normalized embeddings)
ORDER BY c.embedding <#> query_embedding
```

## Hybrid Search

Combines vector similarity with full-text search:

### Implementation

```python
async def hybrid_search(
    embedding: List[float],
    query_text: str,
    limit: int = 10,
    text_weight: float = 0.3
) -> List[Dict[str, Any]]:
    """
    Perform hybrid search (vector + keyword).

    Args:
        embedding: Query embedding
        query_text: Query text for keyword search
        limit: Maximum results
        text_weight: Weight for text similarity (0-1)

    Returns:
        List of chunks ordered by combined score
    """
    async with db_pool.acquire() as conn:
        embedding_str = '[' + ','.join(map(str, embedding)) + ']'

        results = await conn.fetch(
            "SELECT * FROM hybrid_search($1::vector, $2, $3, $4)",
            embedding_str,
            query_text,
            limit,
            text_weight
        )

        return [
            {
                "chunk_id": row["chunk_id"],
                "content": row["content"],
                "combined_score": row["combined_score"],
                "vector_similarity": row["vector_similarity"],
                "text_similarity": row["text_similarity"],
                "document_title": row["document_title"]
            }
            for row in results
        ]
```

### SQL Function

```sql
CREATE OR REPLACE FUNCTION hybrid_search(
    query_embedding vector(1536),
    query_text TEXT,
    match_count INT DEFAULT 10,
    text_weight FLOAT DEFAULT 0.3
)
RETURNS TABLE (
    chunk_id UUID,
    document_id UUID,
    content TEXT,
    combined_score FLOAT,
    vector_similarity FLOAT,
    text_similarity FLOAT,
    metadata JSONB,
    document_title TEXT,
    document_source TEXT
)
AS $$
BEGIN
    RETURN QUERY
    WITH vector_results AS (
        SELECT
            c.id AS chunk_id,
            c.document_id,
            c.content,
            1 - (c.embedding <=> query_embedding) AS vector_sim,
            c.metadata,
            d.title AS doc_title,
            d.source AS doc_source
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        WHERE c.embedding IS NOT NULL
    ),
    text_results AS (
        SELECT
            c.id AS chunk_id,
            c.document_id,
            c.content,
            ts_rank_cd(
                to_tsvector('english', c.content),
                plainto_tsquery('english', query_text)
            ) AS text_sim,
            c.metadata,
            d.title AS doc_title,
            d.source AS doc_source
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        WHERE to_tsvector('english', c.content)
            @@ plainto_tsquery('english', query_text)
    )
    SELECT
        COALESCE(v.chunk_id, t.chunk_id),
        COALESCE(v.document_id, t.document_id),
        COALESCE(v.content, t.content),
        (COALESCE(v.vector_sim, 0) * (1 - text_weight) +
         COALESCE(t.text_sim, 0) * text_weight) AS combined_score,
        COALESCE(v.vector_sim, 0),
        COALESCE(t.text_sim, 0),
        COALESCE(v.metadata, t.metadata),
        COALESCE(v.doc_title, t.doc_title),
        COALESCE(v.doc_source, t.doc_source)
    FROM vector_results v
    FULL OUTER JOIN text_results t ON v.chunk_id = t.chunk_id
    ORDER BY combined_score DESC
    LIMIT match_count;
END;
$$ LANGUAGE plpgsql;
```

## Graph Search

```python
async def graph_search(query: str) -> List[Dict[str, Any]]:
    """
    Search knowledge graph for facts and relationships.

    Args:
        query: Natural language query

    Returns:
        List of facts with temporal information
    """
    results = await graphiti.search(query)

    return [
        {
            "fact": result.fact,
            "uuid": str(result.uuid),
            "valid_at": str(result.valid_at) if result.valid_at else None,
            "invalid_at": str(result.invalid_at) if result.invalid_at else None
        }
        for result in results
    ]
```

## Search Strategy Decision Tree

```python
def choose_search_strategy(query: str) -> str:
    """
    Choose optimal search strategy based on query.

    Returns:
        'vector', 'graph', or 'hybrid'
    """
    query_lower = query.lower()

    # Entity relationship indicators
    relationship_keywords = ['relationship', 'connect', 'between', 'partner', 'work with']
    if any(kw in query_lower for kw in relationship_keywords):
        return 'graph'

    # Temporal indicators
    temporal_keywords = ['when', 'timeline', 'history', 'evolution', 'released']
    if any(kw in query_lower for kw in temporal_keywords):
        return 'graph'

    # Factual indicators
    factual_keywords = ['who', 'founded', 'created', 'ceo', 'headquarters']
    if any(kw in query_lower for kw in factual_keywords):
        return 'graph'

    # Specific term indicators (hybrid for exact + semantic)
    if '"' in query:  # Quoted terms
        return 'hybrid'

    # Default to vector for conceptual questions
    return 'vector'
```

## Reranking

Improve search quality with reranking:

```python
async def search_with_reranking(
    query: str,
    initial_k: int = 50,
    final_k: int = 10
) -> List[Dict]:
    """
    Search with two-stage retrieval and reranking.

    Args:
        query: Search query
        initial_k: Initial candidates to retrieve
        final_k: Final results after reranking

    Returns:
        Reranked results
    """
    # Stage 1: Fast retrieval
    candidates = await vector_search(query, limit=initial_k)

    # Stage 2: Reranking with cross-encoder
    from sentence_transformers import CrossEncoder

    reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

    # Compute relevance scores
    pairs = [[query, c["content"]] for c in candidates]
    scores = reranker.predict(pairs)

    # Sort by reranking scores
    reranked = [
        {**cand, "rerank_score": float(score)}
        for cand, score in zip(candidates, scores)
    ]
    reranked.sort(key=lambda x: x["rerank_score"], reverse=True)

    return reranked[:final_k]
```

## Performance Benchmarks

Typical latencies on 100K chunks:

```
Vector Search (no reranking):  50-100ms
Hybrid Search:                  100-150ms
Graph Search:                   100-200ms
Vector + Reranking:             150-250ms
Combined (vector + graph):      150-300ms
```

## Best Practices

1. **Use vector search by default**: Fast and works for most queries
2. **Add hybrid for specific terms**: When keywords matter
3. **Use graph for relationships**: Entity-centric queries
4. **Combine strategies**: Let agent choose based on query
5. **Implement caching**: Cache frequent queries
6. **Monitor latency**: Set timeouts for each search type
7. **Use reranking**: For critical applications requiring highest quality

## Next Steps

- **Agent Integration**: Use in agent tools (see `05-agent-patterns.md`)
- **API Endpoints**: Expose via FastAPI (see `07-api-implementation.md`)
