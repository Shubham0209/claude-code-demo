# Knowledge Graphs with Graphiti

Guide to building temporal knowledge graphs for agentic RAG using Graphiti and Neo4j.

## Overview

Knowledge graphs complement vector search by:
- **Capturing relationships**: How entities connect (companies, people, technologies)
- **Temporal facts**: Track how information evolves over time
- **Multi-hop reasoning**: Follow relationships across multiple steps
- **Structured queries**: Answer specific factual questions

## Graphiti Architecture

Graphiti uses an **episode-based** approach:
- **Episode**: A piece of content added to the graph (document chunk, conversation turn)
- **Entity Extraction**: LLM identifies entities mentioned in episode
- **Relationship Building**: LLM creates edges between entities
- **Temporal Validity**: Facts have validity windows (valid_at, invalid_at)

### Episode Structure

```python
await graphiti.add_episode(
    name="episode_001",
    episode_body="OpenAI released GPT-4 in March 2023.",
    source=EpisodeType.text,
    source_description="Technical blog post",
    reference_time=datetime(2023, 3, 14, tzinfo=timezone.utc)
)
```

This creates:
- **Entity nodes**: "OpenAI", "GPT-4"
- **Relationship edges**: "OpenAI RELEASED GPT-4"
- **Temporal facts**: Valid from March 2023

## Setup and Initialization

```python
import os
from graphiti_core import Graphiti
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_client import OpenAIClient
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient

class GraphitiClient:
    """Manages Graphiti knowledge graph operations."""

    def __init__(self):
        # Neo4j configuration
        self.neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.neo4j_user = os.getenv("NEO4J_USER", "neo4j")
        self.neo4j_password = os.getenv("NEO4J_PASSWORD")

        # LLM configuration
        llm_config = LLMConfig(
            api_key=os.getenv("LLM_API_KEY"),
            model=os.getenv("LLM_CHOICE", "gpt-4-turbo-preview"),
            small_model=os.getenv("LLM_CHOICE"),
            base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
        )

        # Embedding configuration
        embedding_config = OpenAIEmbedderConfig(
            api_key=os.getenv("EMBEDDING_API_KEY"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
            embedding_dim=int(os.getenv("VECTOR_DIMENSION", "1536")),
            base_url=os.getenv("EMBEDDING_BASE_URL")
        )

        # Create clients
        llm_client = OpenAIClient(config=llm_config)
        embedder = OpenAIEmbedder(config=embedding_config)

        # Initialize Graphiti
        self.graphiti = Graphiti(
            self.neo4j_uri,
            self.neo4j_user,
            self.neo4j_password,
            llm_client=llm_client,
            embedder=embedder,
            cross_encoder=OpenAIRerankerClient(client=llm_client, config=llm_config)
        )

    async def initialize(self):
        """Build indices and constraints."""
        await self.graphiti.build_indices_and_constraints()
```

## Adding Episodes

### From Document Chunks

```python
from datetime import datetime, timezone

async def ingest_document_to_graph(
    document_id: str,
    chunks: List[str],
    source: str
):
    """Add document chunks as episodes."""
    for i, chunk_content in enumerate(chunks):
        episode_id = f"{document_id}_chunk_{i}"

        await graphiti.add_episode(
            name=episode_id,
            episode_body=chunk_content,
            source=EpisodeType.text,
            source_description=source,
            reference_time=datetime.now(timezone.utc)
        )

# Usage
await ingest_document_to_graph(
    document_id="doc_001",
    chunks=["OpenAI released GPT-4...", "The model shows improvements..."],
    source="research_paper.pdf"
)
```

### Batch Processing

```python
async def batch_add_episodes(episodes: List[Dict]):
    """Add multiple episodes efficiently."""
    for episode in episodes:
        await graphiti.add_episode(
            name=episode['id'],
            episode_body=episode['content'],
            source=EpisodeType.text,
            source_description=episode['source'],
            reference_time=episode['timestamp']
        )
```

## Searching the Graph

### Basic Search

```python
async def search_knowledge_graph(query: str) -> List[Dict]:
    """Search for facts in the knowledge graph."""
    results = await graphiti.search(query)

    return [
        {
            "fact": result.fact,
            "uuid": str(result.uuid),
            "valid_at": str(result.valid_at) if result.valid_at else None,
            "invalid_at": str(result.invalid_at) if result.invalid_at else None,
        }
        for result in results
    ]

# Usage
results = await search_knowledge_graph("What companies use TensorFlow?")
for fact in results:
    print(f"Fact: {fact['fact']}")
    print(f"Valid from: {fact['valid_at']}")
```

### Entity Relationships

```python
async def get_entity_relationships(entity_name: str) -> Dict:
    """Get relationships for a specific entity."""
    query = f"relationships involving {entity_name}"
    results = await graphiti.search(query)

    facts = []
    for result in results:
        if entity_name.lower() in result.fact.lower():
            facts.append({
                "fact": result.fact,
                "uuid": str(result.uuid),
                "valid_at": str(result.valid_at)
            })

    return {
        "central_entity": entity_name,
        "related_facts": facts
    }

# Usage
relationships = await get_entity_relationships("Google")
```

### Temporal Queries

```python
async def get_entity_timeline(
    entity_name: str,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None
) -> List[Dict]:
    """Get timeline of facts for an entity."""
    query = f"timeline history of {entity_name}"
    results = await graphiti.search(query)

    timeline = []
    for result in results:
        timeline.append({
            "fact": result.fact,
            "valid_at": str(result.valid_at) if result.valid_at else None,
            "invalid_at": str(result.invalid_at) if result.invalid_at else None
        })

    # Sort by valid_at
    timeline.sort(key=lambda x: x.get('valid_at') or '', reverse=True)

    return timeline

# Usage
timeline = await get_entity_timeline("Microsoft", start_date=datetime(2023, 1, 1))
```

## Integration with Vector Search

Combine graph search with vector search for comprehensive results:

```python
async def agentic_search(query: str):
    """Combine vector and graph search."""
    # Vector search for semantic similarity
    vector_results = await vector_search(query, limit=10)

    # Graph search for relationships
    graph_results = await search_knowledge_graph(query)

    return {
        "vector_results": vector_results,
        "graph_results": graph_results,
        "query": query
    }
```

## When to Use Knowledge Graphs

### ✅ Use When:

1. **Entity Relationships Matter**
   - "Which companies use TensorFlow?"
   - "How are OpenAI and Microsoft connected?"

2. **Temporal Information**
   - "When was GPT-4 released?"
   - "How has the technology evolved?"

3. **Multi-hop Reasoning**
   - "What technologies do Google's partners use?"
   - Follow relationships across multiple steps

4. **Factual Queries**
   - "Who founded OpenAI?"
   - "What is the relationship between X and Y?"

### ❌ Don't Use When:

1. **Simple Semantic Search**
   - "What is machine learning?" → Use vector search

2. **No Clear Entities**
   - Abstract concepts, general explanations

3. **Real-time Requirements**
   - Graph building adds latency during ingestion

4. **Small Document Sets**
   - Overhead not justified for < 100 documents

## Best Practices

1. **Chunk Before Adding**: Don't add entire documents as single episodes
2. **Meaningful Timestamps**: Use document creation date, not ingestion date
3. **Source Tracking**: Include source_description for provenance
4. **Batch Processing**: Group episodes for efficiency
5. **Monitor LLM Costs**: Entity extraction uses LLM API calls
6. **Tune for Domain**: Graphiti works best with factual, entity-rich content

## Performance Considerations

```python
# Good: Batch episodes
episodes = [prepare_episode(chunk) for chunk in chunks]
for episode in episodes:
    await graphiti.add_episode(**episode)

# Better: Process in batches with delays
for i in range(0, len(episodes), 10):
    batch = episodes[i:i+10]
    for episode in batch:
        await graphiti.add_episode(**episode)
    await asyncio.sleep(1)  # Rate limiting
```

## Next Steps

- **Agent Integration**: Use graph search in agent tools (see `05-agent-patterns.md`)
- **Search Strategies**: Combine with vector search (see `06-search-strategies.md`)
