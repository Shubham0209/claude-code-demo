---
name: agentic-rag
description: |
  Comprehensive guide for building production-ready agentic RAG (Retrieval Augmented Generation)
  pipelines with knowledge graphs. Combines Docling document extraction, HybridChunker, Pydantic AI
  agents, vector search (Postgres/pgvector), and knowledge graphs (Neo4j/Graphiti). Supports multiple
  document formats (PDF, DOCX, PPTX, XLSX, HTML, audio), sophisticated multi-tool agents, and
  streaming FastAPI endpoints.

triggers:
  - "build a RAG system"
  - "create agentic RAG"
  - "implement knowledge graph"
  - "setup vector search"
  - "extract documents with Docling"
  - "create intelligent chunking"
  - "build multi-tool agent"
  - "implement hybrid search"
  - "setup streaming API"

tags:
  - RAG
  - agents
  - knowledge-graph
  - vector-search
  - document-extraction
  - pydantic-ai
  - docling
  - graphiti
  - fastapi

version: "1.0.0"
---

# Agentic RAG with Knowledge Graphs

Build sophisticated RAG systems that combine semantic search, knowledge graphs, and intelligent agents to answer complex queries over your documents.

## What is Agentic RAG?

**Traditional RAG**: Document → Chunks → Embeddings → Vector Search → LLM Response

**Agentic RAG**: Documents → Intelligent Chunking → Dual Storage (Vectors + Knowledge Graph) → Multi-Tool Agent → Streaming Response

The agent can:
- Choose between vector search, graph search, or hybrid search
- Retrieve full documents when needed
- Explore entity relationships in the knowledge graph
- Access temporal information and fact evolution
- Make multi-hop reasoning over structured and unstructured data

## When to Use This Skill

### Use Cases
- **Complex Q&A Systems**: Multi-hop questions requiring reasoning over documents
- **Knowledge Base Analysis**: Exploring relationships between entities (companies, people, technologies)
- **Research Assistants**: Combining semantic similarity with factual relationships
- **Document Intelligence**: Extract, chunk, and query multiple document formats
- **Temporal Analysis**: Track how information evolves over time

### When NOT to Use
- **Simple search**: Use basic vector search if you only need similarity matching
- **Static documents**: Use traditional RAG if your documents don't have entities/relationships
- **Real-time constraints**: Knowledge graph building adds latency during ingestion

## Architecture Decision Tree

```
Start
│
├─ Simple RAG (Postgres only)
│  └─ Use when: Basic semantic search, < 10k docs, no relationships
│
├─ Enhanced RAG (Postgres + HybridChunker)
│  └─ Use when: Complex docs (PDFs, presentations), need structure preservation
│
└─ Full Agentic RAG (Postgres + Neo4j + Multi-tool Agent)
   └─ Use when: Entity relationships matter, temporal data, complex reasoning
```

## Prerequisites

- Python 3.10+
- Postgres 16+ with pgvector extension
- Neo4j 5+ (for knowledge graph)
- OpenAI-compatible LLM API (OpenAI, Ollama, OpenRouter, etc.)
- OpenAI-compatible embedding API

## Quick Start

### 5-Minute Setup: Basic RAG

Minimal RAG without knowledge graph:

```bash
# 1. Install dependencies
pip install pydantic-ai docling fastapi uvicorn asyncpg openai

# 2. Setup Postgres with pgvector
python scripts/setup-postgres.py

# 3. Create .env file
cp assets/templates/.env.template .env
# Edit .env with your API keys and database URL

# 4. Run basic RAG example
python assets/examples/basic-rag.py
```

This gives you:
- Document extraction with Docling (PDF, DOCX, etc.)
- HybridChunker for intelligent splitting
- Vector search in Postgres
- Simple Pydantic AI agent

### 15-Minute Setup: Full Agentic RAG

Complete system with knowledge graph:

```bash
# 1. Install full dependencies
pip install pydantic-ai docling fastapi uvicorn asyncpg neo4j graphiti-core openai transformers

# 2. Start databases with Docker
docker-compose -f assets/templates/docker-compose.yml up -d

# 3. Setup databases
python scripts/setup-postgres.py
python scripts/setup-neo4j.py

# 4. Test connections
python scripts/test-connections.py

# 5. Run ingestion
python assets/examples/full-agentic-rag.py --mode ingest --input ./my_docs/

# 6. Start API server
python assets/examples/full-agentic-rag.py --mode serve
```

This gives you:
- Multi-format document extraction (PDF, DOCX, PPTX, XLSX, HTML, audio)
- Dual storage: Postgres (vectors) + Neo4j (knowledge graph)
- 8-tool Pydantic AI agent
- FastAPI with streaming responses
- Session management

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                      INGESTION PIPELINE                      │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  Documents (PDF, DOCX, PPTX, XLSX, HTML, Audio)             │
│       ↓                                                       │
│  Docling DocumentConverter                                   │
│       ↓                                                       │
│  HybridChunker (token-aware, structure-preserving)          │
│       ↓                                                       │
│  Generate Embeddings                                         │
│       ↓                                                       │
│  ┌─────────────┐              ┌─────────────┐              │
│  │  Postgres   │              │    Neo4j    │              │
│  │  (Vectors)  │              │  (Graphiti) │              │
│  └─────────────┘              └─────────────┘              │
│                                                               │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                      QUERY PIPELINE                          │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  User Query                                                   │
│       ↓                                                       │
│  Pydantic AI Agent (8 Tools)                                │
│       ├─ vector_search: Semantic similarity                  │
│       ├─ graph_search: Entity relationships & facts          │
│       ├─ hybrid_search: Combined vector + text               │
│       ├─ get_document: Full document retrieval               │
│       ├─ list_documents: Browse available docs               │
│       ├─ get_entity_relationships: Explore connections       │
│       ├─ get_entity_timeline: Temporal facts                 │
│       └─ [custom tools]                                      │
│       ↓                                                       │
│  Agent selects tools & reasons over results                  │
│       ↓                                                       │
│  Streaming Response (FastAPI SSE)                            │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

### Component Selection Matrix

| Component | Minimal RAG | Basic RAG | Full Agentic RAG |
|-----------|-------------|-----------|------------------|
| Docling | ✓ | ✓ | ✓ |
| HybridChunker | - | ✓ | ✓ |
| Postgres/pgvector | ✓ | ✓ | ✓ |
| Neo4j/Graphiti | - | - | ✓ |
| Multi-tool Agent | - | ✓ | ✓ |
| FastAPI Streaming | - | - | ✓ |
| Session Management | - | - | ✓ |

## Document Extraction

Docling provides unified document conversion across formats:

```python
from docling.document_converter import DocumentConverter

converter = DocumentConverter()
result = converter.convert("document.pdf")

# Export to markdown with structure preserved
markdown = result.document.export_to_markdown()
```

### Supported Formats

- **PDF**: Full layout analysis, tables, images, formulas
- **DOCX/DOC**: Word documents with formatting
- **PPTX/PPT**: Presentations with slide structure
- **XLSX/XLS**: Spreadsheets with table detection
- **HTML**: Web pages with link preservation
- **Images**: OCR for PNG, JPG (with proper backend)
- **Audio**: Transcription with Whisper ASR (MP3, WAV, M4A, FLAC)

### Audio Transcription Example

```python
from docling.document_converter import DocumentConverter, AudioFormatOption
from docling.datamodel.pipeline_options import AsrPipelineOptions
from docling.datamodel import asr_model_specs
from docling.datamodel.base_models import InputFormat
from docling.pipeline.asr_pipeline import AsrPipeline

# Configure Whisper ASR
pipeline_options = AsrPipelineOptions()
pipeline_options.asr_options = asr_model_specs.WHISPER_TURBO

converter = DocumentConverter(
    format_options={
        InputFormat.AUDIO: AudioFormatOption(
            pipeline_cls=AsrPipeline,
            pipeline_options=pipeline_options,
        )
    }
)

result = converter.convert("audio.mp3")
transcript = result.document.export_to_markdown()
```

**Reference**: See `references/01-document-extraction.md` for detailed patterns and error handling.

## Chunking Strategy

### HybridChunker (Recommended)

Token-aware chunking that respects document structure:

```python
from docling.chunking import HybridChunker
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
chunker = HybridChunker(
    tokenizer=tokenizer,
    max_tokens=512,
    merge_peers=True
)

# Chunk the DoclingDocument
chunks = list(chunker.chunk(dl_doc=docling_document))

# Get contextualized text (includes heading hierarchy)
for chunk in chunks:
    contextualized_text = chunker.contextualize(chunk=chunk)
```

**Benefits**:
- **Token-precise**: Uses actual tokenizer, not character estimates
- **Structure-aware**: Preserves headings, sections, tables, code blocks
- **Contextualized**: Chunks include heading hierarchy for better retrieval
- **Semantic boundaries**: Respects paragraphs and logical breaks

### SimpleChunker (Fallback)

Fast paragraph-based chunking for simple documents:

```python
from chunker import SimpleChunker, ChunkingConfig

config = ChunkingConfig(
    chunk_size=1000,
    chunk_overlap=200,
    use_semantic_splitting=False
)
chunker = SimpleChunker(config)
chunks = await chunker.chunk_document(content, title, source)
```

**Use when**: Speed is critical, simple text documents, or HybridChunker fails.

### Decision Matrix

| Factor | HybridChunker | SimpleChunker |
|--------|---------------|---------------|
| Document structure | ✓ Preserved | ✗ Lost |
| Token precision | ✓ Exact | ~ Estimated |
| Heading context | ✓ Included | ✗ Not included |
| Speed | Fast | Faster |
| Dependencies | Transformers | None |
| Best for | PDFs, DOCX, complex docs | Plain text, markdown |

**Reference**: See `references/03-chunking-strategies.md` for implementation details and benchmarks.

## Database Setup

### Postgres with pgvector

```bash
# Using Docker
docker run -d \
  --name postgres-rag \
  -e POSTGRES_PASSWORD=yourpassword \
  -e POSTGRES_DB=rag_db \
  -p 5432:5432 \
  pgvector/pgvector:pg16

# Or use the setup script
python scripts/setup-postgres.py --database-url "postgresql://user:pass@localhost/rag_db"
```

The schema includes:
- `documents`: Store document metadata and content
- `chunks`: Store chunks with embeddings (vector(1536))
- `sessions`: Manage conversation sessions
- `messages`: Store chat history
- `match_chunks()`: Vector similarity search function
- `hybrid_search()`: Combined vector + text search function

**Reference**: See `references/02-database-setup.md` for full schema and optimization tips.

### Neo4j with Graphiti

```bash
# Using Docker
docker run -d \
  --name neo4j-rag \
  -e NEO4J_AUTH=neo4j/yourpassword \
  -p 7474:7474 -p 7687:7687 \
  neo4j:5

# Initialize Graphiti
python scripts/setup-neo4j.py --neo4j-uri bolt://localhost:7687
```

Graphiti provides:
- **Episode-based architecture**: Each document chunk becomes an episode
- **Automatic entity extraction**: LLM identifies entities and relationships
- **Temporal facts**: Track how information evolves over time
- **Semantic search**: Find facts using natural language queries

**Reference**: See `references/02-database-setup.md` and `references/04-knowledge-graphs.md`.

## Building the Agent

### Pydantic AI Agent Structure

```python
from pydantic_ai import Agent, RunContext
from dataclasses import dataclass

@dataclass
class AgentDependencies:
    session_id: str
    user_id: Optional[str] = None

agent = Agent(
    model,
    deps_type=AgentDependencies,
    system_prompt="You are a helpful research assistant..."
)

@agent.tool
async def vector_search(ctx: RunContext[AgentDependencies], query: str, limit: int = 10):
    """
    Search for relevant information using semantic similarity.
    """
    # Implementation
    return results
```

### The 8-Tool Agent Pattern

Full agentic RAG uses 8 specialized tools:

1. **vector_search**: Semantic similarity search across chunks
2. **graph_search**: Query knowledge graph for facts and relationships
3. **hybrid_search**: Combined vector + keyword search
4. **get_document**: Retrieve complete document by ID
5. **list_documents**: Browse available documents
6. **get_entity_relationships**: Explore entity connections in graph
7. **get_entity_timeline**: Get temporal evolution of facts
8. **[Custom tools]**: Add domain-specific tools as needed

**Key Pattern**: Each tool has a clear docstring that tells the agent when to use it:

```python
@agent.tool
async def graph_search(ctx: RunContext[AgentDependencies], query: str):
    """
    Search the knowledge graph for facts and relationships.

    Best for finding specific facts, relationships between
    companies/people/technologies, and time-based information.
    """
    # Implementation
```

**Reference**: See `references/05-agent-patterns.md` for complete implementation.

## Search Strategies

### Vector Search: Semantic Similarity

Best for: Finding conceptually similar content

```sql
SELECT
    c.content,
    1 - (c.embedding <=> query_embedding) AS similarity,
    d.title
FROM chunks c
JOIN documents d ON c.document_id = d.id
ORDER BY c.embedding <=> query_embedding
LIMIT 10;
```

### Graph Search: Relationships & Facts

Best for: Entity relationships, temporal facts, specific information

```python
results = await graphiti.search("relationships involving Google")
# Returns structured facts with temporal validity
```

### Hybrid Search: Combined Approach

Best for: Comprehensive results combining semantic + keyword matching

```sql
-- Combines vector similarity with text matching using pg_trgm
SELECT
    chunk_id,
    content,
    (vector_sim * (1 - text_weight) + text_sim * text_weight) AS score
FROM (
    -- Vector results + Text results with full-text search
) ORDER BY score DESC;
```

### When to Use Each Strategy

| Query Type | Strategy | Reason |
|------------|----------|--------|
| "What is machine learning?" | Vector | Conceptual understanding |
| "Companies that use TensorFlow" | Graph | Entity relationships |
| "TensorFlow 2.0 release" | Hybrid | Specific + semantic |
| "How does X work?" | Vector | Conceptual explanation |
| "Who founded OpenAI?" | Graph | Factual relationship |
| "Python performance tips" | Hybrid | Keyword + context |

**Reference**: See `references/06-search-strategies.md` for algorithms and benchmarks.

## Implementation Patterns

### Pattern 1: Basic RAG (No Knowledge Graph)

**Use when**: Simple Q&A, no entity relationships needed

```python
# Ingest documents
documents = extract_documents_with_docling(directory)
chunks = chunk_with_hybrid_chunker(documents)
embeddings = generate_embeddings(chunks)
store_in_postgres(chunks, embeddings)

# Query
@agent.tool
async def search(query: str):
    results = await vector_search(query)
    return results
```

**Time to implement**: 2-3 hours
**Complexity**: Low
**Use cases**: Documentation Q&A, simple search

### Pattern 2: Agentic RAG with Tools

**Use when**: Need multiple search strategies, no knowledge graph

```python
# Add multiple tools to agent
@agent.tool
async def vector_search(query): ...

@agent.tool
async def hybrid_search(query): ...

@agent.tool
async def get_document(doc_id): ...

# Agent chooses appropriate tool
result = await agent.run("Find documents about X")
```

**Time to implement**: 4-6 hours
**Complexity**: Medium
**Use cases**: Research assistants, complex Q&A

### Pattern 3: Full Agentic RAG with Knowledge Graph

**Use when**: Entity relationships matter, temporal data, complex reasoning

```python
# Ingest to both stores
for document in documents:
    # Store in Postgres
    await store_chunks_postgres(chunks)

    # Build knowledge graph
    await graphiti.add_episode(
        episode_id=doc_id,
        content=content,
        source=source
    )

# Use all 8 tools
agent_with_all_tools = build_full_agent()
result = await agent.run("How has OpenAI's relationship with Microsoft evolved?")
```

**Time to implement**: 8-12 hours
**Complexity**: High
**Use cases**: Enterprise knowledge bases, research platforms, temporal analysis

## API & Production

### FastAPI with Streaming

```python
@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    async def generate_stream():
        async with agent.iter(request.message, deps=deps) as run:
            async for node in run:
                if agent.is_model_request_node(node):
                    async with node.stream(run.ctx) as request_stream:
                        async for event in request_stream:
                            if isinstance(event, PartDeltaEvent):
                                yield f"data: {json.dumps({'type': 'text', 'content': event.delta.content_delta})}\n\n"

    return StreamingResponse(
        generate_stream(),
        media_type="text/event-stream"
    )
```

### Session Management

```python
# Create session
session_id = await create_session(user_id="user123")

# Add messages
await add_message(session_id, role="user", content="Hello")
await add_message(session_id, role="assistant", content="Hi!")

# Get conversation history
messages = await get_session_messages(session_id, limit=10)
```

**References**:
- `references/07-api-implementation.md`: FastAPI patterns, SSE streaming, session management
- `references/08-production-patterns.md`: Testing, deployment, monitoring

## Environment Configuration

Key environment variables (see `assets/templates/.env.template`):

```bash
# Database
DATABASE_URL=postgresql://user:pass@localhost:5432/rag_db
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=yourpassword

# LLM (supports OpenAI, Ollama, OpenRouter, Gemini)
LLM_PROVIDER=openai
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=your-key
LLM_CHOICE=gpt-4-turbo-preview

# Embeddings
EMBEDDING_PROVIDER=openai
EMBEDDING_BASE_URL=https://api.openai.com/v1
EMBEDDING_API_KEY=your-key
EMBEDDING_MODEL=text-embedding-3-small
VECTOR_DIMENSION=1536

# Chunking
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
MAX_CHUNK_SIZE=2000
MAX_TOKENS=512
```

## Scripts Reference

- `scripts/setup-postgres.py`: Initialize Postgres with schema
- `scripts/setup-neo4j.py`: Initialize Neo4j with Graphiti
- `scripts/basic-ingestion.py`: Simple document ingestion example
- `scripts/test-connections.py`: Test all system connections
- `scripts/benchmark-search.py`: Compare search strategy performance

## Examples Reference

- `assets/examples/simple-agent.py`: Minimal single-tool agent (~100 lines)
- `assets/examples/basic-rag.py`: RAG without knowledge graph (~200 lines)
- `assets/examples/full-agentic-rag.py`: Complete implementation (~400 lines)

## Detailed References

1. **Document Extraction** (`references/01-document-extraction.md`)
   - Docling DocumentConverter patterns
   - Multi-format support (PDF, DOCX, PPTX, XLSX, HTML, audio)
   - Whisper ASR configuration
   - Error handling and fallbacks

2. **Database Setup** (`references/02-database-setup.md`)
   - Postgres schema with pgvector
   - Neo4j setup with Graphiti
   - Connection pooling with asyncpg
   - Docker Compose configuration

3. **Chunking Strategies** (`references/03-chunking-strategies.md`)
   - HybridChunker implementation details
   - SimpleChunker patterns
   - Decision matrix and benchmarks
   - Token-aware vs character-based

4. **Knowledge Graphs** (`references/04-knowledge-graphs.md`)
   - Graphiti architecture and episode design
   - Entity and relationship extraction
   - Temporal facts and validity
   - When NOT to use knowledge graphs

5. **Agent Patterns** (`references/05-agent-patterns.md`)
   - Pydantic AI agent setup
   - 8-tool pattern implementation
   - Tool registration and dependencies
   - Streaming responses

6. **Search Strategies** (`references/06-search-strategies.md`)
   - Vector search algorithms
   - Graph search patterns
   - Hybrid search implementation
   - Performance benchmarks

7. **API Implementation** (`references/07-api-implementation.md`)
   - FastAPI application structure
   - Server-Sent Events streaming
   - Session management
   - Error handling and middleware

8. **Production Patterns** (`references/08-production-patterns.md`)
   - Testing with pytest
   - Connection pooling
   - Deployment strategies
   - Monitoring and logging

## Next Steps

1. **Start Simple**: Begin with Pattern 1 (Basic RAG) and validate it works
2. **Add Tools**: Implement Pattern 2 with multiple search tools
3. **Add Knowledge Graph**: Move to Pattern 3 when you need relationships
4. **Optimize**: Benchmark search strategies and tune chunk sizes
5. **Production**: Add monitoring, error handling, and API endpoints

## Common Issues

**Issue**: HybridChunker fails with "No DoclingDocument"
**Solution**: Ensure you pass `result.document` from Docling conversion, not just markdown string

**Issue**: Vector search returns no results
**Solution**: Check that embeddings are generated with same model and dimensions

**Issue**: Graphiti initialization fails
**Solution**: Verify Neo4j is running and credentials are correct, check `NEO4J_URI` format

**Issue**: Streaming response cuts off
**Solution**: Check that FastAPI response headers include `Cache-Control: no-cache`

## Community & Support

- GitHub: [docling](https://github.com/DS4SD/docling), [pydantic-ai](https://github.com/pydantic/pydantic-ai), [graphiti](https://github.com/getzep/graphiti)
- Documentation: [Docling Docs](https://ds4sd.github.io/docling/), [Pydantic AI Docs](https://ai.pydantic.dev/)
