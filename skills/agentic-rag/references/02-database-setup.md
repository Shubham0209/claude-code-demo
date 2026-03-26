# Database Setup for Agentic RAG

Complete guide to setting up Postgres with pgvector and Neo4j with Graphiti for agentic RAG systems.

## Overview

Agentic RAG uses dual storage:
- **Postgres + pgvector**: Vector embeddings for semantic search
- **Neo4j + Graphiti**: Knowledge graph for entity relationships and temporal facts

## Postgres with pgvector Setup

### Using Docker (Recommended)

```bash
# Pull pgvector-enabled Postgres image
docker run -d \
  --name postgres-rag \
  -e POSTGRES_USER=rag_user \
  -e POSTGRES_PASSWORD=your_secure_password \
  -e POSTGRES_DB=rag_db \
  -p 5432:5432 \
  -v postgres_rag_data:/var/lib/postgresql/data \
  pgvector/pgvector:pg16

# Verify running
docker ps | grep postgres-rag
```

### Using Docker Compose

```yaml
# docker-compose.yml
version: '3.8'

services:
  postgres:
    image: pgvector/pgvector:pg16
    container_name: postgres-rag
    environment:
      POSTGRES_USER: rag_user
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:-changeme}
      POSTGRES_DB: rag_db
    ports:
      - "5432:5432"
    volumes:
      - postgres_data:/var/lib/postgresql/data
      - ./sql/schema.sql:/docker-entrypoint-initdb.d/01-schema.sql
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U rag_user -d rag_db"]
      interval: 10s
      timeout: 5s
      retries: 5

volumes:
  postgres_data:
```

### Local Installation

```bash
# macOS
brew install postgresql@16
brew install pgvector

# Ubuntu/Debian
sudo apt-get install postgresql-16 postgresql-16-pgvector

# Fedora/RHEL
sudo dnf install postgresql16 postgresql16-pgvector

# Initialize database
createdb rag_db
psql rag_db -c "CREATE EXTENSION vector;"
```

## Database Schema

### Core Tables

```sql
-- Enable required extensions
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS pg_trgm;  -- For text search

-- Documents table
CREATE TABLE documents (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    title TEXT NOT NULL,
    source TEXT NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_documents_metadata ON documents USING GIN (metadata);
CREATE INDEX idx_documents_created_at ON documents (created_at DESC);

-- Chunks table with vector embeddings
CREATE TABLE chunks (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    embedding vector(1536),  -- Adjust dimension for your embedding model
    chunk_index INTEGER NOT NULL,
    metadata JSONB DEFAULT '{}',
    token_count INTEGER,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Vector similarity index (IVFFlat for faster approximate search)
CREATE INDEX idx_chunks_embedding ON chunks
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

CREATE INDEX idx_chunks_document_id ON chunks (document_id);
CREATE INDEX idx_chunks_chunk_index ON chunks (document_id, chunk_index);

-- Full-text search index
CREATE INDEX idx_chunks_content_trgm ON chunks USING GIN (content gin_trgm_ops);

-- Sessions table for conversation management
CREATE TABLE sessions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id TEXT,
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    expires_at TIMESTAMP WITH TIME ZONE
);

CREATE INDEX idx_sessions_user_id ON sessions (user_id);
CREATE INDEX idx_sessions_expires_at ON sessions (expires_at);

-- Messages table for chat history
CREATE TABLE messages (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id UUID NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_messages_session_id ON messages (session_id, created_at);
```

### Search Functions

#### Vector Search Function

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
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        c.id AS chunk_id,
        c.document_id,
        c.content,
        1 - (c.embedding <=> query_embedding) AS similarity,
        c.metadata,
        d.title AS document_title,
        d.source AS document_source
    FROM chunks c
    JOIN documents d ON c.document_id = d.id
    WHERE c.embedding IS NOT NULL
    ORDER BY c.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;
```

**Usage**:
```sql
SELECT * FROM match_chunks('[0.1, 0.2, ...]'::vector, 10);
```

#### Hybrid Search Function

Combines vector similarity with full-text search:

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
LANGUAGE plpgsql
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
            ts_rank_cd(to_tsvector('english', c.content), plainto_tsquery('english', query_text)) AS text_sim,
            c.metadata,
            d.title AS doc_title,
            d.source AS doc_source
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        WHERE to_tsvector('english', c.content) @@ plainto_tsquery('english', query_text)
    )
    SELECT
        COALESCE(v.chunk_id, t.chunk_id) AS chunk_id,
        COALESCE(v.document_id, t.document_id) AS document_id,
        COALESCE(v.content, t.content) AS content,
        (COALESCE(v.vector_sim, 0) * (1 - text_weight) + COALESCE(t.text_sim, 0) * text_weight) AS combined_score,
        COALESCE(v.vector_sim, 0) AS vector_similarity,
        COALESCE(t.text_sim, 0) AS text_similarity,
        COALESCE(v.metadata, t.metadata) AS metadata,
        COALESCE(v.doc_title, t.doc_title) AS document_title,
        COALESCE(v.doc_source, t.doc_source) AS document_source
    FROM vector_results v
    FULL OUTER JOIN text_results t ON v.chunk_id = t.chunk_id
    ORDER BY combined_score DESC
    LIMIT match_count;
END;
$$;
```

**Usage**:
```sql
SELECT * FROM hybrid_search(
    '[0.1, 0.2, ...]'::vector,
    'machine learning',
    10,
    0.3  -- 30% weight on text, 70% on vectors
);
```

### Utility Functions and Triggers

```sql
-- Auto-update updated_at timestamp
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER update_documents_updated_at
    BEFORE UPDATE ON documents
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_sessions_updated_at
    BEFORE UPDATE ON sessions
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

-- Document summary view
CREATE OR REPLACE VIEW document_summaries AS
SELECT
    d.id,
    d.title,
    d.source,
    d.created_at,
    d.updated_at,
    d.metadata,
    COUNT(c.id) AS chunk_count,
    AVG(c.token_count) AS avg_tokens_per_chunk,
    SUM(c.token_count) AS total_tokens
FROM documents d
LEFT JOIN chunks c ON d.id = c.document_id
GROUP BY d.id, d.title, d.source, d.created_at, d.updated_at, d.metadata;
```

## Connection Pooling with asyncpg

```python
import asyncpg
from asyncpg.pool import Pool
from contextlib import asynccontextmanager

class DatabasePool:
    """Manages PostgreSQL connection pool."""

    def __init__(self, database_url: str):
        self.database_url = database_url
        self.pool: Optional[Pool] = None

    async def initialize(self):
        """Create connection pool."""
        self.pool = await asyncpg.create_pool(
            self.database_url,
            min_size=5,
            max_size=20,
            max_inactive_connection_lifetime=300,
            command_timeout=60
        )

    async def close(self):
        """Close connection pool."""
        if self.pool:
            await self.pool.close()

    @asynccontextmanager
    async def acquire(self):
        """Acquire a connection from the pool."""
        async with self.pool.acquire() as connection:
            yield connection

# Global pool instance
db_pool = DatabasePool("postgresql://user:pass@localhost/rag_db")

# Usage
async def vector_search(embedding: List[float], limit: int = 10):
    async with db_pool.acquire() as conn:
        embedding_str = '[' + ','.join(map(str, embedding)) + ']'
        results = await conn.fetch(
            "SELECT * FROM match_chunks($1::vector, $2)",
            embedding_str,
            limit
        )
        return results
```

## Neo4j with Graphiti Setup

### Using Docker

```bash
# Run Neo4j
docker run -d \
  --name neo4j-rag \
  -e NEO4J_AUTH=neo4j/your_secure_password \
  -e NEO4J_PLUGINS='["apoc"]' \
  -p 7474:7474 \
  -p 7687:7687 \
  -v neo4j_data:/data \
  neo4j:5

# Access Neo4j Browser
open http://localhost:7474
```

### Using Docker Compose

```yaml
# Add to docker-compose.yml
services:
  neo4j:
    image: neo4j:5
    container_name: neo4j-rag
    environment:
      NEO4J_AUTH: neo4j/${NEO4J_PASSWORD:-changeme}
      NEO4J_PLUGINS: '["apoc"]'
      NEO4J_dbms_memory_heap_max__size: 2G
      NEO4J_dbms_memory_pagecache_size: 1G
    ports:
      - "7474:7474"  # HTTP
      - "7687:7687"  # Bolt
    volumes:
      - neo4j_data:/data
    healthcheck:
      test: ["CMD-SHELL", "cypher-shell -u neo4j -p ${NEO4J_PASSWORD:-changeme} 'RETURN 1'"]
      interval: 10s
      timeout: 5s
      retries: 5

volumes:
  neo4j_data:
```

### Graphiti Initialization

```python
import os
from graphiti_core import Graphiti
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_client import OpenAIClient
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient

class GraphitiClient:
    """Manages Graphiti knowledge graph operations."""

    def __init__(
        self,
        neo4j_uri: str = "bolt://localhost:7687",
        neo4j_user: str = "neo4j",
        neo4j_password: str = None
    ):
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password or os.getenv("NEO4J_PASSWORD")

        if not self.neo4j_password:
            raise ValueError("NEO4J_PASSWORD not set")

        # LLM configuration
        self.llm_config = LLMConfig(
            api_key=os.getenv("LLM_API_KEY"),
            model=os.getenv("LLM_CHOICE", "gpt-4-turbo-preview"),
            small_model=os.getenv("LLM_CHOICE", "gpt-4-turbo-preview"),
            base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
        )

        # Embedding configuration
        self.embedding_config = OpenAIEmbedderConfig(
            api_key=os.getenv("EMBEDDING_API_KEY"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
            embedding_dim=int(os.getenv("VECTOR_DIMENSION", "1536")),
            base_url=os.getenv("EMBEDDING_BASE_URL", "https://api.openai.com/v1")
        )

        self.graphiti = None

    async def initialize(self):
        """Initialize Graphiti client."""
        # Create LLM client
        llm_client = OpenAIClient(config=self.llm_config)

        # Create embedder
        embedder = OpenAIEmbedder(config=self.embedding_config)

        # Initialize Graphiti
        self.graphiti = Graphiti(
            self.neo4j_uri,
            self.neo4j_user,
            self.neo4j_password,
            llm_client=llm_client,
            embedder=embedder,
            cross_encoder=OpenAIRerankerClient(
                client=llm_client,
                config=self.llm_config
            )
        )

        # Build indices and constraints
        await self.graphiti.build_indices_and_constraints()

    async def close(self):
        """Close Graphiti connection."""
        if self.graphiti:
            await self.graphiti.close()

# Usage
graph_client = GraphitiClient()
await graph_client.initialize()
```

### Neo4j Constraints and Indices

Graphiti creates these automatically, but for reference:

```cypher
// Entity nodes
CREATE CONSTRAINT entity_uuid IF NOT EXISTS
FOR (e:Entity) REQUIRE e.uuid IS UNIQUE;

CREATE INDEX entity_name IF NOT EXISTS
FOR (e:Entity) ON (e.name);

// Episode nodes
CREATE CONSTRAINT episode_uuid IF NOT EXISTS
FOR (e:Episode) REQUIRE e.uuid IS UNIQUE;

CREATE INDEX episode_reference_time IF NOT EXISTS
FOR (e:Episode) ON (e.reference_time);

// Edge relationships
CREATE INDEX edge_valid_at IF NOT EXISTS
FOR ()-[r:RELATES_TO]->() ON (r.valid_at);

// Vector index for entity embeddings
CALL db.index.vector.createNodeIndex(
    'entity_embedding_index',
    'Entity',
    'embedding',
    1536,
    'cosine'
);
```

## Environment Configuration

```bash
# .env file

# Postgres Configuration
DATABASE_URL=postgresql://rag_user:password@localhost:5432/rag_db
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_USER=rag_user
POSTGRES_PASSWORD=your_secure_password
POSTGRES_DB=rag_db

# Neo4j Configuration
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_secure_password

# LLM Configuration (for Graphiti)
LLM_PROVIDER=openai
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=sk-...
LLM_CHOICE=gpt-4-turbo-preview

# Embedding Configuration
EMBEDDING_PROVIDER=openai
EMBEDDING_BASE_URL=https://api.openai.com/v1
EMBEDDING_API_KEY=sk-...
EMBEDDING_MODEL=text-embedding-3-small
VECTOR_DIMENSION=1536

# Connection Pool Settings
DB_MIN_POOL_SIZE=5
DB_MAX_POOL_SIZE=20
DB_CONNECTION_TIMEOUT=60
```

## Testing Connections

```python
import asyncio
import asyncpg
from graphiti_core import Graphiti

async def test_postgres():
    """Test Postgres connection."""
    try:
        conn = await asyncpg.connect(os.getenv("DATABASE_URL"))

        # Test vector extension
        result = await conn.fetchval("SELECT 1 WHERE EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")
        if result:
            print("✓ Postgres connected")
            print("✓ pgvector extension installed")
        else:
            print("✗ pgvector extension not found")

        await conn.close()
        return True
    except Exception as e:
        print(f"✗ Postgres connection failed: {e}")
        return False

async def test_neo4j():
    """Test Neo4j connection with Graphiti."""
    try:
        graph_client = GraphitiClient()
        await graph_client.initialize()

        # Test search
        results = await graph_client.graphiti.search("test")

        print("✓ Neo4j connected")
        print("✓ Graphiti initialized")

        await graph_client.close()
        return True
    except Exception as e:
        print(f"✗ Neo4j connection failed: {e}")
        return False

async def main():
    print("Testing database connections...\n")

    postgres_ok = await test_postgres()
    neo4j_ok = await test_neo4j()

    if postgres_ok and neo4j_ok:
        print("\n✓ All connections successful")
    else:
        print("\n✗ Some connections failed")

asyncio.run(main())
```

## Performance Optimization

### Vector Index Tuning

```sql
-- Adjust IVFFlat lists based on dataset size
-- Rule of thumb: lists ≈ sqrt(num_rows)

-- For < 1M rows
CREATE INDEX idx_chunks_embedding ON chunks
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

-- For 1M-10M rows
CREATE INDEX idx_chunks_embedding ON chunks
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 1000);

-- For > 10M rows
CREATE INDEX idx_chunks_embedding ON chunks
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 10000);
```

### Query Optimization

```sql
-- Analyze tables for query planner
ANALYZE documents;
ANALYZE chunks;

-- Vacuum to reclaim space
VACUUM ANALYZE documents;
VACUUM ANALYZE chunks;
```

### Connection Pool Tuning

```python
# Adjust based on your workload
pool = await asyncpg.create_pool(
    database_url,
    min_size=10,  # Increase for high concurrency
    max_size=50,  # Maximum concurrent connections
    max_inactive_connection_lifetime=300,
    command_timeout=60
)
```

## Backup and Maintenance

### Postgres Backup

```bash
# Backup database
pg_dump -U rag_user -d rag_db -F c -f rag_db_backup.dump

# Restore database
pg_restore -U rag_user -d rag_db rag_db_backup.dump
```

### Neo4j Backup

```bash
# Stop Neo4j
docker stop neo4j-rag

# Backup data directory
docker run --rm \
  -v neo4j_data:/data \
  -v $(pwd):/backup \
  ubuntu tar czf /backup/neo4j_backup.tar.gz /data

# Start Neo4j
docker start neo4j-rag
```

## Common Issues

### Issue: Vector index not being used

**Solution**: Ensure you have enough rows and run ANALYZE:
```sql
ANALYZE chunks;
```

### Issue: Slow vector search

**Solution**: Adjust IVFFlat lists and use probes:
```sql
SET ivfflat.probes = 10;  -- Increase for better accuracy
```

### Issue: Neo4j out of memory

**Solution**: Increase heap size in docker-compose.yml:
```yaml
NEO4J_dbms_memory_heap_max__size: 4G
NEO4J_dbms_memory_pagecache_size: 2G
```

### Issue: Connection pool exhausted

**Solution**: Increase max_size or check for connection leaks:
```python
pool = await asyncpg.create_pool(max_size=50)
```

## Next Steps

- **Ingestion**: Use these databases to store chunks and knowledge graph (see `01-document-extraction.md`)
- **Search**: Implement search strategies (see `06-search-strategies.md`)
- **Agent**: Build multi-tool agent with database access (see `05-agent-patterns.md`)
