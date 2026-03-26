# Production Patterns for Agentic RAG

Guide to testing, deployment, and production best practices.

## Testing

### Unit Tests with pytest

```python
import pytest
import asyncio
from unittest.mock import AsyncMock, patch

# Test vector search
@pytest.mark.asyncio
async def test_vector_search():
    """Test vector search returns results."""
    embedding = [0.1] * 1536

    results = await vector_search(embedding, limit=5)

    assert len(results) <= 5
    assert all("content" in r for r in results)
    assert all("similarity" in r for r in results)

# Test agent tool
@pytest.mark.asyncio
async def test_agent_vector_search_tool():
    """Test agent's vector search tool."""
    from agent import AgentDependencies

    deps = AgentDependencies(session_id="test_session")

    # Mock the actual search
    with patch('agent.vector_search_tool', new_callable=AsyncMock) as mock_search:
        mock_search.return_value = [
            {"content": "test result", "score": 0.95}
        ]

        result = await rag_agent.run("test query", deps=deps)

        assert isinstance(result.data, str)
        assert len(result.data) > 0

# Test database operations
@pytest.mark.asyncio
async def test_create_session():
    """Test session creation."""
    session_id = await create_session(user_id="test_user")

    assert session_id is not None
    assert len(session_id) > 0

    # Cleanup
    async with db_pool.acquire() as conn:
        await conn.execute("DELETE FROM sessions WHERE id = $1::uuid", session_id)
```

### Integration Tests

```python
@pytest.mark.asyncio
async def test_end_to_end_ingestion():
    """Test complete ingestion pipeline."""
    # 1. Ingest document
    from ingestion import DocumentIngestion

    ingestion = DocumentIngestion()
    content, docling_doc = ingestion.read_document("test.pdf")

    # 2. Chunk
    from chunker import DoclingHybridChunker

    chunker = DoclingHybridChunker()
    chunks = await chunker.chunk_document(
        content, "Test Doc", "test.pdf", docling_doc=docling_doc
    )

    assert len(chunks) > 0

    # 3. Generate embeddings
    embeddings = await generate_embeddings([c.content for c in chunks])

    assert len(embeddings) == len(chunks)

    # 4. Store in database
    doc_id = await store_document("Test Doc", "test.pdf", content)
    await store_chunks(doc_id, chunks, embeddings)

    # 5. Test retrieval
    results = await vector_search(embeddings[0], limit=1)

    assert len(results) == 1
```

### Fixtures

```python
@pytest.fixture
async def db_connection():
    """Database connection fixture."""
    await initialize_database()
    yield
    await close_database()

@pytest.fixture
async def test_session(db_connection):
    """Test session fixture."""
    session_id = await create_session(user_id="test_user")
    yield session_id

    # Cleanup
    async with db_pool.acquire() as conn:
        await conn.execute("DELETE FROM sessions WHERE id = $1::uuid", session_id)
```

## Environment Management

### Environment Files

```bash
# .env.development
APP_ENV=development
LOG_LEVEL=DEBUG
DATABASE_URL=postgresql://user:pass@localhost:5432/rag_dev
NEO4J_URI=bolt://localhost:7687
NEO4J_PASSWORD=dev_password

# .env.production
APP_ENV=production
LOG_LEVEL=INFO
DATABASE_URL=${PRODUCTION_DATABASE_URL}
NEO4J_URI=${PRODUCTION_NEO4J_URI}
NEO4J_PASSWORD=${PRODUCTION_NEO4J_PASSWORD}
```

### Configuration Management

```python
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    """Application settings."""
    app_env: str = "development"
    log_level: str = "INFO"

    database_url: str
    neo4j_uri: str
    neo4j_password: str

    llm_api_key: str
    llm_choice: str = "gpt-4-turbo-preview"

    class Config:
        env_file = ".env"

settings = Settings()
```

## Logging

```python
import logging
import sys

def setup_logging(log_level: str = "INFO"):
    """Configure application logging."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("app.log")
        ]
    )

    # Set library log levels
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("asyncpg").setLevel(logging.WARNING)
```

## Monitoring

### Metrics Collection

```python
from prometheus_client import Counter, Histogram, generate_latest

# Metrics
request_count = Counter('api_requests_total', 'Total API requests')
request_duration = Histogram('api_request_duration_seconds', 'Request duration')

@app.middleware("http")
async def metrics_middleware(request, call_next):
    """Collect request metrics."""
    request_count.inc()

    with request_duration.time():
        response = await call_next(request)

    return response

@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(generate_latest(), media_type="text/plain")
```

## Docker Deployment

### Dockerfile

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Run application
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
```

### docker-compose.yml (Full Stack)

```yaml
version: '3.8'

services:
  postgres:
    image: pgvector/pgvector:pg16
    environment:
      POSTGRES_USER: rag_user
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
      POSTGRES_DB: rag_db
    ports:
      - "5432:5432"
    volumes:
      - postgres_data:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U rag_user"]
      interval: 10s
      timeout: 5s
      retries: 5

  neo4j:
    image: neo4j:5
    environment:
      NEO4J_AUTH: neo4j/${NEO4J_PASSWORD}
    ports:
      - "7474:7474"
      - "7687:7687"
    volumes:
      - neo4j_data:/data
    healthcheck:
      test: ["CMD-SHELL", "cypher-shell -u neo4j -p ${NEO4J_PASSWORD} 'RETURN 1'"]
      interval: 10s
      timeout: 5s
      retries: 5

  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      DATABASE_URL: postgresql://rag_user:${POSTGRES_PASSWORD}@postgres:5432/rag_db
      NEO4J_URI: bolt://neo4j:7687
      NEO4J_PASSWORD: ${NEO4J_PASSWORD}
      LLM_API_KEY: ${LLM_API_KEY}
    depends_on:
      postgres:
        condition: service_healthy
      neo4j:
        condition: service_healthy

volumes:
  postgres_data:
  neo4j_data:
```

## Performance Optimization

### Connection Pooling

```python
# Increase pool size for high load
db_pool = await asyncpg.create_pool(
    database_url,
    min_size=10,
    max_size=50,
    max_inactive_connection_lifetime=300
)
```

### Caching

```python
from functools import lru_cache
from aiocache import cached

@cached(ttl=300)  # 5 minute cache
async def get_document(document_id: str):
    """Cached document retrieval."""
    return await db.get_document(document_id)
```

### Rate Limiting

```python
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)

@app.post("/chat")
@limiter.limit("10/minute")
async def chat(request: Request, chat_request: ChatRequest):
    """Rate-limited chat endpoint."""
    ...
```

## Security

### API Keys

```python
from fastapi.security import APIKeyHeader

api_key_header = APIKeyHeader(name="X-API-Key")

async def verify_api_key(api_key: str = Depends(api_key_header)):
    """Verify API key."""
    if api_key != os.getenv("API_KEY"):
        raise HTTPException(status_code=403, detail="Invalid API key")
```

### Input Validation

```python
from pydantic import BaseModel, Field, validator

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=10000)
    session_id: Optional[str] = Field(None, regex="^[a-f0-9-]{36}$")

    @validator('message')
    def validate_message(cls, v):
        if not v.strip():
            raise ValueError("Message cannot be empty")
        return v
```

## Deployment Checklist

- [ ] Environment variables configured
- [ ] Database migrations applied
- [ ] Connection pools configured
- [ ] Logging setup
- [ ] Metrics collection enabled
- [ ] Health checks working
- [ ] Rate limiting configured
- [ ] API authentication enabled
- [ ] CORS configured correctly
- [ ] Error handling tested
- [ ] Backups configured
- [ ] Monitoring alerts setup

## Best Practices

1. **Always use connection pooling**: Don't create new connections per request
2. **Implement health checks**: For databases, LLM APIs, and application
3. **Log structured data**: Use JSON logging for production
4. **Monitor key metrics**: Latency, error rates, token usage
5. **Use environment variables**: Never hardcode secrets
6. **Implement graceful shutdown**: Close connections properly
7. **Test with realistic data**: Use production-like data in staging
8. **Set timeouts**: For all external calls
9. **Implement retries**: For transient failures
10. **Document APIs**: Use OpenAPI/Swagger docs
