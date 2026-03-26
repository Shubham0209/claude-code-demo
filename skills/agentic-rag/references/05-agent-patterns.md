# Pydantic AI Agent Patterns

Complete guide to building multi-tool agents with Pydantic AI for agentic RAG systems.

## Overview

Pydantic AI provides:
- **Type-safe tools**: Tools defined with Pydantic models
- **Dependency injection**: Pass context to tools via dependencies
- **Streaming support**: Stream responses token-by-token
- **Flexible providers**: OpenAI, Anthropic, Ollama, Gemini, etc.

## Basic Agent Structure

```python
from pydantic_ai import Agent, RunContext
from dataclasses import dataclass

@dataclass
class AgentDependencies:
    """Dependencies passed to tools."""
    session_id: str
    user_id: Optional[str] = None

# Create agent
agent = Agent(
    model,
    deps_type=AgentDependencies,
    system_prompt="You are a helpful research assistant..."
)

# Register tools
@agent.tool
async def search(ctx: RunContext[AgentDependencies], query: str) -> List[Dict]:
    """Search for information."""
    # Access dependencies
    session_id = ctx.deps.session_id

    # Perform search
    results = await vector_search(query)
    return results
```

## The 8-Tool Agent Pattern

Full agentic RAG agent with comprehensive toolset:

```python
from pydantic_ai import Agent, RunContext
from dataclasses import dataclass
from typing import Dict, Any, List, Optional

@dataclass
class AgentDependencies:
    """Agent context and preferences."""
    session_id: str
    user_id: Optional[str] = None
    search_preferences: Dict[str, Any] = None

    def __post_init__(self):
        if self.search_preferences is None:
            self.search_preferences = {
                "use_vector": True,
                "use_graph": True,
                "default_limit": 10
            }

# Initialize agent
rag_agent = Agent(
    model,
    deps_type=AgentDependencies,
    system_prompt="""You are an intelligent research assistant with access to:
    - Vector search for semantic similarity
    - Knowledge graph for entity relationships
    - Hybrid search combining both approaches
    - Document retrieval for full context

    Choose the appropriate tool(s) for each query."""
)

# Tool 1: Vector Search
@rag_agent.tool
async def vector_search(
    ctx: RunContext[AgentDependencies],
    query: str,
    limit: int = 10
) -> List[Dict[str, Any]]:
    """
    Search for relevant information using semantic similarity.

    This tool performs vector similarity search across document chunks
    to find semantically related content. Best for conceptual questions
    and understanding.

    Args:
        query: Search query to find similar content
        limit: Maximum number of results to return (1-50)

    Returns:
        List of matching chunks ordered by similarity
    """
    from .tools import vector_search_tool, VectorSearchInput

    input_data = VectorSearchInput(query=query, limit=limit)
    results = await vector_search_tool(input_data)

    return [
        {
            "content": r.content,
            "score": r.score,
            "document_title": r.document_title,
            "document_source": r.document_source,
            "chunk_id": r.chunk_id
        }
        for r in results
    ]

# Tool 2: Graph Search
@rag_agent.tool
async def graph_search(
    ctx: RunContext[AgentDependencies],
    query: str
) -> List[Dict[str, Any]]:
    """
    Search the knowledge graph for facts and relationships.

    This tool queries the knowledge graph to find specific facts,
    relationships between entities, and temporal information.
    Best for factual queries about who, what, when.

    Args:
        query: Search query for facts and relationships

    Returns:
        List of facts with temporal data
    """
    from .tools import graph_search_tool, GraphSearchInput

    input_data = GraphSearchInput(query=query)
    results = await graph_search_tool(input_data)

    return [
        {
            "fact": r.fact,
            "uuid": r.uuid,
            "valid_at": r.valid_at,
            "invalid_at": r.invalid_at
        }
        for r in results
    ]

# Tool 3: Hybrid Search
@rag_agent.tool
async def hybrid_search(
    ctx: RunContext[AgentDependencies],
    query: str,
    limit: int = 10,
    text_weight: float = 0.3
) -> List[Dict[str, Any]]:
    """
    Perform both vector and keyword search for comprehensive results.

    Combines semantic similarity with keyword matching for best coverage.
    Best for queries that need both exact matches and semantic understanding.

    Args:
        query: Search query
        limit: Maximum number of results (1-50)
        text_weight: Weight for text vs vector (0.0-1.0)

    Returns:
        List of chunks ranked by combined score
    """
    from .tools import hybrid_search_tool, HybridSearchInput

    input_data = HybridSearchInput(
        query=query,
        limit=limit,
        text_weight=text_weight
    )
    results = await hybrid_search_tool(input_data)

    return [
        {
            "content": r.content,
            "score": r.score,
            "document_title": r.document_title,
            "document_source": r.document_source
        }
        for r in results
    ]

# Tool 4: Get Document
@rag_agent.tool
async def get_document(
    ctx: RunContext[AgentDependencies],
    document_id: str
) -> Optional[Dict[str, Any]]:
    """
    Retrieve the complete content of a specific document.

    Fetches full document with all chunks and metadata. Best for getting
    comprehensive information from a specific source.

    Args:
        document_id: UUID of the document

    Returns:
        Complete document data or None if not found
    """
    from .tools import get_document_tool, DocumentInput

    input_data = DocumentInput(document_id=document_id)
    document = await get_document_tool(input_data)

    if document:
        return {
            "id": document["id"],
            "title": document["title"],
            "source": document["source"],
            "content": document["content"],
            "chunk_count": len(document.get("chunks", [])),
            "created_at": document["created_at"]
        }

    return None

# Tool 5: List Documents
@rag_agent.tool
async def list_documents(
    ctx: RunContext[AgentDependencies],
    limit: int = 20,
    offset: int = 0
) -> List[Dict[str, Any]]:
    """
    List available documents with their metadata.

    Provides overview of all documents in the knowledge base.
    Best for understanding what sources are available.

    Args:
        limit: Maximum number of documents (1-100)
        offset: Number of documents to skip

    Returns:
        List of documents with metadata
    """
    from .tools import list_documents_tool, DocumentListInput

    input_data = DocumentListInput(limit=limit, offset=offset)
    documents = await list_documents_tool(input_data)

    return [
        {
            "id": d.id,
            "title": d.title,
            "source": d.source,
            "chunk_count": d.chunk_count,
            "created_at": d.created_at.isoformat()
        }
        for d in documents
    ]

# Tool 6: Get Entity Relationships
@rag_agent.tool
async def get_entity_relationships(
    ctx: RunContext[AgentDependencies],
    entity_name: str,
    depth: int = 2
) -> Dict[str, Any]:
    """
    Get all relationships for a specific entity in the knowledge graph.

    Explores how an entity (company, person, technology) relates to others.
    Best for understanding connections and relationships.

    Args:
        entity_name: Name of entity (e.g., "Google", "OpenAI")
        depth: Maximum traversal depth (1-5)

    Returns:
        Entity relationships and connected entities
    """
    from .tools import get_entity_relationships_tool, EntityRelationshipInput

    input_data = EntityRelationshipInput(
        entity_name=entity_name,
        depth=depth
    )

    return await get_entity_relationships_tool(input_data)

# Tool 7: Get Entity Timeline
@rag_agent.tool
async def get_entity_timeline(
    ctx: RunContext[AgentDependencies],
    entity_name: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Get the timeline of facts for a specific entity.

    Retrieves chronological information showing how information has
    evolved over time. Best for understanding temporal progression.

    Args:
        entity_name: Name of entity (e.g., "Microsoft", "AI")
        start_date: Start date in ISO format (YYYY-MM-DD)
        end_date: End date in ISO format (YYYY-MM-DD)

    Returns:
        Chronological list of facts with timestamps
    """
    from .tools import get_entity_timeline_tool, EntityTimelineInput

    input_data = EntityTimelineInput(
        entity_name=entity_name,
        start_date=start_date,
        end_date=end_date
    )

    return await get_entity_timeline_tool(input_data)

# Tool 8: Custom Domain Tool (Example)
@rag_agent.tool
async def analyze_code(
    ctx: RunContext[AgentDependencies],
    code_snippet: str,
    language: str
) -> Dict[str, Any]:
    """
    Analyze code snippet for issues and improvements.

    Custom tool for domain-specific tasks. Add your own tools
    to extend the agent's capabilities.

    Args:
        code_snippet: Code to analyze
        language: Programming language

    Returns:
        Analysis results
    """
    # Custom implementation
    return {
        "language": language,
        "analysis": "Custom analysis here"
    }
```

## Running the Agent

### Basic Execution

```python
# Create dependencies
deps = AgentDependencies(
    session_id="session_123",
    user_id="user_456"
)

# Run agent
result = await rag_agent.run("What companies use TensorFlow?", deps=deps)
response = result.data

print(response)
```

### With Conversation History

```python
async def run_agent_with_history(
    message: str,
    session_id: str,
    user_id: Optional[str] = None
):
    """Run agent with conversation context."""
    # Get conversation history
    messages = await get_session_messages(session_id, limit=10)

    # Build context
    context_str = "\n".join([
        f"{msg['role']}: {msg['content']}"
        for msg in messages[-6:]  # Last 3 turns
    ])

    # Build prompt with context
    full_prompt = f"Previous conversation:\n{context_str}\n\nCurrent question: {message}"

    # Create dependencies
    deps = AgentDependencies(session_id=session_id, user_id=user_id)

    # Run agent
    result = await rag_agent.run(full_prompt, deps=deps)

    return result.data
```

### Streaming Responses

```python
async def stream_agent_response(message: str, deps: AgentDependencies):
    """Stream agent response token-by-token."""
    async with rag_agent.iter(message, deps=deps) as run:
        async for node in run:
            if rag_agent.is_model_request_node(node):
                async with node.stream(run.ctx) as request_stream:
                    async for event in request_stream:
                        from pydantic_ai.messages import PartDeltaEvent, TextPartDelta

                        if isinstance(event, PartDeltaEvent):
                            if isinstance(event.delta, TextPartDelta):
                                # Yield text delta
                                yield event.delta.content_delta

# Usage
async for token in stream_agent_response("What is RAG?", deps):
    print(token, end='', flush=True)
```

## Tool Design Best Practices

### 1. Clear Docstrings

The docstring tells the agent WHEN to use the tool:

```python
@agent.tool
async def vector_search(ctx, query: str, limit: int = 10):
    """
    Search for relevant information using semantic similarity.

    **Best for**: Conceptual questions, understanding topics
    **Not for**: Exact keyword matches, entity relationships

    Args:
        query: Search query to find similar content
        limit: Maximum results to return
    """
    ...
```

### 2. Input Validation

```python
@agent.tool
async def search(ctx, query: str, limit: int = 10):
    """Search tool with validation."""
    # Validate limit
    if not 1 <= limit <= 50:
        raise ValueError("Limit must be between 1 and 50")

    # Validate query
    if not query.strip():
        raise ValueError("Query cannot be empty")

    # Perform search
    results = await vector_search(query, limit)
    return results
```

### 3. Return Structured Data

```python
# Good: Return structured dicts/lists
@agent.tool
async def search(ctx, query: str):
    """Search tool returning structured data."""
    results = await vector_search(query)

    return [
        {
            "content": r.content,
            "score": r.score,
            "metadata": {
                "title": r.document_title,
                "source": r.document_source
            }
        }
        for r in results
    ]

# Bad: Return raw objects (agent can't interpret)
@agent.tool
async def search(ctx, query: str):
    return await vector_search(query)  # Returns custom objects
```

## Provider Configuration

### Flexible LLM Providers

```python
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.models.openai import OpenAIModel

def get_llm_model(model_choice: Optional[str] = None):
    """Get LLM model from environment."""
    llm_choice = model_choice or os.getenv('LLM_CHOICE', 'gpt-4-turbo-preview')
    base_url = os.getenv('LLM_BASE_URL', 'https://api.openai.com/v1')
    api_key = os.getenv('LLM_API_KEY')

    provider = OpenAIProvider(base_url=base_url, api_key=api_key)
    return OpenAIModel(llm_choice, provider=provider)

# Use with agent
agent = Agent(get_llm_model(), deps_type=AgentDependencies)
```

Supports:
- OpenAI: `https://api.openai.com/v1`
- Ollama: `http://localhost:11434/v1`
- OpenRouter: `https://openrouter.ai/api/v1`
- Any OpenAI-compatible API

## Next Steps

- **API Integration**: Expose agent via FastAPI (see `07-api-implementation.md`)
- **Production**: Testing and deployment (see `08-production-patterns.md`)
