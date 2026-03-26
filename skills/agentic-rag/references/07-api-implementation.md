# FastAPI Implementation for Agentic RAG

Guide to building production-ready API endpoints with streaming support.

## FastAPI Application Structure

```python
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle management."""
    # Startup
    await initialize_database()
    await initialize_graph()
    yield
    # Shutdown
    await close_database()
    await close_graph()

app = FastAPI(
    title="Agentic RAG API",
    version="0.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)
```

## Core Endpoints

### Health Check

```python
@app.get("/health")
async def health_check():
    """Check system health."""
    db_ok = await test_connection()
    graph_ok = await test_graph_connection()

    return {
        "status": "healthy" if (db_ok and graph_ok) else "degraded",
        "database": db_ok,
        "graph_database": graph_ok,
        "timestamp": datetime.now().isoformat()
    }
```

### Non-Streaming Chat

```python
from pydantic import BaseModel

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    user_id: Optional[str] = None

class ChatResponse(BaseModel):
    message: str
    session_id: str
    tools_used: List[Dict[str, Any]]

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Non-streaming chat endpoint."""
    # Get or create session
    session_id = request.session_id or await create_session(user_id=request.user_id)

    # Create agent dependencies
    deps = AgentDependencies(
        session_id=session_id,
        user_id=request.user_id
    )

    # Run agent
    result = await rag_agent.run(request.message, deps=deps)

    # Extract tools used
    tools_used = extract_tool_calls(result)

    # Save conversation
    await save_conversation_turn(
        session_id, request.message, result.data
    )

    return ChatResponse(
        message=result.data,
        session_id=session_id,
        tools_used=[
            {
                "tool_name": t.tool_name,
                "args": t.args
            }
            for t in tools_used
        ]
    )
```

### Streaming Chat (SSE)

```python
import json

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Streaming chat with Server-Sent Events."""
    session_id = request.session_id or await create_session(user_id=request.user_id)

    async def generate_stream():
        try:
            # Send session ID
            yield f"data: {json.dumps({'type': 'session', 'session_id': session_id})}\n\n"

            # Create dependencies
            deps = AgentDependencies(
                session_id=session_id,
                user_id=request.user_id
            )

            # Save user message
            await add_message(session_id, "user", request.message)

            full_response = ""

            # Stream agent response
            async with rag_agent.iter(request.message, deps=deps) as run:
                async for node in run:
                    if rag_agent.is_model_request_node(node):
                        async with node.stream(run.ctx) as request_stream:
                            async for event in request_stream:
                                from pydantic_ai.messages import PartDeltaEvent, TextPartDelta

                                if isinstance(event, PartDeltaEvent):
                                    if isinstance(event.delta, TextPartDelta):
                                        delta = event.delta.content_delta
                                        yield f"data: {json.dumps({'type': 'text', 'content': delta})}\n\n"
                                        full_response += delta

            # Extract and send tools
            result = run.result
            tools_used = extract_tool_calls(result)

            if tools_used:
                tools_data = [
                    {"tool_name": t.tool_name, "args": t.args}
                    for t in tools_used
                ]
                yield f"data: {json.dumps({'type': 'tools', 'tools': tools_data})}\n\n"

            # Save assistant response
            await add_message(session_id, "assistant", full_response)

            yield f"data: {json.dumps({'type': 'end'})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"

    return StreamingResponse(
        generate_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Content-Type": "text/event-stream"
        }
    )
```

### Search Endpoints

```python
class SearchRequest(BaseModel):
    query: str
    limit: int = 10
    search_type: Literal["vector", "graph", "hybrid"] = "vector"

@app.post("/search/vector")
async def search_vector(request: SearchRequest):
    """Vector search endpoint."""
    results = await vector_search_tool(
        VectorSearchInput(query=request.query, limit=request.limit)
    )

    return {
        "results": results,
        "total": len(results),
        "search_type": "vector"
    }

@app.post("/search/graph")
async def search_graph(request: SearchRequest):
    """Graph search endpoint."""
    results = await graph_search_tool(
        GraphSearchInput(query=request.query)
    )

    return {
        "results": results,
        "total": len(results),
        "search_type": "graph"
    }

@app.post("/search/hybrid")
async def search_hybrid(request: SearchRequest):
    """Hybrid search endpoint."""
    results = await hybrid_search_tool(
        HybridSearchInput(query=request.query, limit=request.limit)
    )

    return {
        "results": results,
        "total": len(results),
        "search_type": "hybrid"
    }
```

## Session Management

```python
@app.post("/sessions")
async def create_session_endpoint(user_id: Optional[str] = None):
    """Create new session."""
    session_id = await create_session(user_id=user_id)
    return {"session_id": session_id}

@app.get("/sessions/{session_id}")
async def get_session_endpoint(session_id: str):
    """Get session info."""
    session = await get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session

@app.get("/sessions/{session_id}/messages")
async def get_messages_endpoint(session_id: str, limit: int = 50):
    """Get session messages."""
    messages = await get_session_messages(session_id, limit=limit)
    return {"messages": messages, "total": len(messages)}
```

## Error Handling

```python
from fastapi import Request
from fastapi.responses import JSONResponse

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global error handler."""
    return JSONResponse(
        status_code=500,
        content={
            "error": str(exc),
            "error_type": type(exc).__name__,
            "path": str(request.url)
        }
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """HTTP exception handler."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "status_code": exc.status_code
        }
    )
```

## Client Usage Examples

### Python Client

```python
import httpx
import json

async def chat_stream_client():
    """Stream chat responses."""
    async with httpx.AsyncClient() as client:
        async with client.stream(
            "POST",
            "http://localhost:8000/chat/stream",
            json={"message": "What is RAG?"}
        ) as response:
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data = json.loads(line[6:])

                    if data["type"] == "text":
                        print(data["content"], end="", flush=True)
                    elif data["type"] == "tools":
                        print(f"\n\nTools used: {data['tools']}")
                    elif data["type"] == "end":
                        print("\n\nDone!")
```

### JavaScript Client

```javascript
async function streamChat(message) {
    const response = await fetch('http://localhost:8000/chat/stream', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({message})
    });

    const reader = response.body.getReader();
    const decoder = new TextDecoder();

    while (true) {
        const {done, value} = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value);
        const lines = chunk.split('\n');

        for (const line of lines) {
            if (line.startsWith('data: ')) {
                const data = JSON.parse(line.slice(6));

                if (data.type === 'text') {
                    process.stdout.write(data.content);
                }
            }
        }
    }
}
```

## Running the Server

```python
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Development only
        log_level="info"
    )
```

## Next Steps

- **Production Deployment**: See `08-production-patterns.md`
- **Testing**: See `08-production-patterns.md`
