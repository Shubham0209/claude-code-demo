#!/usr/bin/env python3
"""
Simple agent example with single vector search tool.

This is the minimal example to get started with agentic RAG.

Usage:
    python simple-agent.py "What is machine learning?"
"""

import os
import sys
import asyncio
import asyncpg
import openai
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from pydantic_ai import Agent, RunContext
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.models.openai import OpenAIModel

# Load environment
load_dotenv()


@dataclass
class AgentDependencies:
    """Agent dependencies."""
    session_id: str = "demo"


# Initialize database connection pool
db_pool = None


async def init_database():
    """Initialize database connection."""
    global db_pool
    database_url = os.getenv("DATABASE_URL")
    db_pool = await asyncpg.create_pool(database_url, min_size=2, max_size=10)


async def vector_search(query_text: str, limit: int = 5) -> List[Dict[str, Any]]:
    """Perform vector search."""
    # Generate embedding
    embedding_client = openai.AsyncOpenAI(
        base_url=os.getenv("EMBEDDING_BASE_URL"),
        api_key=os.getenv("EMBEDDING_API_KEY")
    )

    response = await embedding_client.embeddings.create(
        model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
        input=query_text
    )

    embedding = response.data[0].embedding

    # Search database
    async with db_pool.acquire() as conn:
        embedding_str = '[' + ','.join(map(str, embedding)) + ']'

        results = await conn.fetch(
            "SELECT * FROM match_chunks($1::vector, $2)",
            embedding_str,
            limit
        )

        return [
            {
                "content": row["content"],
                "similarity": float(row["similarity"]),
                "title": row["document_title"]
            }
            for row in results
        ]


# Create LLM model
def get_model():
    """Get LLM model."""
    provider = OpenAIProvider(
        base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
        api_key=os.getenv("LLM_API_KEY")
    )
    return OpenAIModel(
        os.getenv("LLM_CHOICE", "gpt-4-turbo-preview"),
        provider=provider
    )


# Create agent
agent = Agent(
    get_model(),
    deps_type=AgentDependencies,
    system_prompt="You are a helpful research assistant. Use the search tool to find relevant information."
)


@agent.tool
async def search(ctx: RunContext[AgentDependencies], query: str) -> List[Dict[str, Any]]:
    """
    Search for relevant information using semantic similarity.

    Args:
        query: Search query

    Returns:
        List of relevant document chunks
    """
    results = await vector_search(query, limit=5)
    return results


async def chat(message: str):
    """Chat with the agent."""
    deps = AgentDependencies(session_id="demo")
    result = await agent.run(message, deps=deps)
    return result.data


async def main():
    """Main function."""
    if len(sys.argv) < 2:
        print("Usage: python simple-agent.py <question>")
        print('Example: python simple-agent.py "What is machine learning?"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])

    print("=" * 60)
    print("Simple Agentic RAG Example")
    print("=" * 60)
    print(f"\nQuestion: {question}\n")

    # Initialize
    await init_database()

    # Get response
    response = await chat(question)

    print("Answer:")
    print(response)
    print("\n" + "=" * 60)

    # Cleanup
    await db_pool.close()


if __name__ == "__main__":
    asyncio.run(main())
