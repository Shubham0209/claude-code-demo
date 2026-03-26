#!/usr/bin/env python3
"""
Test all system connections: Postgres, Neo4j, LLM API, Embedding API.

Usage:
    python test-connections.py
"""

import os
import sys
import asyncio
import asyncpg
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


async def test_postgres():
    """Test Postgres connection and pgvector."""
    print("\n" + "=" * 60)
    print("Testing Postgres Connection")
    print("=" * 60)

    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        print("✗ DATABASE_URL not set in environment")
        return False

    try:
        conn = await asyncpg.connect(database_url)
        print("✓ Connected to Postgres")

        # Test pgvector
        result = await conn.fetchval(
            "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')"
        )
        if result:
            print("✓ pgvector extension installed")
        else:
            print("✗ pgvector extension not found")
            await conn.close()
            return False

        # Test tables
        tables = await conn.fetch(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
        )
        table_names = {row['table_name'] for row in tables}

        required_tables = {'documents', 'chunks', 'sessions', 'messages'}
        for table in required_tables:
            if table in table_names:
                print(f"✓ Table '{table}' exists")
            else:
                print(f"✗ Table '{table}' missing")

        await conn.close()
        return True

    except Exception as e:
        print(f"✗ Postgres connection failed: {e}")
        return False


async def test_neo4j():
    """Test Neo4j connection."""
    print("\n" + "=" * 60)
    print("Testing Neo4j Connection")
    print("=" * 60)

    neo4j_uri = os.getenv("NEO4J_URI")
    neo4j_user = os.getenv("NEO4J_USER")
    neo4j_password = os.getenv("NEO4J_PASSWORD")

    if not all([neo4j_uri, neo4j_user, neo4j_password]):
        print("✗ Neo4j environment variables not set")
        return False

    try:
        from neo4j import AsyncGraphDatabase

        driver = AsyncGraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))

        async with driver.session() as session:
            result = await session.run("RETURN 1 as test")
            record = await result.single()
            if record["test"] == 1:
                print("✓ Connected to Neo4j")
            else:
                print("✗ Neo4j connection test failed")
                await driver.close()
                return False

        await driver.close()
        return True

    except ImportError:
        print("✗ neo4j package not installed (pip install neo4j)")
        return False
    except Exception as e:
        print(f"✗ Neo4j connection failed: {e}")
        return False


async def test_llm_api():
    """Test LLM API connection."""
    print("\n" + "=" * 60)
    print("Testing LLM API Connection")
    print("=" * 60)

    llm_api_key = os.getenv("LLM_API_KEY")
    llm_base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    llm_choice = os.getenv("LLM_CHOICE", "gpt-4-turbo-preview")

    if not llm_api_key:
        print("✗ LLM_API_KEY not set in environment")
        return False

    try:
        import openai

        client = openai.AsyncOpenAI(base_url=llm_base_url, api_key=llm_api_key)

        # Test with simple completion
        response = await client.chat.completions.create(
            model=llm_choice,
            messages=[{"role": "user", "content": "Say 'test'"}],
            max_tokens=10
        )

        if response.choices:
            print(f"✓ Connected to LLM API ({llm_choice})")
            print(f"  Response: {response.choices[0].message.content}")
            return True
        else:
            print("✗ LLM API returned no response")
            return False

    except ImportError:
        print("✗ openai package not installed (pip install openai)")
        return False
    except Exception as e:
        print(f"✗ LLM API connection failed: {e}")
        return False


async def test_embedding_api():
    """Test embedding API connection."""
    print("\n" + "=" * 60)
    print("Testing Embedding API Connection")
    print("=" * 60)

    embedding_api_key = os.getenv("EMBEDDING_API_KEY")
    embedding_base_url = os.getenv("EMBEDDING_BASE_URL", "https://api.openai.com/v1")
    embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

    if not embedding_api_key:
        print("✗ EMBEDDING_API_KEY not set in environment")
        return False

    try:
        import openai

        client = openai.AsyncOpenAI(base_url=embedding_base_url, api_key=embedding_api_key)

        # Test embedding generation
        response = await client.embeddings.create(
            model=embedding_model,
            input="test embedding"
        )

        if response.data and len(response.data[0].embedding) > 0:
            print(f"✓ Connected to Embedding API ({embedding_model})")
            print(f"  Embedding dimension: {len(response.data[0].embedding)}")
            return True
        else:
            print("✗ Embedding API returned no data")
            return False

    except ImportError:
        print("✗ openai package not installed (pip install openai)")
        return False
    except Exception as e:
        print(f"✗ Embedding API connection failed: {e}")
        return False


async def main():
    """Run all connection tests."""
    print("\n" + "=" * 70)
    print("Agentic RAG System Connection Tests")
    print("=" * 70)

    results = {}

    # Test all connections
    results['postgres'] = await test_postgres()
    results['neo4j'] = await test_neo4j()
    results['llm_api'] = await test_llm_api()
    results['embedding_api'] = await test_embedding_api()

    # Summary
    print("\n" + "=" * 70)
    print("Test Summary")
    print("=" * 70)

    all_passed = all(results.values())

    for name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {name}")

    print("=" * 70)

    if all_passed:
        print("\n✓ All tests passed! System is ready.")
        print("\nNext steps:")
        print("1. Run: python scripts/basic-ingestion.py")
        print("2. Start API: python -m uvicorn api:app --reload")
        sys.exit(0)
    else:
        print("\n✗ Some tests failed. Please fix the issues above.")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
