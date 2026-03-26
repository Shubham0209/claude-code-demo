#!/usr/bin/env python3
"""
Initialize Postgres database with pgvector extension and schema.

Usage:
    python setup-postgres.py
    python setup-postgres.py --database-url postgresql://user:pass@localhost/rag_db
"""

import os
import sys
import asyncio
import asyncpg
import argparse
from pathlib import Path


async def setup_postgres(database_url: str, schema_file: str):
    """
    Setup Postgres database with pgvector and schema.

    Args:
        database_url: PostgreSQL connection URL
        schema_file: Path to SQL schema file
    """
    print("=" * 60)
    print("Postgres Setup for Agentic RAG")
    print("=" * 60)

    # Connect to database
    print(f"\n1. Connecting to database...")
    try:
        conn = await asyncpg.connect(database_url)
        print("   ✓ Connected successfully")
    except Exception as e:
        print(f"   ✗ Connection failed: {e}")
        sys.exit(1)

    # Check for pgvector extension
    print("\n2. Checking pgvector extension...")
    try:
        result = await conn.fetchval(
            "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')"
        )
        if result:
            print("   ✓ pgvector extension already installed")
        else:
            # Try to install
            print("   Installing pgvector extension...")
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            print("   ✓ pgvector extension installed")
    except Exception as e:
        print(f"   ✗ Failed to install pgvector: {e}")
        print("\n   Make sure pgvector is installed on your Postgres server:")
        print("   - Docker: use pgvector/pgvector:pg16 image")
        print("   - macOS: brew install pgvector")
        print("   - Ubuntu: apt-get install postgresql-16-pgvector")
        await conn.close()
        sys.exit(1)

    # Load and execute schema
    print("\n3. Loading schema...")
    try:
        schema_path = Path(schema_file)
        if not schema_path.exists():
            raise FileNotFoundError(f"Schema file not found: {schema_file}")

        with open(schema_path, 'r') as f:
            schema_sql = f.read()

        print("   ✓ Schema file loaded")
    except Exception as e:
        print(f"   ✗ Failed to load schema: {e}")
        await conn.close()
        sys.exit(1)

    # Execute schema
    print("\n4. Creating tables and functions...")
    try:
        await conn.execute(schema_sql)
        print("   ✓ Schema created successfully")
    except Exception as e:
        print(f"   ✗ Schema creation failed: {e}")
        await conn.close()
        sys.exit(1)

    # Verify tables
    print("\n5. Verifying tables...")
    try:
        tables = await conn.fetch(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'public'
            ORDER BY table_name
            """
        )

        expected_tables = {'documents', 'chunks', 'sessions', 'messages'}
        found_tables = {row['table_name'] for row in tables}

        for table in expected_tables:
            if table in found_tables:
                print(f"   ✓ {table}")
            else:
                print(f"   ✗ {table} (missing)")

    except Exception as e:
        print(f"   ✗ Verification failed: {e}")
        await conn.close()
        sys.exit(1)

    # Verify functions
    print("\n6. Verifying functions...")
    try:
        functions = await conn.fetch(
            """
            SELECT routine_name
            FROM information_schema.routines
            WHERE routine_schema = 'public'
            AND routine_type = 'FUNCTION'
            """
        )

        expected_functions = {'match_chunks', 'hybrid_search', 'get_document_chunks'}
        found_functions = {row['routine_name'] for row in functions}

        for func in expected_functions:
            if func in found_functions:
                print(f"   ✓ {func}()")
            else:
                print(f"   ✗ {func}() (missing)")

    except Exception as e:
        print(f"   ✗ Function verification failed: {e}")

    await conn.close()

    print("\n" + "=" * 60)
    print("Setup Complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Update .env file with DATABASE_URL")
    print("2. Run: python scripts/test-connections.py")
    print("3. Start ingesting documents")


def main():
    parser = argparse.ArgumentParser(description="Setup Postgres for Agentic RAG")
    parser.add_argument(
        "--database-url",
        default=os.getenv("DATABASE_URL", "postgresql://rag_user:changeme@localhost/rag_db"),
        help="PostgreSQL connection URL"
    )
    parser.add_argument(
        "--schema-file",
        default="../assets/schemas/postgres-schema.sql",
        help="Path to schema SQL file"
    )

    args = parser.parse_args()

    # Convert relative path to absolute
    script_dir = Path(__file__).parent
    schema_path = (script_dir / args.schema_file).resolve()

    asyncio.run(setup_postgres(args.database_url, str(schema_path)))


if __name__ == "__main__":
    main()
