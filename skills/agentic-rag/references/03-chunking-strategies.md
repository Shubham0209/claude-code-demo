# Chunking Strategies for RAG

Complete guide to intelligent document chunking with HybridChunker and SimpleChunker.

## Overview

Chunking is critical for RAG systems. Good chunks:
- **Fit embedding model limits**: Stay within token constraints (typically 512-1024 tokens)
- **Preserve semantic meaning**: Don't split mid-sentence or mid-concept
- **Include context**: Maintain heading hierarchy and document structure
- **Enable retrieval**: Sized appropriately for answering questions

## HybridChunker (Recommended)

Docling's HybridChunker combines structure-awareness with token-precision.

### Core Concepts

```python
from docling.chunking import HybridChunker
from transformers import AutoTokenizer

# Initialize tokenizer
tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

# Create chunker
chunker = HybridChunker(
    tokenizer=tokenizer,
    max_tokens=512,         # Max tokens per chunk
    merge_peers=True        # Merge small adjacent chunks
)

# Chunk a DoclingDocument
chunks = list(chunker.chunk(dl_doc=docling_document))

# Get contextualized text (includes headings)
for chunk in chunks:
    text_with_context = chunker.contextualize(chunk=chunk)
```

### Key Features

#### 1. Token-Aware Chunking

Uses actual tokenizer, not character estimates:

```python
# Bad: Character-based estimate
estimated_tokens = len(text) // 4  # Rough approximation

# Good: Actual token count
tokens = tokenizer.encode(text)
actual_token_count = len(tokens)  # Precise

# HybridChunker uses actual tokenizer internally
chunker = HybridChunker(tokenizer=tokenizer, max_tokens=512)
```

#### 2. Structure Preservation

Respects document hierarchy:

```markdown
# Chapter 1: Introduction

## 1.1 Overview

This chapter introduces...

## 1.2 Background

Prior work shows...
```

Chunks maintain heading context:
```
Chunk 0: "# Chapter 1: Introduction\n## 1.1 Overview\nThis chapter introduces..."
Chunk 1: "# Chapter 1: Introduction\n## 1.2 Background\nPrior work shows..."
```

#### 3. Semantic Boundaries

Respects:
- Paragraphs
- Sections
- Tables (kept together)
- Code blocks (kept together)
- Lists

#### 4. Contextualized Output

```python
# Basic chunk text
chunk.text
# "This chapter introduces the main concepts."

# Contextualized text (with headings)
chunker.contextualize(chunk=chunk)
# "# Chapter 1: Introduction\n## 1.1 Overview\nThis chapter introduces the main concepts."
```

### Complete Example

```python
from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker
from transformers import AutoTokenizer
from dataclasses import dataclass
from typing import List, Optional, Any

@dataclass
class DocumentChunk:
    """Represents a document chunk."""
    content: str
    index: int
    start_char: int
    end_char: int
    metadata: dict
    token_count: int

class DoclingHybridChunker:
    """Wrapper for HybridChunker with production features."""

    def __init__(self, max_tokens: int = 512):
        # Initialize tokenizer
        model_id = "sentence-transformers/all-MiniLM-L6-v2"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        # Create HybridChunker
        self.chunker = HybridChunker(
            tokenizer=self.tokenizer,
            max_tokens=max_tokens,
            merge_peers=True
        )

    async def chunk_document(
        self,
        content: str,
        title: str,
        source: str,
        metadata: Optional[dict] = None,
        docling_doc: Optional[Any] = None
    ) -> List[DocumentChunk]:
        """
        Chunk document using HybridChunker.

        Args:
            content: Document content (markdown)
            title: Document title
            source: Document source
            metadata: Additional metadata
            docling_doc: DoclingDocument from converter

        Returns:
            List of document chunks
        """
        if not docling_doc:
            raise ValueError("HybridChunker requires DoclingDocument")

        base_metadata = {
            "title": title,
            "source": source,
            "chunk_method": "hybrid",
            **(metadata or {})
        }

        # Chunk the document
        chunk_iter = self.chunker.chunk(dl_doc=docling_doc)
        chunks = list(chunk_iter)

        # Convert to DocumentChunk objects
        document_chunks = []
        current_pos = 0

        for i, chunk in enumerate(chunks):
            # Get contextualized text
            contextualized_text = self.chunker.contextualize(chunk=chunk)

            # Count tokens
            token_count = len(self.tokenizer.encode(contextualized_text))

            # Create chunk
            chunk_metadata = {
                **base_metadata,
                "total_chunks": len(chunks),
                "token_count": token_count,
                "has_context": True
            }

            document_chunks.append(DocumentChunk(
                content=contextualized_text.strip(),
                index=i,
                start_char=current_pos,
                end_char=current_pos + len(contextualized_text),
                metadata=chunk_metadata,
                token_count=token_count
            ))

            current_pos += len(contextualized_text)

        return document_chunks

# Usage
chunker = DoclingHybridChunker(max_tokens=512)

# Convert document
converter = DocumentConverter()
result = converter.convert("document.pdf")

# Chunk with HybridChunker
chunks = await chunker.chunk_document(
    content=result.document.export_to_markdown(),
    title="My Document",
    source="document.pdf",
    docling_doc=result.document  # Pass DoclingDocument
)

for chunk in chunks:
    print(f"Chunk {chunk.index}: {chunk.token_count} tokens")
```

### Configuration Options

```python
# Conservative (smaller chunks, more context)
HybridChunker(
    tokenizer=tokenizer,
    max_tokens=256,      # Smaller chunks
    merge_peers=False    # Don't merge
)

# Balanced (recommended)
HybridChunker(
    tokenizer=tokenizer,
    max_tokens=512,      # Standard size
    merge_peers=True     # Merge small chunks
)

# Aggressive (larger chunks, less granular)
HybridChunker(
    tokenizer=tokenizer,
    max_tokens=1024,     # Larger chunks
    merge_peers=True     # Merge small chunks
)
```

## SimpleChunker (Fallback)

Fast paragraph-based chunking when HybridChunker isn't available.

### Implementation

```python
import re
from typing import List, Optional, Dict, Any
from dataclasses import dataclass

@dataclass
class ChunkingConfig:
    """Configuration for chunking."""
    chunk_size: int = 1000
    chunk_overlap: int = 200
    max_chunk_size: int = 2000
    min_chunk_size: int = 100

class SimpleChunker:
    """Simple paragraph-based chunker."""

    def __init__(self, config: ChunkingConfig):
        self.config = config

    async def chunk_document(
        self,
        content: str,
        title: str,
        source: str,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs  # Ignore extra args like docling_doc
    ) -> List[DocumentChunk]:
        """
        Chunk document using paragraph-based rules.

        Args:
            content: Document content
            title: Document title
            source: Document source
            metadata: Additional metadata

        Returns:
            List of document chunks
        """
        if not content.strip():
            return []

        base_metadata = {
            "title": title,
            "source": source,
            "chunk_method": "simple",
            **(metadata or {})
        }

        # Split on double newlines (paragraphs)
        paragraphs = re.split(r'\n\s*\n', content)

        chunks = []
        current_chunk = ""
        current_pos = 0
        chunk_index = 0

        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue

            # Check if adding this paragraph exceeds chunk size
            potential_chunk = (
                current_chunk + "\n\n" + paragraph
                if current_chunk
                else paragraph
            )

            if len(potential_chunk) <= self.config.chunk_size:
                current_chunk = potential_chunk
            else:
                # Save current chunk
                if current_chunk:
                    chunks.append(self._create_chunk(
                        current_chunk,
                        chunk_index,
                        current_pos,
                        current_pos + len(current_chunk),
                        base_metadata.copy()
                    ))

                    current_pos += len(current_chunk)
                    chunk_index += 1

                # Start new chunk
                current_chunk = paragraph

        # Add final chunk
        if current_chunk:
            chunks.append(self._create_chunk(
                current_chunk,
                chunk_index,
                current_pos,
                current_pos + len(current_chunk),
                base_metadata.copy()
            ))

        # Update total chunks
        for chunk in chunks:
            chunk.metadata["total_chunks"] = len(chunks)

        return chunks

    def _create_chunk(
        self,
        content: str,
        index: int,
        start_pos: int,
        end_pos: int,
        metadata: Dict[str, Any]
    ) -> DocumentChunk:
        """Create a DocumentChunk object."""
        # Rough token estimation
        token_count = len(content) // 4

        return DocumentChunk(
            content=content.strip(),
            index=index,
            start_char=start_pos,
            end_char=end_pos,
            metadata=metadata,
            token_count=token_count
        )
```

## Decision Matrix

| Factor | HybridChunker | SimpleChunker |
|--------|---------------|---------------|
| **Accuracy** | Token-precise | Character estimates |
| **Structure** | Preserved | Lost |
| **Context** | Heading hierarchy included | No context |
| **Speed** | Fast | Faster |
| **Dependencies** | Transformers + Docling | None |
| **Use Case** | Production RAG | Quick prototypes |
| **Document Types** | PDF, DOCX, complex | Plain text, markdown |

## When to Use Each

### Use HybridChunker When:
- Documents have structure (PDFs, presentations, technical docs)
- Token precision matters (embedding model limits)
- Context is important (headings provide meaning)
- Production RAG system

### Use SimpleChunker When:
- Plain text or markdown files
- Speed is critical
- No DoclingDocument available
- Quick prototyping

## Factory Pattern

```python
def create_chunker(config: ChunkingConfig):
    """Create appropriate chunker based on configuration."""
    if config.use_semantic_splitting:
        return DoclingHybridChunker(config)
    else:
        return SimpleChunker(config)

# Usage
config = ChunkingConfig(
    chunk_size=1000,
    use_semantic_splitting=True  # Use HybridChunker
)

chunker = create_chunker(config)
```

## Chunk Size Recommendations

| Embedding Model | Max Tokens | Recommended Chunk Size |
|-----------------|------------|------------------------|
| text-embedding-3-small | 8191 | 512 |
| text-embedding-3-large | 8191 | 512-1024 |
| all-MiniLM-L6-v2 | 512 | 256-512 |
| BGE-base-en-v1.5 | 512 | 256-512 |
| Cohere embed-english-v3.0 | 512 | 512 |

**General rule**: Use 50-70% of model's max tokens to leave room for query + context.

## Best Practices

1. **Always use HybridChunker for structured documents**: PDFs, presentations, technical docs
2. **Pass DoclingDocument**: Required for HybridChunker to work
3. **Use contextualize()**: Include heading hierarchy for better retrieval
4. **Match tokenizer to embedding model**: Use same tokenizer family
5. **Tune max_tokens**: Start with 512, adjust based on retrieval quality
6. **Test chunk quality**: Manually review chunks for semantic coherence
7. **Monitor token counts**: Ensure chunks don't exceed embedding limits
8. **Handle fallback**: Use SimpleChunker when DoclingDocument unavailable

## Next Steps

- **Embedding**: Generate embeddings for chunks (see `06-search-strategies.md`)
- **Storage**: Store chunks in Postgres (see `02-database-setup.md`)
- **Retrieval**: Implement vector search (see `06-search-strategies.md`)
