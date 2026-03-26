# Document Extraction with Docling

Comprehensive guide to extracting and converting documents for RAG pipelines using Docling.

## Overview

Docling provides unified document conversion across multiple formats with:
- **Layout analysis**: Preserves document structure (headings, tables, lists)
- **Multi-format support**: PDF, DOCX, PPTX, XLSX, HTML, images, audio
- **No OCR setup**: Works out-of-the-box for most formats
- **Markdown export**: Consistent output format for downstream processing

## Core Concepts

### DocumentConverter

The main class for all conversion operations:

```python
from docling.document_converter import DocumentConverter

converter = DocumentConverter()
result = converter.convert("document.pdf")

# Access the DoclingDocument
docling_doc = result.document

# Export to markdown
markdown = docling_doc.export_to_markdown()
```

### DoclingDocument

The internal representation that preserves:
- Document structure (headings, sections, subsections)
- Tables with proper formatting
- Lists and nested lists
- Code blocks and formulas
- Metadata (title, author, creation date)

## Simple PDF Conversion

**Use case**: Convert a PDF to markdown for basic processing.

```python
from docling.document_converter import DocumentConverter

def convert_pdf_to_markdown(pdf_path: str) -> str:
    """Convert PDF to markdown using Docling."""
    # Initialize converter (reusable)
    converter = DocumentConverter()

    # Convert
    result = converter.convert(pdf_path)

    # Export to markdown
    markdown = result.document.export_to_markdown()

    return markdown

# Usage
markdown = convert_pdf_to_markdown("research_paper.pdf")
print(f"Extracted {len(markdown)} characters")
```

**What Docling handles**:
- Complex layouts (multi-column, text wrapping)
- Tables with proper cell boundaries
- Images (extracts captions and alt text)
- Mathematical formulas
- Headers and footers
- Page numbers (preserved or removed based on config)

## Multi-Format Document Processing

**Use case**: Process documents in various formats with unified code.

```python
from docling.document_converter import DocumentConverter
from pathlib import Path
from typing import Dict, Any, Optional

def process_document(file_path: str) -> Optional[Dict[str, Any]]:
    """
    Process any supported document format.

    Supported formats:
    - PDF: .pdf
    - Word: .docx, .doc
    - PowerPoint: .pptx, .ppt
    - Excel: .xlsx, .xls
    - HTML: .html, .htm
    - Markdown: .md
    - Text: .txt

    Returns:
        Dict with document content and metadata, or None if failed
    """
    try:
        converter = DocumentConverter()
        result = converter.convert(file_path)

        # Export to markdown
        markdown = result.document.export_to_markdown()

        # Extract metadata
        metadata = {
            'file_name': Path(file_path).name,
            'file_type': Path(file_path).suffix,
            'content_length': len(markdown),
            'has_tables': 'table' in markdown.lower(),
            'has_images': '![' in markdown,
        }

        return {
            'content': markdown,
            'metadata': metadata,
            'docling_document': result.document  # Keep for HybridChunker
        }

    except Exception as e:
        print(f"Failed to process {file_path}: {e}")
        return None

# Usage: Process multiple documents
documents = [
    'technical-spec.pdf',
    'meeting-notes.docx',
    'presentation.pptx',
    'data-analysis.xlsx',
    'README.md'
]

converter = DocumentConverter()  # Reuse converter
for doc_path in documents:
    doc_data = process_document(doc_path)
    if doc_data:
        print(f"✓ {doc_data['metadata']['file_name']}: {doc_data['metadata']['content_length']} chars")
```

### Format-Specific Handling

#### PDF Documents
- **Best for**: Research papers, reports, technical documentation
- **Docling strengths**: Layout analysis, table extraction, formula handling
- **Tip**: For scanned PDFs, consider using OCR backend

#### Word Documents (.docx, .doc)
- **Best for**: Text-heavy documents with formatting
- **Preserves**: Headings, lists, bold/italic, tables
- **Tip**: Track changes and comments are not extracted

#### PowerPoint (.pptx, .ppt)
- **Best for**: Presentations, slide decks
- **Structure**: Each slide becomes a section
- **Preserves**: Slide titles, bullet points, notes
- **Tip**: Speaker notes are included in export

#### Excel (.xlsx, .xls)
- **Best for**: Spreadsheets, data tables
- **Structure**: Each sheet becomes a section with markdown tables
- **Tip**: Formulas are evaluated, not preserved

#### HTML (.html, .htm)
- **Best for**: Web pages, documentation sites
- **Preserves**: Links, headings, lists, code blocks
- **Tip**: CSS and JavaScript are ignored

## Audio Transcription with Whisper

**Use case**: Transcribe audio files (podcasts, meetings, lectures) for RAG.

### Prerequisites

FFmpeg must be installed:

```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
apt-get install ffmpeg

# Windows (Chocolatey)
choco install ffmpeg

# Windows (Conda)
conda install -c conda-forge ffmpeg
```

### Basic Transcription

```python
from pathlib import Path
from docling.document_converter import DocumentConverter, AudioFormatOption
from docling.datamodel.pipeline_options import AsrPipelineOptions
from docling.datamodel import asr_model_specs
from docling.datamodel.base_models import InputFormat
from docling.pipeline.asr_pipeline import AsrPipeline

def transcribe_audio(audio_path: str) -> str:
    """
    Transcribe audio file using Whisper ASR.

    Supported formats: MP3, WAV, M4A, FLAC

    Args:
        audio_path: Path to audio file

    Returns:
        Transcript as markdown with timestamps
    """
    # Configure ASR pipeline with Whisper Turbo
    pipeline_options = AsrPipelineOptions()
    pipeline_options.asr_options = asr_model_specs.WHISPER_TURBO

    # Create converter with audio configuration
    converter = DocumentConverter(
        format_options={
            InputFormat.AUDIO: AudioFormatOption(
                pipeline_cls=AsrPipeline,
                pipeline_options=pipeline_options,
            )
        }
    )

    # Transcribe (use Path object for best compatibility)
    audio_path = Path(audio_path).resolve()
    result = converter.convert(audio_path)

    # Export with timestamps
    transcript = result.document.export_to_markdown()

    return transcript

# Usage
transcript = transcribe_audio("meeting_recording.mp3")
print(transcript)
```

### Whisper Model Options

```python
from docling.datamodel import asr_model_specs

# Available models (speed vs accuracy trade-off)
pipeline_options.asr_options = asr_model_specs.WHISPER_TINY     # Fastest, less accurate
pipeline_options.asr_options = asr_model_specs.WHISPER_BASE     # Balanced
pipeline_options.asr_options = asr_model_specs.WHISPER_SMALL    # Good accuracy
pipeline_options.asr_options = asr_model_specs.WHISPER_MEDIUM   # Better accuracy
pipeline_options.asr_options = asr_model_specs.WHISPER_LARGE    # Best accuracy, slower
pipeline_options.asr_options = asr_model_specs.WHISPER_TURBO    # Recommended: Fast + accurate
```

**Recommendation**: Use `WHISPER_TURBO` for production (best speed/accuracy balance).

### Transcript Format

Output includes timestamps:

```markdown
[time: 0.0 - 5.2] Hello everyone, welcome to today's meeting.

[time: 5.2 - 12.8] We'll be discussing the Q4 roadmap and priorities.

[time: 12.8 - 20.4] First item on the agenda is the new feature launch.
```

### Parsing Timestamps

```python
import re
from typing import List, Tuple

def extract_segments(transcript: str) -> List[Tuple[float, float, str]]:
    """
    Extract timestamped segments from transcript.

    Returns:
        List of (start_time, end_time, text) tuples
    """
    segments = []

    # Regex pattern for timestamps
    pattern = r'\[time: ([\d.]+) - ([\d.]+)\] (.+?)(?=\[time:|$)'

    for match in re.finditer(pattern, transcript, re.DOTALL):
        start_time = float(match.group(1))
        end_time = float(match.group(2))
        text = match.group(3).strip()

        segments.append((start_time, end_time, text))

    return segments

# Usage
segments = extract_segments(transcript)
for start, end, text in segments:
    print(f"{start:.1f}s - {end:.1f}s: {text}")
```

## Production Ingestion Pipeline

**Use case**: Robust document ingestion with error handling and format detection.

```python
import os
import logging
from pathlib import Path
from typing import Optional, Tuple
from docling.document_converter import DocumentConverter, AudioFormatOption
from docling.datamodel.pipeline_options import AsrPipelineOptions
from docling.datamodel import asr_model_specs
from docling.datamodel.base_models import InputFormat
from docling.pipeline.asr_pipeline import AsrPipeline

logger = logging.getLogger(__name__)

class DocumentIngestion:
    """Production-ready document ingestion with Docling."""

    def __init__(self):
        # Initialize base converter
        self.base_converter = DocumentConverter()

        # Initialize audio converter (lazy-loaded)
        self._audio_converter = None

    def _get_audio_converter(self) -> DocumentConverter:
        """Lazy-load audio converter to avoid FFmpeg check until needed."""
        if self._audio_converter is None:
            pipeline_options = AsrPipelineOptions()
            pipeline_options.asr_options = asr_model_specs.WHISPER_TURBO

            self._audio_converter = DocumentConverter(
                format_options={
                    InputFormat.AUDIO: AudioFormatOption(
                        pipeline_cls=AsrPipeline,
                        pipeline_options=pipeline_options,
                    )
                }
            )

        return self._audio_converter

    def read_document(self, file_path: str) -> Tuple[str, Optional[Any]]:
        """
        Read document content from file - supports multiple formats.

        Returns:
            Tuple of (markdown_content, docling_document)
            docling_document is None for text files and audio files
        """
        file_ext = os.path.splitext(file_path)[1].lower()

        # Audio formats - transcribe with Whisper ASR
        audio_formats = ['.mp3', '.wav', '.m4a', '.flac']
        if file_ext in audio_formats:
            try:
                content = self._transcribe_audio(file_path)
                return (content, None)  # No DoclingDocument for audio
            except Exception as e:
                logger.error(f"Audio transcription failed: {e}")
                return (f"[Error: Could not transcribe audio file]", None)

        # Docling-supported formats
        docling_formats = ['.pdf', '.docx', '.doc', '.pptx', '.ppt',
                          '.xlsx', '.xls', '.html', '.htm']

        if file_ext in docling_formats:
            try:
                logger.info(f"Converting {file_ext} file: {os.path.basename(file_path)}")

                result = self.base_converter.convert(file_path)
                markdown_content = result.document.export_to_markdown()

                logger.info(f"Successfully converted {os.path.basename(file_path)}")

                # Return both markdown and DoclingDocument for HybridChunker
                return (markdown_content, result.document)

            except Exception as e:
                logger.error(f"Docling conversion failed for {file_path}: {e}")

                # Fall back to raw text if Docling fails
                logger.warning(f"Falling back to raw text for {file_path}")
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        return (f.read(), None)
                except:
                    return (f"[Error: Could not read file]", None)

        # Text-based formats (read directly)
        else:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    return (f.read(), None)
            except UnicodeDecodeError:
                # Try with different encoding
                with open(file_path, 'r', encoding='latin-1') as f:
                    return (f.read(), None)

    def _transcribe_audio(self, file_path: str) -> str:
        """Transcribe audio file using Whisper ASR."""
        audio_path = Path(file_path).resolve()

        logger.info(f"Transcribing audio: {audio_path.name}")

        # Verify file exists
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # Get audio converter
        converter = self._get_audio_converter()

        # Transcribe
        result = converter.convert(audio_path)
        markdown_content = result.document.export_to_markdown()

        logger.info(f"Successfully transcribed {os.path.basename(file_path)}")
        return markdown_content

# Usage
ingestion = DocumentIngestion()
content, docling_doc = ingestion.read_document("research_paper.pdf")

# For HybridChunker
if docling_doc is not None:
    chunks = hybrid_chunker.chunk(dl_doc=docling_doc)
else:
    # Fallback to simple chunking
    chunks = simple_chunker.chunk(content)
```

## Error Handling Patterns

### Common Errors and Solutions

#### 1. FileNotFoundError

```python
try:
    result = converter.convert(file_path)
except FileNotFoundError:
    print(f"File not found: {file_path}")
    print("Check that the path is correct and file exists")
```

#### 2. Conversion Errors

```python
try:
    result = converter.convert(file_path)
    markdown = result.document.export_to_markdown()
except Exception as e:
    logger.error(f"Conversion failed: {e}")

    # Fallback: Try reading as plain text
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            markdown = f.read()
        logger.warning("Fell back to plain text reading")
    except:
        markdown = f"[Error: Could not process {file_path}]"
```

#### 3. FFmpeg Not Found (Audio)

```python
import shutil

def check_ffmpeg() -> bool:
    """Check if FFmpeg is available."""
    return shutil.which('ffmpeg') is not None

if not check_ffmpeg():
    print("FFmpeg not found. Install it to enable audio transcription:")
    print("  macOS: brew install ffmpeg")
    print("  Linux: apt-get install ffmpeg")
    print("  Windows: choco install ffmpeg")
```

#### 4. Memory Issues (Large Files)

```python
import os

def check_file_size(file_path: str, max_size_mb: int = 100) -> bool:
    """Check if file is under size limit."""
    size_mb = os.path.getsize(file_path) / (1024 * 1024)
    return size_mb <= max_size_mb

if not check_file_size(file_path, max_size_mb=100):
    print(f"File too large: {file_path}")
    print("Consider processing in chunks or increasing memory")
```

## Performance Optimization

### Reuse Converter Instances

```python
# Bad: Creates new converter for each file (slow)
for file_path in files:
    converter = DocumentConverter()  # Slow initialization
    result = converter.convert(file_path)

# Good: Reuse converter instance
converter = DocumentConverter()
for file_path in files:
    result = converter.convert(file_path)
```

### Batch Processing

```python
from concurrent.futures import ThreadPoolExecutor, as_completed

def batch_convert_documents(file_paths: List[str], max_workers: int = 4) -> List[Dict]:
    """Convert multiple documents in parallel."""
    results = []

    def convert_single(file_path: str) -> Dict:
        converter = DocumentConverter()  # Thread-safe
        result = converter.convert(file_path)
        return {
            'file': file_path,
            'content': result.document.export_to_markdown(),
            'docling_doc': result.document
        }

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(convert_single, fp): fp for fp in file_paths}

        for future in as_completed(futures):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                file_path = futures[future]
                print(f"Failed to convert {file_path}: {e}")

    return results

# Usage
files = ['doc1.pdf', 'doc2.docx', 'doc3.pptx']
results = batch_convert_documents(files, max_workers=4)
```

## Metadata Extraction

```python
def extract_title(content: str, file_path: str) -> str:
    """Extract document title from content or filename."""
    # Try first heading
    lines = content.split('\n')
    for line in lines:
        line = line.strip()
        if line.startswith('# '):
            return line[2:].strip()

    # Fall back to filename
    return Path(file_path).stem.replace('-', ' ').replace('_', ' ').title()

def extract_metadata(file_path: str, content: str) -> Dict[str, Any]:
    """Extract comprehensive metadata."""
    return {
        'source': file_path,
        'title': extract_title(content, file_path),
        'file_type': Path(file_path).suffix,
        'file_size': os.path.getsize(file_path),
        'content_length': len(content),
        'word_count': len(content.split()),
        'has_tables': 'table' in content.lower() or '|' in content,
        'has_code': '```' in content,
        'num_headings': content.count('\n# ') + content.count('\n## '),
    }
```

## Best Practices

1. **Reuse Converters**: Initialize once, use for multiple files
2. **Error Handling**: Always wrap conversion in try-except
3. **Keep DoclingDocument**: Pass to HybridChunker for structure-aware chunking
4. **Format Detection**: Use file extensions to route to appropriate handler
5. **Fallback Strategy**: Plain text reading if Docling fails
6. **Memory Management**: Check file sizes before processing
7. **Parallel Processing**: Use ThreadPoolExecutor for batch conversion
8. **Metadata Tracking**: Extract and store metadata for each document

## Next Steps

- **Chunking**: Use HybridChunker with the DoclingDocument for intelligent splitting
- **Embedding**: Generate embeddings for chunks (see `06-search-strategies.md`)
- **Storage**: Store chunks in Postgres with pgvector (see `02-database-setup.md`)
- **Knowledge Graph**: Extract entities and relationships with Graphiti (see `04-knowledge-graphs.md`)
