# modbert-chunker 🚀

Semantic text chunking using a fine-tuned **ModernBERT** model with recursive splitting and support for extremely long documents.

This library divides your text into meaningful segments based on semantic boundaries rather than just character counts or newline characters. It uses a token-classification approach where the model predicts the ideal points to "cut" the text.

## Key Features

- **Fine-tuned ModernBERT**: Uses a state-of-the-art encoder model optimized for semantic boundaries.
- **Recursive Splitting**: Automatically drills down into large chunks with decreasing thresholds to ensure everything fits your target size while remaining semantically coherent.
- **Long Text Support**: Implements an intelligent sliding window system to process documents of any length (books, reports, etc.) without losing context.
- **Hugging Face Integration**: Zero configuration required - models and tokenizers are fetched automatically from the Hub.
- **Hardware Agnostic**: Runs smoothly on **CUDA (GPU)** or **CPU**.

## Installation

```bash
pip install modbert-chunker
```

Or using `uv`:

```bash
uv add modbert-chunker
```

## Quick Start

```python
from modbert_chunker import Chunker

# 1. Load the model (automatically downloads from Hugging Face)
chunker = Chunker.from_pretrained(device="cuda") # or "cpu"

# 2. Chunk your text
text = "Your long document content..."
chunks = chunker.chunk(text)

# 3. Use the results
for chunk in chunks:
    print(f"Chunk {chunk.index}: {chunk.content[:100]}...")
```

## Advanced Usage

You can fine-tune the chunking behavior using several parameters:

```python
chunker = Chunker.from_pretrained(
    device="cuda",
    threshold_start=0.5,  # Starting sensitivity (higher = fewer chunks)
    threshold_step=0.1,   # How much to lower threshold when a chunk is too big
    max_chunk_size=1000,  # Target maximum characters per chunk
    min_chunk_size=350,   # Minimum characters (merges small fragments)
    max_depth=3           # How many times to try splitting a single big chunk
)
```

### Logging

To see what's happening under the hood (useful for long documents):

```python
import logging
from modbert_chunker import set_log_level

logging.basicConfig(level=logging.INFO)
set_log_level(logging.INFO)
```

## How it Works

1. **Windowing**: If the text is extremely long, it's divided into semantic windows of ~8000 tokens.
2. **Prediction**: The ModernBERT model identifies "start of chunk" tokens.
3. **Recursive Refinement**: If a resulting chunk is larger than `max_chunk_size`, the library re-scans just that fragment with a lower sensitivity threshold.
4. **Stability Merge**: Finally, very small fragments are merged with their neighbors to maintain a consistent chunk size for your RAG or LLM application.

## Author

Developed by **Jerzy Boksa**.
Model hosted at: [jboksa/modbert-chunker-base](https://huggingface.co/jboksa/modbert-chunker-base)
