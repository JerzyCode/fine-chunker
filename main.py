import logging
import sys
import time

from modbert_chunker import Chunker, set_log_level

# Configure logging for the application
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

# Control library logging
set_log_level(logging.INFO)

_MODEL_PATH = "jboksa/modbert-chunker-base"
_TEXT_PATH = "data/example.txt"

print("\n=== ModernBERT Chunker Demo ===\n")

# 1. Initialize Chunker (simple 2-line usage)
start_time = time.time()
chunker = Chunker.from_pretrained(
    device="cpu",  # Can be "npu", "cuda", or "cpu"
    threshold_start=0.5,  # Sensitivity
    max_chunk_size=1000,  # Target max size
)
print(f"Model loaded and compiled in: {time.time() - start_time:.2f} seconds")

# 2. Perform Chunking
with open(_TEXT_PATH, "r", encoding="utf-8") as f:
    text = f.read()

start_time = time.time()
chunks = chunker.chunk(text)
duration = time.time() - start_time

print(f"Total processing time: {duration * 1000:.2f} ms")
print(f"Found {len(chunks)} chunks:")
print("=" * 60)

for chunk in chunks:
    print(f"\n[Chunk {chunk.index}] ({len(chunk.content)} chars)")
    print("-" * 60)
    print(chunk.content)
