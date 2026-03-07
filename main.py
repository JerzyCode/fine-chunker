import time
import logging

from modbert_chunker.file_parser import FileType
from modbert_chunker.log import setup_logging
from modbert_chunker.model import ModelLoader
from modbert_chunker.recursive_chunker import RecursiveChunker

# Initialize logging
setup_logging(level=logging.INFO)

_MODEL_PATH = "models/best_model.pt"
_TEXT_PATH = "data/example.txt"


def load_text(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()

print("\n--- Model Loading ---")
start_time = time.time()
model_loader = ModelLoader(_MODEL_PATH, device="npu")
print(f"Model loaded and compiled in: {time.time() - start_time:.2f} seconds")

chunker = RecursiveChunker(
    model=model_loader.model, threshold_start=0.5, max_depth=4, max_chunk_size=1000
)

# --- chunk via chunk_file (bytes) ---
with open(_TEXT_PATH, "rb") as f:
    data = f.read()

print(f"\n--- Inference Performance (3 warmup runs) ---")
# Warmup
for _ in range(3):
    _ = chunker.chunk_file(data, FileType.TXT)

# Benchmarking
repeats = 10
start_time = time.time()
for _ in range(repeats):
    chunks = chunker.chunk_file(data, FileType.TXT)
end_time = time.time()

avg_time = (end_time - start_time) / repeats
print(f"Average inference time: {avg_time*1000:.2f} ms")
print(f"Loaded {len(data)} bytes from '{_TEXT_PATH}'")
print(f"Found {len(chunks)} chunks:")
print("=" * 60)
for chunk in chunks:
    print(f"\n[Chunk {chunk.index}] ({len(chunk.content)} chars)")
    print("-" * 60)
    print(chunk.content)
