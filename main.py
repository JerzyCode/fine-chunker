from modbert_chunker.file_parser import FileType
from modbert_chunker.model import ModelLoader
from modbert_chunker.recursive_chunker import RecursiveChunker

_MODEL_PATH = "models/best_model.pt"
_TEXT_PATH = "data/example.txt"


def load_text(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


model_loader = ModelLoader(_MODEL_PATH)
chunker = RecursiveChunker(
    model=model_loader.model, threshold_start=0.5, max_depth=4, max_chunk_size=1000
)

# --- chunk via chunk_file (bytes) ---
with open(_TEXT_PATH, "rb") as f:
    data = f.read()

chunks = chunker.chunk_file(data, FileType.TXT)

print(f"Loaded {len(data)} bytes from '{_TEXT_PATH}'")
print(f"Found {len(chunks)} chunks:")
print("=" * 60)
for chunk in chunks:
    print(f"\n[Chunk {chunk.index}] ({len(chunk.content)} chars)")
    print("-" * 60)
    print(chunk.content)
