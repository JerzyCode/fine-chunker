from enum import Enum
from pathlib import Path
from typing import List, Optional, Union

from modbert_chunker.base import Chunk, Chunker
from modbert_chunker.model import DEFAULT_MODEL, ChunkingModel, ModelLoader


class ChunkerType(Enum):
    RECURSIVE = "recursive"
    PEAK = "peak"


def _create_engine(type: ChunkerType, model: ChunkingModel, **kwargs) -> Chunker:
    if type == ChunkerType.RECURSIVE:
        from modbert_chunker.engine.recursive import RecursiveEngine

        return RecursiveEngine(model=model, **kwargs)
    elif type == ChunkerType.PEAK:
        from modbert_chunker.engine.peek import PeakDetectionEngine

        return PeakDetectionEngine(model=model, **kwargs)
    else:
        raise ValueError(f"Unsupported chunker type: {type}")


class ModernBertChunker:
    """
    Main entry point for the library. Provides a simple interface to load models
    and chunk text.
    """

    def __init__(self, engine: Chunker):
        self.engine = engine

    @classmethod
    def from_pretrained(
        cls,
        type: ChunkerType = ChunkerType.RECURSIVE,
        model_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        **kwargs,
    ) -> "ModernBertChunker":
        """
        Factory method to create a chunker from a model checkpoint.

        Args:
            model_path: Path to the .pt model file or HF repo ID. Defaults to jboksa/modbert-chunker-base.
            device: 'cuda' or 'cpu'. Auto-detected if None.
            **kwargs: Arguments for RecursiveEngine (threshold_start, max_chunk_size, etc.)
        """
        model_path = str(model_path) if model_path else DEFAULT_MODEL
        loader = ModelLoader(model_path, device=device)
        engine = _create_engine(type, loader.model, **kwargs)
        return cls(engine)

    def chunk(self, text: str) -> List[Chunk]:
        """Chunk a plain text string."""
        return self.engine.chunk(text)
