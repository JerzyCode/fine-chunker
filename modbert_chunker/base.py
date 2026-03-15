from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Protocol, runtime_checkable


@dataclass
class Chunk:
    """Represents a single segment of text with its metadata."""

    index: int
    content: str


class Chunker(ABC):
    """Abstract base class for all chunking implementations."""

    def __init__(self, device: str):
        self.device = device

    @abstractmethod
    def chunk(self, text: str) -> List[Chunk]:
        """Split text into semantic chunks."""
        pass


@runtime_checkable
class Preprocessor(Protocol):
    """Protocol for text preprocessing before chunking."""

    def preprocess(self, text: str) -> str: ...
