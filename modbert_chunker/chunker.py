from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List


@dataclass
class Chunk:
    index: int
    content: str


class Chunker(ABC):
    """Abstract base class for text chunkers."""

    @abstractmethod
    def chunk(self, text: str) -> List[Chunk]:
        """
        Split *text* into semantic chunks.

        Args:
            text: Input text to chunk.

        Returns:
            Ordered list of :class:`Chunk` objects.
        """
        ...
