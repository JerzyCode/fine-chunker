from typing import List, Optional

from modbert_chunker.base import Chunk, Chunker, Preprocessor
from modbert_chunker.model import ChunkingModel
from modbert_chunker.preprocessing import DefaultPreprocessor
from modbert_chunker.utils import get_logger

logger = get_logger("engine")


class RecursiveEngine(Chunker):
    """
    Semantic chunking engine that recursively splits text using a ModernBERT model.
    """

    def __init__(
        self,
        model: ChunkingModel,
        preprocessor: Optional[Preprocessor] = None,
        threshold_start: float = 0.9,
        threshold_step: float = 0.1,
        max_depth: int = 3,
        min_chunk_size: int = 350,
        max_chunk_size: int = 1200,
    ):
        self.model = model
        self.preprocessor = preprocessor or DefaultPreprocessor()
        self.threshold_start = threshold_start
        self.threshold_step = threshold_step
        self.max_depth = max_depth
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size

        logger.debug(
            "RecursiveEngine initialized | threshold_start=%.2f threshold_step=%.2f "
            "max_depth=%d min_chunk_size=%d max_chunk_size=%d",
            threshold_start,
            threshold_step,
            max_depth,
            min_chunk_size,
            max_chunk_size,
        )

    def chunk(self, text: str) -> List[Chunk]:
        clean = self.preprocessor.preprocess(text)
        if not clean:
            logger.warning("Input text is empty after preprocessing.")
            return []

        logger.info("Starting chunking | input_length=%d chars", len(clean))
        fragments = self._split(clean, self.threshold_start, depth=0)
        chunks = [Chunk(index=i, content=f) for i, f in enumerate(fragments)]
        logger.info("Chunking complete | chunks=%d", len(chunks))
        return chunks

    def _split(self, text: str, threshold: float, depth: int) -> List[str]:
        raw_fragments = self._model_split(text, threshold)

        result: List[str] = []
        for fragment in raw_fragments:
            flen = len(fragment)

            if flen > self.max_chunk_size and depth < self.max_depth:
                next_threshold = threshold - self.threshold_step
                if next_threshold > 0:
                    sub = self._split(fragment, next_threshold, depth + 1)
                    result.extend(sub)
                    continue

            result.append(fragment)

        merged = self._merge_small(result)
        return merged

    def _model_split(self, text: str, threshold: float) -> List[str]:
        result = self.model.tokenize_and_predict(text, threshold)
        input_ids = result["input_ids"]
        predictions = result["predictions"]

        fragments: List[str] = []
        current_token_ids: List[int] = []

        # Skip [CLS] at index 0
        for i in range(1, len(input_ids)):
            token_id = input_ids[i].item()
            is_boundary = predictions[i].item() == 1

            if is_boundary and current_token_ids:
                text_fragment = self.model.decode_tokens(current_token_ids)
                if text_fragment:
                    fragments.append(text_fragment)
                current_token_ids = [token_id]
            else:
                current_token_ids.append(token_id)

        if current_token_ids:
            text_fragment = self.model.decode_tokens(current_token_ids)
            if text_fragment:
                fragments.append(text_fragment)

        return fragments if fragments else [text]

    def _merge_small(self, fragments: List[str]) -> List[str]:
        if not fragments:
            return fragments

        merged: List[str] = [fragments[0]]
        for fragment in fragments[1:]:
            would_be_size = len(merged[-1]) + 1 + len(fragment)
            if (
                len(merged[-1]) < self.min_chunk_size
                and would_be_size <= self.max_chunk_size
            ):
                merged[-1] = merged[-1] + " " + fragment
            else:
                merged.append(fragment)

        return merged
