from typing import List, Optional

from modbert_chunker.chunker import Chunk, Chunker
from modbert_chunker.file_parser import FileParser, FileType
from modbert_chunker.log import get_logger
from modbert_chunker.model import ChunkingModel
from modbert_chunker.preprocessing import DefaultPreprocessor, Preprocessor

logger = get_logger("recursive_chunker")


class RecursiveChunker(Chunker):
    """
    Semantic chunker that recursively splits text using a trained ChunkingModel.

    The algorithm works in passes:
    1. Chunk the full text at ``threshold_start`` (conservative — few cuts).
    2. Any fragment larger than ``max_chunk_size`` is recursively split at a
       lower threshold (``threshold - threshold_step``), up to ``max_depth``
       times.
    3. After each split level, adjacent fragments that are smaller than
       ``min_chunk_size`` are greedily merged with their neighbours so that
       the final chunks stay within the target size range.

    Args:
        model: A loaded :class:`~modbert_chunker.model.ChunkingModel`.
        preprocessor: Text normaliser applied before chunking.
            Defaults to :class:`~modbert_chunker.preprocessing.DefaultPreprocessor`.
        threshold_start: Starting cut threshold (high → fewer cuts).
        threshold_step: How much to lower the threshold on each recursive level.
        max_depth: Maximum number of recursive split passes.
        min_chunk_size: Fragments smaller than this (chars) are never split
            further and will be merged with neighbours when possible.
        max_chunk_size: Fragments larger than this trigger a recursive split.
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
            "RecursiveChunker initialized | threshold_start=%.2f threshold_step=%.2f "
            "max_depth=%d min_chunk_size=%d max_chunk_size=%d",
            threshold_start, threshold_step, max_depth, min_chunk_size, max_chunk_size,
        )

    def chunk(self, text: str) -> List[Chunk]:
        clean = self.preprocessor.preprocess(text)
        if not clean:
            logger.warning("Input text is empty after preprocessing — returning no chunks.")
            return []

        logger.info("Starting chunking | input_length=%d chars", len(clean))
        fragments = self._split(clean, self.threshold_start, depth=0)
        chunks = [Chunk(index=i, content=f) for i, f in enumerate(fragments)]
        logger.info("Chunking complete | chunks=%d", len(chunks))
        return chunks

    def chunk_file(self, data: bytes, file_type: FileType) -> List[Chunk]:
        """Parse *data* bytes according to *file_type* and chunk the resulting text."""
        logger.info("Parsing file | file_type=%s bytes=%d", file_type.value, len(data))
        text = FileParser().parse(data, file_type)
        return self.chunk(text)

    def _split(self, text: str, threshold: float, depth: int) -> List[str]:
        """Recursively split *text* and return a flat list of string fragments."""
        logger.debug("_split | depth=%d threshold=%.2f text_length=%d", depth, threshold, len(text))
        raw_fragments = self._model_split(text, threshold)
        logger.debug("_model_split returned %d fragment(s) at depth=%d", len(raw_fragments), depth)

        result: List[str] = []
        for fragment in raw_fragments:
            flen = len(fragment)

            if flen > self.max_chunk_size and depth < self.max_depth:
                next_threshold = threshold - self.threshold_step
                if next_threshold > 0:
                    logger.debug(
                        "Fragment too large (%d chars) — recursing | depth=%d→%d threshold=%.2f→%.2f",
                        flen, depth, depth + 1, threshold, next_threshold,
                    )
                    sub = self._split(fragment, next_threshold, depth + 1)
                    result.extend(sub)
                    continue

            result.append(fragment)

        merged = self._merge_small(result)
        logger.debug("After merge: %d fragment(s) at depth=%d", len(merged), depth)
        return merged

    def _model_split(self, text: str, threshold: float) -> List[str]:
        """Run the model on *text* and return raw cut fragments."""
        result = self.model.tokenize_and_predict(text, threshold)
        input_ids = result["input_ids"]
        predictions = result["predictions"]

        boundary_count = predictions.sum().item()
        logger.debug(
            "Model prediction | tokens=%d boundaries=%d threshold=%.2f",
            len(input_ids), boundary_count, threshold,
        )

        fragments: List[str] = []
        current_token_ids: List[int] = []

        # Skip token 0 (always [CLS]) — start accumulating from token 1
        for i in range(1, len(input_ids)):
            token_id = input_ids[i].item()
            is_boundary = predictions[i].item() == 1

            if is_boundary and current_token_ids:
                text_fragment = self.model.decode_tokens(current_token_ids)
                if text_fragment:
                    logger.debug("Boundary at token %d → new fragment (%d chars)", i, len(text_fragment))
                    fragments.append(text_fragment)
                current_token_ids = [token_id]
            else:
                current_token_ids.append(token_id)

        if current_token_ids:
            text_fragment = self.model.decode_tokens(current_token_ids)
            if text_fragment:
                fragments.append(text_fragment)

        if not fragments:
            logger.debug("No boundaries found — returning text as single fragment")
            return [text]

        return fragments

    def _merge_small(self, fragments: List[str]) -> List[str]:
        """
        Greedily merge consecutive fragments that are below *min_chunk_size*
        with the following fragment, as long as the result stays within *max_chunk_size*.
        """
        if not fragments:
            return fragments

        merged: List[str] = [fragments[0]]
        for fragment in fragments[1:]:
            would_be_size = len(merged[-1]) + 1 + len(fragment)
            if len(merged[-1]) < self.min_chunk_size and would_be_size <= self.max_chunk_size:
                logger.debug(
                    "Merging fragment (%d chars) into previous (%d chars) — below min_chunk_size",
                    len(fragment), len(merged[-1]),
                )
                merged[-1] = merged[-1] + " " + fragment
            else:
                merged.append(fragment)

        return merged
