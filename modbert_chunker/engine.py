from typing import List, Optional

import torch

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
            "RecursiveEngine initialized | depth=%d threshold=%.2f -> %.2f",
            max_depth,
            threshold_start,
            threshold_start - (max_depth * threshold_step),
        )

    def chunk(self, text: str) -> List[Chunk]:
        clean = self.preprocessor.preprocess(text)
        if not clean:
            return []

        # 1. Split giant text into windows that fit into the model's context
        windows = self._get_text_windows(clean)

        # 2. Process each window using the recursive split/merge logic
        all_fragments: List[str] = []
        for i, window in enumerate(windows):
            if len(windows) > 1:
                logger.info(
                    "Processing window %d/%d (%d chars)",
                    i + 1,
                    len(windows),
                    len(window),
                )

            fragments = self._split(window, self.threshold_start, depth=0)
            all_fragments.extend(fragments)

        # 3. Final indexing
        chunks = [Chunk(index=i, content=f) for i, f in enumerate(all_fragments)]
        logger.info("Chunking complete | total_chunks=%d", len(chunks))
        return chunks

    def _get_text_windows(self, text: str) -> List[str]:
        """
        Splits text into strings that are safe for the model to process (within max_length).
        Uses the model to find a semantic split point in the 'safe zone' at the end of each window.
        """
        inputs = self.model.tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        )
        all_ids = inputs["input_ids"][0]
        max_len = self.model.max_length - 2  # buffer for special tokens

        if len(all_ids) <= max_len:
            return [text]

        logger.info(
            "Input exceeds model limit (%d > %d tokens). Splitting into windows...",
            len(all_ids),
            max_len,
        )

        windows: List[str] = []
        curr_pos = 0
        safe_zone_size = 500

        while curr_pos < len(all_ids):
            end_pos = min(curr_pos + max_len, len(all_ids))

            if end_pos == len(all_ids):
                windows.append(self.model.decode_tokens(all_ids[curr_pos:]))
                break

            window_ids = all_ids[curr_pos:end_pos]
            predictions = self.model.predict_on_tokens(window_ids, self.threshold_start)

            split_idx = -1
            zone_start = max(0, len(window_ids) - safe_zone_size)

            for i in range(len(window_ids) - 1, zone_start, -1):
                if predictions[i].item() == 1:
                    split_idx = i
                    break

            if split_idx == -1:
                logger.debug(
                    "No boundary in safe zone at token %d, forcing split.",
                    curr_pos + end_pos,
                )
                split_idx = len(window_ids) - 1

            windows.append(self.model.decode_tokens(window_ids[:split_idx]))
            curr_pos += split_idx

        return windows

    def _split(self, text: str, threshold: float, depth: int) -> List[str]:
        """Recursive split logic."""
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

        return self._merge_small(result)

    def _model_split(self, text: str, threshold: float) -> List[str]:
        """Runs the model and returns fragments based on predicted boundaries."""
        result = self.model.tokenize_and_predict(text, threshold)
        input_ids = result["input_ids"]
        predictions = result["predictions"]

        fragments: List[str] = []
        current_token_ids: List[int] = []

        # Start from 1 to skip [CLS]
        for i in range(1, len(input_ids)):
            token_id = input_ids[i].item()
            is_boundary = predictions[i].item() == 1

            if is_boundary and current_token_ids:
                frag = self.model.decode_tokens(current_token_ids)
                if frag:
                    fragments.append(frag)
                current_token_ids = [token_id]
            else:
                current_token_ids.append(token_id)

        if current_token_ids:
            frag = self.model.decode_tokens(current_token_ids)
            if frag:
                fragments.append(frag)

        return fragments if fragments else [text]

    def _merge_small(self, fragments: List[str]) -> List[str]:
        """Merges fragments smaller than min_chunk_size."""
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
