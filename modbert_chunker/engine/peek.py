from typing import List, Optional, Tuple

import torch

from modbert_chunker.base import Chunk, Chunker, Preprocessor
from modbert_chunker.model import ChunkingModel
from modbert_chunker.preprocessing import DefaultPreprocessor
from modbert_chunker.utils import get_logger

logger = get_logger("engine.peek")


class PeakDetectionEngine(Chunker):
    def __init__(
        self,
        model: ChunkingModel,
        max_chunk_size: int = 800,
        min_chunk_size: int = 0,
        treshold: float = 0.5,
        context_overlap: Optional[int] = None,
        preprocessor: Optional[Preprocessor] = None,
    ):
        self.model = model
        self.preprocessor = preprocessor or DefaultPreprocessor()
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.context_tokens_overlap = (
            self.model.max_length // 2 if context_overlap is None else context_overlap
        )
        self.threshold = treshold

    def chunk(self, text: str) -> List[Chunk]:
        text = self.preprocessor.preprocess(text) if self.preprocessor else text
        tokens, probs = self._get_full_probability_map(text)

        chunks_text = []
        start_idx = 0

        chars_per_token = len(text) / len(tokens)
        max_tokens = int(self.max_chunk_size / chars_per_token)
        min_tokens = int(self.min_chunk_size / chars_per_token)

        while start_idx < len(tokens):
            end_search = min(start_idx + max_tokens, len(tokens))

            if end_search == len(tokens):
                chunks_text.append(self.model.decode_tokens(tokens[start_idx:]))
                break

            search_zone_start = start_idx + min_tokens
            search_zone_end = end_search

            zone_probs = probs[search_zone_start:search_zone_end]
            max_val, relative_idx = torch.max(zone_probs, dim=0)

            if max_val.item() >= self.threshold:
                cut_point = search_zone_start + relative_idx.item()
            else:
                cut_point = search_zone_end

            chunk_ids = tokens[start_idx : cut_point + 1]
            chunks_text.append(self.model.decode_tokens(chunk_ids))

            start_idx = cut_point + 1

        return [Chunk(index=i, content=c) for i, c in enumerate(chunks_text)]

    def _get_full_probability_map(self, text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        inputs = self.model.tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        ).to(self.model.transformer.device)

        all_input_ids = inputs["input_ids"][0]
        total_len = all_input_ids.size(0)

        sum_probs = torch.zeros(
            total_len, device=all_input_ids.device, dtype=torch.float32
        )
        counts = torch.zeros(
            total_len, device=all_input_ids.device, dtype=torch.float32
        )

        cls_id = self.model.tokenizer.cls_token_id
        sep_id = self.model.tokenizer.sep_token_id

        stride = self.model.max_length - self.context_tokens_overlap
        max_len = self.model.max_length - 2  # [CLS] and [SEP]

        for start_i in range(0, total_len, stride):
            end_i = min(start_i + max_len, total_len)
            window_ids = all_input_ids[start_i:end_i]

            batch_input = torch.cat(
                [
                    torch.tensor([cls_id], device=all_input_ids.device),
                    window_ids,
                    torch.tensor([sep_id], device=all_input_ids.device),
                ]
            ).unsqueeze(0)

            with torch.no_grad():
                output = self.model(batch_input)
                logits = output["logits"][0]  # [seq_len, 2]

                probs = torch.softmax(logits, dim=-1)[1:-1, 1]
                probs = probs[: window_ids.size(0)]

            sum_probs[start_i : start_i + probs.size(0)] += probs
            counts[start_i : start_i + probs.size(0)] += 1

            if end_i == total_len:
                break

        final_probs = sum_probs / counts
        return all_input_ids, final_probs
