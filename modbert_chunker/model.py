import os
from typing import List, Optional

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModel, AutoTokenizer

from modbert_chunker.utils import get_logger

logger = get_logger("model")

DEFAULT_MODEL = "jboksa/modbert-chunker-base"


class ChunkingModel(nn.Module):
    """
    Token-level classification model for semantic chunking.

    ``forward`` returns raw logits of shape ``[batch, seq_len, 2]``.
    Label 1 on a token means it is the start of a new chunk;
    label 0 means the token continues the current chunk.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        dtype: torch.dtype = torch.float16,
        use_flash_attention: bool = False,
        max_length: int = 8192,
    ):
        super().__init__()

        self.model_name = model_name
        self.num_labels = 2
        self.dropout = 0.1
        self.dtype = dtype
        self.max_length = 8192

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.config = AutoConfig.from_pretrained(model_name)

        self.transformer = AutoModel.from_config(
            self.config,
            trust_remote_code=True,
            attn_implementation="flash_attention_2" if use_flash_attention else "eager",
            dtype=dtype,
        )

        hidden_size = self.config.hidden_size

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(hidden_size, self.num_labels),
        ).to(dtype)

    def forward(self, input_ids: torch.Tensor, threshold: float = 0.5) -> dict:
        outputs = self.transformer(input_ids=input_ids, return_dict=True)
        sequence_output = outputs.last_hidden_state  # [batch, seq_len, hidden]
        logits = self.classifier(sequence_output)  # [batch, seq_len, num_labels]
        probs = torch.softmax(logits, dim=-1)  # [batch, seq_len, 2]
        predictions = (probs[..., 1] >= threshold).int()  # [batch, seq_len]
        return {"logits": logits, "predictions": predictions}

    def tokenize_and_predict(self, text: str, threshold: float = 0.5) -> dict:
        """
        Tokenize *text*, run inference, and return a dict with:
        - ``input_ids``: 1-D tensor of token IDs ``[seq_len]``
        - ``predictions``: 1-D int tensor of boundary labels ``[seq_len]``
        """
        device = next(self.parameters()).device
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        ).to(device)

        logger.debug("Tokenized input length: %d tokens", inputs["input_ids"].shape[1])

        with torch.no_grad():
            output = self(input_ids=inputs["input_ids"], threshold=threshold)

        return {
            "input_ids": inputs["input_ids"][0],
            "predictions": output["predictions"][0],
        }

    def predict_on_tokens(
        self, input_ids: torch.Tensor, threshold: float = 0.5
    ) -> torch.Tensor:
        """Run inference on a pre-tokenized tensor of IDs."""
        device = next(self.parameters()).device
        # Ensure ids are 2D [1, seq_len] for the model
        ids_2d = input_ids.unsqueeze(0).to(device)

        with torch.no_grad():
            output = self(input_ids=ids_2d, threshold=threshold)

        return output["predictions"][0]

    def decode_tokens(self, token_ids: List[int]) -> str:
        """Decode a list of token IDs back to text, skipping special tokens."""
        return self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()


class ModelLoader:
    def __init__(
        self,
        checkpoint_path: str,
        device: Optional[str] = None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self.model = self._load_model(checkpoint_path)

    def _load_model(self, checkpoint_path: str) -> ChunkingModel:
        if not os.path.exists(checkpoint_path):
            logger.info(
                "Path %s not found locally. Attempting to download from HF Hub...",
                checkpoint_path,
            )
            try:
                actual_path = hf_hub_download(
                    repo_id=checkpoint_path, filename="final_model.pt"
                )
            except Exception:
                actual_path = hf_hub_download(
                    repo_id=checkpoint_path, filename="pytorch_model.bin"
                )
            logger.info("Downloaded model to: %s", actual_path)
        else:
            actual_path = checkpoint_path

        logger.info("Loading model on device: %s", self.device)
        logger.debug("Loading model from %s on device %s", actual_path, self.device)

        tokenizer_source = (
            checkpoint_path
            if not os.path.exists(checkpoint_path)
            else os.path.dirname(checkpoint_path)
        )

        if not tokenizer_source or tokenizer_source == ".":
            tokenizer_source = DEFAULT_MODEL

        model = ChunkingModel(model_name=tokenizer_source, use_flash_attention=False)
        model.to(self.device)

        state_dict = torch.load(actual_path, map_location=self.device)
        model.load_state_dict(state_dict, strict=False)
        model.eval()

        return model
