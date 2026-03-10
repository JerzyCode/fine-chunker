from typing import List, Optional

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from modbert_chunker.log import get_logger

logger = get_logger("model")

_TOKENIZER_NAME = "answerdotai/ModernBERT-base"


class ChunkingModel(nn.Module):
    """
    Token-level classification model for semantic chunking.

    ``forward`` returns raw logits of shape ``[batch, seq_len, 2]``.
    Label 1 on a token means it is the start of a new chunk;
    label 0 means the token continues the current chunk.
    """

    def __init__(
        self,
        model_name: str = _TOKENIZER_NAME,
        dtype: torch.dtype = torch.float16,
        dropout: float = 0.1,
        use_flash_attention: bool = False,
        max_length: int = 8192,
    ):
        super().__init__()

        self.model_name = model_name
        self.num_labels = 2
        self.dtype = dtype
        self.max_length = 8192

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        attn_implementation = "flash_attention_2" if use_flash_attention else "eager"
        self.config = AutoConfig.from_pretrained(model_name)

        try:
            self.transformer = AutoModel.from_pretrained(
                model_name,
                attn_implementation=attn_implementation,
                dtype=torch.bfloat16 if use_flash_attention else dtype,
            )
        except Exception:
            self.transformer = AutoModel.from_pretrained(model_name)

        hidden_size = self.config.hidden_size

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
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

        logger.info("Tokenized input length: %d tokens", inputs["input_ids"].shape[1])

        with torch.no_grad():
            output = self(input_ids=inputs["input_ids"], threshold=threshold)

        return {
            "input_ids": inputs["input_ids"][0],
            "predictions": output["predictions"][0],
        }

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
        # NPU models must be loaded on CPU first; the NPU lib compiles from there.
        load_device = "cpu" if self.device == "npu" else self.device
        logger.info("Loading model from %s on device %s", checkpoint_path, load_device)

        model = ChunkingModel(use_flash_attention=False)
        model.to(load_device)

        state_dict = torch.load(checkpoint_path, map_location=load_device)
        model.load_state_dict(state_dict, strict=False)
        model.eval()

        if self.device == "npu":
            logger.info("Compiling model for Intel NPU acceleration...")
            try:
                import intel_npu_acceleration_library
                from intel_npu_acceleration_library.compiler import CompilerConfig

            except ImportError:
                logger.error("intel-npu-acceleration-library not found!")
                raise ImportError(
                    "intel-npu-acceleration-library is required for NPU inference. "
                    "Install it with: uv add intel-npu-acceleration-library"
                )
            model = intel_npu_acceleration_library.compile(
                model, CompilerConfig(dtype=torch.float16, training=False)
            )
            logger.info("Model successfully compiled for NPU")

        return model
