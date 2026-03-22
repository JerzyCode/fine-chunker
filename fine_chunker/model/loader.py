import logging
import os
from typing import Optional

from huggingface_hub import hf_hub_download

from fine_chunker.model.base import BaseChunkingModel

logger = logging.getLogger("fine_chunker.loader")
DEFAULT_MODEL = "jboksa/modbert-chunker-base"


class ModelLoader:
    def __init__(
        self,
        checkpoint_path: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        use_onnx: bool = False,
        dtype: str = "float32",
    ):
        self.checkpoint_path = checkpoint_path
        self.use_onnx = use_onnx or checkpoint_path.endswith(".onnx")
        self.dtype = dtype

        if device is None:
            if self.use_onnx:
                self.device = "cpu"
            else:
                import torch

                self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = self._load()

    def _load(self) -> BaseChunkingModel:
        if self.use_onnx:
            return self._load_onnx()
        return self._load_torch()

    def _load_torch(self) -> BaseChunkingModel:
        logger.info(
            f"Loading PyTorch model from '{self.checkpoint_path}' on device '{self.device}'"
        )
        import torch
        from safetensors.torch import load_file

        from fine_chunker.model.torch_model import TorchChunkingModel

        dtype = self._parse_dtype(self.dtype)

        actual_path = self._ensure_local_file(
            self.checkpoint_path,
            filenames=["model.safetensors", "final_model.pt", "pytorch_model.bin"],
        )

        tokenizer_source = self._get_tokenizer_source()
        model = TorchChunkingModel(model_name=tokenizer_source, dtype=dtype)

        if actual_path.endswith(".safetensors"):
            logger.debug(f"Loading model from '{actual_path}' using safetensors...")
            state_dict = load_file(actual_path, device=str(self.device))
        else:
            logger.debug(f"Loading model from '{actual_path}' using torch.load...")
            state_dict = torch.load(actual_path, map_location=self.device)
            if isinstance(state_dict, dict) and "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]

        new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        model.load_state_dict(new_state_dict, strict=True)

        model.to(self.device)
        model.eval()
        return model

    def _parse_dtype(self, dtype_str: str):
        import torch

        if dtype_str == "float32":
            return torch.float32
        elif dtype_str == "float16":
            return torch.float16
        elif dtype_str == "bfloat16":
            return torch.bfloat16
        else:
            raise ValueError(
                f"Unsupported dtype '{dtype_str}'. Use 'float32' or 'float16'."
            )

    def _load_onnx(self) -> BaseChunkingModel:
        from fine_chunker.model.onnx_model import ONNXChunkingModel

        onnx_filename = "onnx/model.onnx"
        tokenizer_filename = "onnx/tokenizer.json"

        model_path = self._ensure_local_file(
            self.checkpoint_path, filenames=[onnx_filename, "model.onnx"]
        )

        tokenizer_path = self._ensure_local_file(
            self.checkpoint_path, filenames=[tokenizer_filename, "tokenizer.json"]
        )

        return ONNXChunkingModel(
            model_path=model_path, tokenizer_path=tokenizer_path, device=self.device
        )

    def _ensure_local_file(self, path: str, filenames: list) -> str:
        if os.path.exists(path) and os.path.isfile(path):
            return path

        if os.path.isdir(path):
            for f in filenames:
                full_path = os.path.join(path, f)
                if os.path.exists(full_path):
                    return full_path
        else:
            logger.info(
                f"Path '{path}' not found locally. Fetching from Hugging Face Hub..."
            )

        for fname in filenames:
            try:
                return hf_hub_download(repo_id=path, filename=fname)
            except Exception:
                continue

        raise FileNotFoundError(
            f"Could not find or download any of {filenames} from {path}"
        )

    def _get_tokenizer_source(self) -> str:
        if not os.path.exists(self.checkpoint_path):
            return self.checkpoint_path

        if os.path.isfile(self.checkpoint_path):
            return os.path.dirname(self.checkpoint_path) or DEFAULT_MODEL

        return self.checkpoint_path
