from pathlib import Path
from typing import Iterable, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _extract_tensor(output: Union[torch.Tensor, object]) -> torch.Tensor:
    """Handle both raw tensor outputs and BaseModelOutputWithPooling across transformers versions."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state[:, 0]
    raise TypeError(f"Unsupported feature output type: {type(output)}")


class SiglipEncoder:
    """Multilingual (RU + EN) SigLIP 2 encoder producing L2-normalized embeddings."""

    def __init__(
        self,
        model_id: str = "google/siglip2-base-patch16-224",
        device: str = "cpu",
        max_text_length: int = 64,
        default_logit_scale: float = 112.669,
        default_logit_bias: float = -16.772,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.max_text_length = max_text_length
        self.logit_scale = default_logit_scale
        self.logit_bias = default_logit_bias
        self._model = None
        self._processor = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModel, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModel.from_pretrained(self.model_id).to(self.device).eval()
        if hasattr(self._model, "logit_scale"):
            self.logit_scale = float(self._model.logit_scale.exp().item())
        if hasattr(self._model, "logit_bias"):
            self.logit_bias = float(self._model.logit_bias.item())

    def compute_visual_probs(self, cosine_sims: np.ndarray) -> np.ndarray:
        """Convert raw SigLIP 2 cosine similarities into calibrated sigmoid probabilities."""
        logits = np.asarray(cosine_sims, dtype=np.float32) * self.logit_scale + self.logit_bias
        logits = np.clip(logits, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-logits))

    @property
    def embedding_dim(self) -> int:
        self._load()
        cfg = self._model.config
        if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
            return int(cfg.text_config.hidden_size)
        return 768

    @torch.inference_mode()
    def encode_images(
        self,
        images: Iterable[Union[Path, str, Image.Image]],
        batch_size: int = 16,
    ) -> np.ndarray:
        """Encode a sequence of images into L2-normalized float32 embeddings."""
        self._load()
        pil_images: list[Image.Image] = []
        for item in images:
            if isinstance(item, (str, Path)):
                with Image.open(item) as img:
                    pil_images.append(img.convert("RGB"))
            else:
                pil_images.append(item.convert("RGB"))

        if not pil_images:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        all_vecs: list[np.ndarray] = []
        for start in range(0, len(pil_images), batch_size):
            batch = pil_images[start : start + batch_size]
            inputs = self._processor(images=batch, return_tensors="pt").to(self.device)
            feats = _extract_tensor(self._model.get_image_features(**inputs))
            feats = F.normalize(feats.float(), p=2, dim=-1)
            all_vecs.append(feats.cpu().numpy().astype(np.float32))

        return np.vstack(all_vecs)

    @torch.inference_mode()
    def encode_texts(
        self,
        texts: Iterable[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Encode texts (RU/EN) into L2-normalized float32 embeddings."""
        self._load()
        text_list = [t.strip().lower() for t in texts]
        if not text_list:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        dim = self.embedding_dim
        out = np.zeros((len(text_list), dim), dtype=np.float32)

        non_empty_indices = [i for i, t in enumerate(text_list) if t]
        if not non_empty_indices:
            return out

        non_empty_texts = [text_list[i] for i in non_empty_indices]
        encoded_parts: list[np.ndarray] = []

        for start in range(0, len(non_empty_texts), batch_size):
            batch = non_empty_texts[start : start + batch_size]
            inputs = self._processor(
                text=batch,
                padding="max_length",
                max_length=self.max_text_length,
                truncation=True,
                return_tensors="pt",
            ).to(self.device)
            feats = _extract_tensor(self._model.get_text_features(**inputs))
            feats = F.normalize(feats.float(), p=2, dim=-1)
            encoded_parts.append(feats.cpu().numpy().astype(np.float32))

        encoded = np.vstack(encoded_parts)
        for idx, vec in zip(non_empty_indices, encoded):
            out[idx] = vec
        return out

    def encode_single_image(self, image: Union[Path, str, Image.Image]) -> np.ndarray:
        return self.encode_images([image], batch_size=1)[0]

    def encode_single_text(self, text: str) -> np.ndarray:
        return self.encode_texts([text], batch_size=1)[0]


class TextEmbedder:
    """Dedicated multilingual (RU + EN) text embedder for OCR semantic search."""

    def __init__(
        self,
        model_id: str = "intfloat/multilingual-e5-small",
        device: str = "cpu",
    ) -> None:
        self.model_id = model_id
        self.device = device
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.model_id, device=self.device)

    @property
    def embedding_dim(self) -> int:
        if self._model is not None:
            if hasattr(self._model, "get_embedding_dimension"):
                return int(self._model.get_embedding_dimension())
            return int(self._model.get_sentence_embedding_dimension())
        return 384

    def _format(self, texts: list[str], is_query: bool) -> list[str]:
        if "e5" in self.model_id.lower():
            prefix = "query: " if is_query else "passage: "
            return [prefix + t.strip().lower() for t in texts]
        return [t.strip().lower() for t in texts]

    def encode_passages(self, texts: Iterable[str], batch_size: int = 32) -> np.ndarray:
        """Encode OCR captions into L2-normalized vectors; empty texts become zero vectors."""
        self._load()
        text_list = [t.strip() for t in texts]
        dim = self.embedding_dim
        if not text_list:
            return np.empty((0, dim), dtype=np.float32)

        out = np.zeros((len(text_list), dim), dtype=np.float32)
        non_empty_indices = [i for i, t in enumerate(text_list) if t]
        if not non_empty_indices:
            return out

        formatted = self._format([text_list[i] for i in non_empty_indices], is_query=False)
        vecs = self._model.encode(
            formatted,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        for idx, vec in zip(non_empty_indices, vecs):
            out[idx] = np.asarray(vec, dtype=np.float32)
        return out

    def encode_query(self, query: str) -> np.ndarray:
        self._load()
        formatted = self._format([query], is_query=True)
        vec = self._model.encode(
            formatted,
            batch_size=1,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return np.asarray(vec, dtype=np.float32)
