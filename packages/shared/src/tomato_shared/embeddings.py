import asyncio
import logging
import math
import threading
from functools import lru_cache

from tomato_shared.config import get_settings

logger = logging.getLogger("tomato.embeddings")

_model_lock = threading.Lock()
_embedding_model = None


def _get_model():
    """Lazily initialize the local ONNX FastEmbed model (384-dim bge-small-en-v1.5)."""
    global _embedding_model
    if _embedding_model is None:
        with _model_lock:
            if _embedding_model is None:
                from fastembed import TextEmbedding

                model_name = get_settings().embedding_model_name
                logger.info("Loading local ONNX embedding model: %s", model_name)
                _embedding_model = TextEmbedding(model_name=model_name)
    return _embedding_model


@lru_cache(maxsize=2048)
def _embed_sync_cached(normalized_text: str) -> tuple[float, ...]:
    model = _get_model()
    vec = next(model.embed([normalized_text]))
    return tuple(float(x) for x in vec.tolist())


def embed_text_sync(text: str) -> list[float]:
    normalized = " ".join((text or "").strip().split())
    if not normalized:
        return [0.0] * 384
    return list(_embed_sync_cached(normalized))


async def embed_text(text: str) -> list[float]:
    """Compute a 384-dim unit-normalized embedding without blocking the event loop."""
    return await asyncio.to_thread(embed_text_sync, text)


def warm_embedding_model() -> None:
    """Pre-warm ONNX embedding model at service startup so first hot-path call is fast."""
    _ = embed_text_sync("warmup")


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(dot / (norm_a * norm_b))
