import asyncio
import logging
import math
import threading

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


_LRU_CACHE: dict[str, tuple[float, ...]] = {}
_LRU_MAX = 2048


def _embed_sync_cached(normalized_text: str) -> tuple[float, ...]:
    cached = _LRU_CACHE.get(normalized_text)
    if cached is not None:
        return cached
    model = _get_model()
    vec = next(model.embed([normalized_text]))
    tup = tuple(float(x) for x in vec.tolist())
    if len(_LRU_CACHE) >= _LRU_MAX:
        _LRU_CACHE.pop(next(iter(_LRU_CACHE)))
    _LRU_CACHE[normalized_text] = tup
    return tup


def embed_text_sync(text: str) -> list[float]:
    normalized = " ".join((text or "").strip().split())
    if not normalized:
        return [0.0] * 384
    return list(_embed_sync_cached(normalized))


async def embed_text(text: str) -> list[float]:
    """Compute a 384-dim unit-normalized embedding without blocking the event loop."""
    normalized = " ".join((text or "").strip().split())
    if not normalized:
        return [0.0] * 384
    cached = _LRU_CACHE.get(normalized)
    if cached is not None:
        return list(cached)
    return list(await asyncio.to_thread(_embed_sync_cached, normalized))


def warm_embedding_model() -> None:
    """Pre-warm ONNX embedding model at service startup so first hot-path call is fast."""
    _ = embed_text_sync("warmup")


def is_embedding_model_loaded() -> bool:
    """Return True once the local ONNX embedding model is initialized in memory."""
    return _embedding_model is not None


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(dot / (norm_a * norm_b))
