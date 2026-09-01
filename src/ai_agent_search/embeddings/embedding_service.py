import numpy as np
from sentence_transformers import SentenceTransformer

from ai_agent_search.config import settings

_model: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(
            settings.embedding.model_name,
            device=settings.embedding.device,
        )
    return _model


def encode_query(query: str) -> np.ndarray:
    model = get_embedding_model()
    embedding = model.encode(
        query,
        normalize_embeddings=settings.embedding.normalize_embeddings,
    )
    return embedding.astype(np.float32)


def encode_documents(texts: list[str]) -> np.ndarray:
    model = get_embedding_model()
    embeddings = model.encode(
        texts,
        normalize_embeddings=settings.embedding.normalize_embeddings,
        show_progress_bar=False,
    )
    return embeddings.astype(np.float32)
