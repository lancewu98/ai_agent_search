import numpy as np
from sentence_transformers import SentenceTransformer

from ai_agent_search.config import settings

# 全局单例：模型只在首次调用时加载，后续复用
_model: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    """懒加载 SentenceTransformer 模型单例。"""
    global _model
    if _model is None:
        _model = SentenceTransformer(
            settings.embedding.model_name,
            device=settings.embedding.device,
        )
    return _model


def encode_query(query: str) -> np.ndarray:
    """将单条查询文本编码为归一化向量（用于 KNN 检索时 cosine = dot_product）。"""
    model = get_embedding_model()
    embedding = model.encode(
        query,
        normalize_embeddings=settings.embedding.normalize_embeddings,
    )
    return embedding.astype(np.float32)


def encode_documents(texts: list[str]) -> np.ndarray:
    """批量编码文档文本为向量矩阵，索引构建时调用。"""
    model = get_embedding_model()
    embeddings = model.encode(
        texts,
        normalize_embeddings=settings.embedding.normalize_embeddings,
        show_progress_bar=False,
    )
    return embeddings.astype(np.float32)
