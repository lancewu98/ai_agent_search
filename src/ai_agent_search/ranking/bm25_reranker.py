import jieba
from rank_bm25 import BM25Okapi


class BM25Reranker:
    """
    本地 BM25 重排器：对粗排候选文档做二次精排。
    ES 的 BM25 基于索引级全局 IDF，而此处在候选小集合上用 jieba 搜索引擎分词
    重新计算 BM25，可以更贴近查询的真实语义。
    """

    def __init__(self, documents: list[dict[str, str]]):  # noqa: UP006
        """初始化时对候选文档分词并构建 BM25 索引。"""
        self._raw_documents = documents
        corpus = [self._tokenize(doc.get("text", "")) for doc in documents]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """使用 jieba 搜索引擎模式分词（粒度更细，适合搜索场景）。"""
        return list(jieba.cut_for_search(text))

    def rerank(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """对 query 分词后计算 BM25 分数，返回 (原始索引, 分数) 的 top_k 列表。"""
        if not self._bm25:
            return []
        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)
        indexed_scores = [(i, float(s)) for i, s in enumerate(scores)]
        indexed_scores.sort(key=lambda x: x[1], reverse=True)
        return indexed_scores[:top_k]
