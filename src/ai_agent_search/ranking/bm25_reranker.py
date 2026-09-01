import jieba
from rank_bm25 import BM25Okapi


class BM25Reranker:
    def __init__(self, documents: list[dict[str, str]]):  # noqa: UP006
        self._raw_documents = documents
        corpus = [self._tokenize(doc.get("text", "")) for doc in documents]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return list(jieba.cut_for_search(text))

    def rerank(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        if not self._bm25:
            return []
        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)
        indexed_scores = [(i, float(s)) for i, s in enumerate(scores)]
        indexed_scores.sort(key=lambda x: x[1], reverse=True)
        return indexed_scores[:top_k]
