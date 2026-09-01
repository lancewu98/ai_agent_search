import asyncio
import json
from pathlib import Path

from ai_agent_search.config import settings
from ai_agent_search.embeddings.embedding_service import encode_documents
from ai_agent_search.retrieval.es_client import close_es_client, get_es_client


async def index_sample_data(data_path: str | None = None) -> None:
    if data_path is None:
        data_path = str(Path(__file__).parent.parent.parent.parent / "data" / "sample_data.json")

    with open(data_path, encoding="utf-8") as f:
        documents = json.load(f)

    texts = [
        f"{doc['name']} {doc['description']} {doc.get('enterprise', '')} {doc.get('material', '')}"
        for doc in documents
    ]
    embeddings = encode_documents(texts)

    client = await get_es_client()
    index_name = f"{settings.elasticsearch.index_prefix}_all"

    await client.indices.create(
        index=index_name,
        ignore=400,
        mappings={
            "properties": {
                "doc_id": {"type": "keyword"},
                "name": {"type": "text", "analyzer": "ik_max_word"},
                "encoding": {"type": "keyword"},
                "description": {"type": "text", "analyzer": "ik_max_word"},
                "object_type": {"type": "keyword"},
                "enterprise": {"type": "keyword"},
                "material": {"type": "keyword"},
                "embedding": {
                    "type": "dense_vector",
                    "dims": len(embeddings[0]),
                    "index": True,
                    "similarity": "cosine",
                },
            }
        },
    )

    for doc, embedding in zip(documents, embeddings):
        body = {
            **doc,
            "embedding": embedding.tolist(),
        }
        await client.index(
            index=index_name,
            id=doc["doc_id"],
            document=body,
        )

    await client.indices.refresh(index=index_name)
    print(f"Indexed {len(documents)} documents to {index_name}")

    await close_es_client()


if __name__ == "__main__":
    asyncio.run(index_sample_data())
