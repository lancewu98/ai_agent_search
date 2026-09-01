import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


@dataclass
class ElasticsearchConfig:
    hosts: list[str] = field(default_factory=lambda: ["http://localhost:9200"])
    username: str = field(default_factory=lambda: os.getenv("ES_USERNAME", "elastic"))
    password: str = field(default_factory=lambda: os.getenv("ES_PASSWORD", "changeme"))
    index_prefix: str = "ai_agent_search"


@dataclass
class EmbeddingConfig:
    model_name: str = "shibing624/text2vec-base-chinese"
    device: str = "cpu"
    normalize_embeddings: bool = True


@dataclass
class LLMConfig:
    model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "qwen-max"))
    api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", ""))
    temperature: float = 0.1
    max_tokens: int = 2048


@dataclass
class CacheConfig:
    backend: str = "memory"
    redis_host: str = "localhost"
    redis_port: int = 6379
    ttl_seconds: int = 300


@dataclass
class SearchConfig:
    top_k_recall: int = 50
    top_k_rerank: int = 10
    vector_similarity_threshold: float = 0.5
    enable_parallel_recall: bool = True


@dataclass
class Settings:
    elasticsearch: ElasticsearchConfig = field(default_factory=ElasticsearchConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    search: SearchConfig = field(default_factory=SearchConfig)


settings = Settings()
