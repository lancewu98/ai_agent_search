import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


@dataclass
class ElasticsearchConfig:
    """Elasticsearch 连接与索引配置。"""
    hosts: list[str] = field(default_factory=lambda: ["http://localhost:9200"])
    username: str = field(default_factory=lambda: os.getenv("ES_USERNAME", "elastic"))
    password: str = field(default_factory=lambda: os.getenv("ES_PASSWORD", "changeme"))
    index_prefix: str = "ai_agent_search"


@dataclass
class EmbeddingConfig:
    """向量嵌入模型配置（sentence-transformers）。"""
    model_name: str = "shibing624/text2vec-base-chinese"
    device: str = "cpu"
    normalize_embeddings: bool = True


@dataclass
class LLMConfig:
    """大语言模型接入配置（OpenAI 兼容接口）。"""
    model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "qwen-max"))
    api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", ""))
    temperature: float = 0.1
    max_tokens: int = 2048


@dataclass
class SearchConfig:
    """搜索策略参数：粗排召回数、精排数量和是否并行召回。"""
    top_k_recall: int = 30
    top_k_rerank: int = 8
    enable_parallel_recall: bool = True


@dataclass
class AgentConfig:
    """Agent 循环、上下文长度和工具调用预算。"""
    max_iterations: int = 4
    max_history_messages: int = 20


@dataclass
class ExportConfig:
    """只读项目中的导出文件配置；导出目录之外不允许写入。"""
    root_dir: str = field(default_factory=lambda: os.getenv("EXPORT_ROOT", "exports"))
    max_rows: int = 100


@dataclass
class Settings:
    """全局配置聚合，各子配置独立 dataclass，便于扩展。"""
    elasticsearch: ElasticsearchConfig = field(default_factory=ElasticsearchConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    export: ExportConfig = field(default_factory=ExportConfig)


# 模块级单例，应用启动时加载一次即可
settings = Settings()
