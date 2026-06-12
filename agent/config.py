"""Loads and exposes settings from config.yaml.

This is the single place that reads configuration. Everything else in the
agent imports `get_config()` so the LLM base URL / model name only ever
needs to be set in one file (agent/config.yaml) or via environment vars.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Directory that contains this file (the `agent/` package).
AGENT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = AGENT_DIR / "config.yaml"


@dataclass
class LLMConfig:
    base_url: str
    model: str
    api_key: str
    temperature: float
    max_tokens: int
    max_retries: int
    timeout: float


@dataclass
class EmbeddingsConfig:
    model: str
    batch_size: int


@dataclass
class RetrievalConfig:
    top_k: int
    chunk_size: int
    chunk_overlap: int
    index_dir: str
    data_dir: str


@dataclass
class AgentConfig:
    max_iterations: int


@dataclass
class Config:
    llm: LLMConfig
    embeddings: EmbeddingsConfig
    retrieval: RetrievalConfig
    agent: AgentConfig
    # Absolute paths resolved relative to the project root.
    project_root: Path = field(default=AGENT_DIR.parent)

    @property
    def data_path(self) -> Path:
        return self.project_root / self.retrieval.data_dir

    @property
    def index_path(self) -> Path:
        return self.project_root / self.retrieval.index_dir


def load_config(path: Path = CONFIG_PATH) -> Config:
    """Read config.yaml and apply optional environment-variable overrides."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    llm = raw["llm"]
    # Environment variables win over the file (handy for secrets / deploy).
    base_url = os.getenv("LLM_BASE_URL", llm["base_url"])
    model = os.getenv("LLM_MODEL", llm["model"])
    api_key = os.getenv("OPENAI_API_KEY", llm.get("api_key", "not-needed"))

    return Config(
        llm=LLMConfig(
            base_url=base_url,
            model=model,
            api_key=api_key,
            temperature=float(llm.get("temperature", 0.2)),
            max_tokens=int(llm.get("max_tokens", 1024)),
            max_retries=int(os.getenv("LLM_MAX_RETRIES", llm.get("max_retries", 4))),
            timeout=float(os.getenv("LLM_TIMEOUT", llm.get("timeout", 60))),
        ),
        embeddings=EmbeddingsConfig(
            model=os.getenv("EMBEDDING_MODEL", raw["embeddings"]["model"]),
            batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", raw["embeddings"].get("batch_size", 64))),
        ),
        retrieval=RetrievalConfig(
            top_k=int(raw["retrieval"]["top_k"]),
            chunk_size=int(raw["retrieval"]["chunk_size"]),
            chunk_overlap=int(raw["retrieval"]["chunk_overlap"]),
            index_dir=raw["retrieval"]["index_dir"],
            data_dir=raw["retrieval"]["data_dir"],
        ),
        agent=AgentConfig(
            max_iterations=int(raw["agent"]["max_iterations"]),
        ),
    )


# A module-level singleton so we only read the file once.
_config: Config | None = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = load_config()
    return _config
