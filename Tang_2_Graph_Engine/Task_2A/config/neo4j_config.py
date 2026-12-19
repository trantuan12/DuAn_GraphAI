"""Neo4j connection settings."""

import os
from dataclasses import dataclass, field


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass
class Neo4jConfig:
    """Cấu hình kết nối cơ sở dữ liệu đồ thị Neo4j."""

    uri: str = field(default_factory=lambda: os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    username: str = field(default_factory=lambda: os.getenv("NEO4J_USERNAME") or os.getenv("NEO4J_USER", "neo4j"))
    password: str = field(default_factory=lambda: os.getenv("NEO4J_PASSWORD", ""), repr=False)
    database: str = field(default_factory=lambda: os.getenv("NEO4J_DATABASE", "neo4j"))

    batch_size: int = field(default_factory=lambda: _env_int("GRAPHAI_LOADER_BATCH_SIZE", 500))
    max_retry: int = field(default_factory=lambda: max(1, _env_int("NEO4J_MAX_RETRY", 3)))

    def __post_init__(self) -> None:
        if not self.uri.strip() or not self.username.strip() or not self.database.strip():
            raise ValueError("NEO4J_URI, NEO4J_USERNAME và NEO4J_DATABASE không được rỗng")
        if self.batch_size <= 0:
            raise ValueError("batch_size phải lớn hơn 0")

    def __repr__(self) -> str:
        return f"Neo4jConfig(uri='{self.uri}', user='{self.username}', db='{self.database}')"
