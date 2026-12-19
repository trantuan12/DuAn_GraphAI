"""
GraphAI - Tầng 2: Cấu hình kết nối Neo4j
Tác giả: Trần Anh Tuấn (MSSV: 24022484)
"""

import os
from dataclasses import dataclass


@dataclass
class Neo4jConfig:
    """Cấu hình kết nối cơ sở dữ liệu đồ thị Neo4j."""

    uri: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    username: str = os.getenv("NEO4J_USERNAME", "neo4j")
    password: str = os.getenv("NEO4J_PASSWORD", "")
    database: str = os.getenv("NEO4J_DATABASE", "neo4j")

    # Cấu hình batch processing
    batch_size: int = 500  # Số bản ghi mỗi lần UNWIND ... MERGE
    max_retry: int = 3

    def __repr__(self) -> str:
        return f"Neo4jConfig(uri='{self.uri}', user='{self.username}', db='{self.database}')"
