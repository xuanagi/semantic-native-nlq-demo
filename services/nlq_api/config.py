from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Settings:
    cube_api_url: str = os.getenv("CUBE_API_URL", "http://127.0.0.1:4000/cubejs-api/v1/load")
    cube_api_token: str = os.getenv("CUBE_API_TOKEN", "")
    cube_docker_container: str = os.getenv("CUBE_DOCKER_CONTAINER", "cubedemo-cube")
    cube_prefer_docker_exec: bool = os.getenv("CUBE_PREFER_DOCKER_EXEC", "true").lower() == "true"
    postgres_host: str = os.getenv("POSTGRES_HOST", "127.0.0.1")
    postgres_port: int = int(os.getenv("POSTGRES_PORT", "15432"))
    postgres_db: str = os.getenv("POSTGRES_DB", "semantic_demo")
    postgres_user: str = os.getenv("POSTGRES_USER", "postgres")
    postgres_password: str = os.getenv("POSTGRES_PASSWORD", "postgres")
    default_limit: int = int(os.getenv("NLQ_DEFAULT_LIMIT", "10"))
    dataset_anchor_date: date = date.fromisoformat(os.getenv("DATASET_ANCHOR_DATE", "2023-09-09"))


settings = Settings()
