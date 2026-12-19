"""Runtime configuration, sourced from environment variables."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


def _env_int(name: str, default: int | None) -> int | None:
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


@dataclass
class Config:
    source: str = "simulated"
    host: str = "0.0.0.0"
    port: int = 12000
    data_dir: Path = field(default_factory=lambda: Path("runtime"))
    tick: float = 1.5
    seed: int | None = None
    cluster_name: str = "orbit-a100"
    retention_hours: float = 24.0

    @property
    def db_path(self) -> Path:
        return self.data_dir / "hpcmon.db"

    @property
    def log_dir(self) -> Path:
        return self.data_dir / "logs"

    @classmethod
    def from_env(cls) -> "Config":
        data_dir = Path(os.environ.get("HPC_MONITOR_DATA", "runtime"))
        return cls(
            source=os.environ.get("HPC_MONITOR_SOURCE", "simulated").lower(),
            host=os.environ.get("HPC_MONITOR_HOST", "0.0.0.0"),
            port=_env_int("HPC_MONITOR_PORT", 12000) or 12000,
            data_dir=data_dir,
            tick=max(0.25, _env_float("HPC_MONITOR_TICK", 1.5)),
            seed=_env_int("HPC_MONITOR_SEED", None),
            cluster_name=os.environ.get("HPC_MONITOR_CLUSTER", "orbit-a100"),
            retention_hours=_env_float("HPC_MONITOR_RETENTION_HOURS", 24.0),
        )
