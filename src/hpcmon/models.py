"""Domain models shared by collectors, API and UI."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time


class JobState(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMEOUT = "TIMEOUT"

    @property
    def active(self) -> bool:
        return self in (JobState.PENDING, JobState.RUNNING)


@dataclass
class Allocation:
    node: str
    cpus: int
    gpus: int
    mem_mb: int


@dataclass
class Job:
    job_id: str
    name: str
    user: str
    partition: str
    state: JobState = JobState.PENDING
    submit_time: float = field(default_factory=time.time)
    start_time: float | None = None
    end_time: float | None = None
    nodes_requested: int = 1
    cpus_per_node: int = 1
    gpus_per_node: int = 0
    mem_per_node_mb: int = 1024
    time_limit_s: int = 3600
    allocations: list[Allocation] = field(default_factory=list)
    cpu_pct: float = 0.0
    mem_used_mb: float = 0.0
    gpu_util: float = 0.0
    gpu_mem_mb: float = 0.0
    power_w: float = 0.0
    progress: float = 0.0
    step: int = 0
    total_steps: int = 0
    exit_code: int | None = None
    reason: str = ""
    log_path: str | None = None
    log_format: str = "unknown"
    history: list[float] = field(default_factory=list)

    # -- derived values -------------------------------------------------
    @property
    def cpus(self) -> int:
        return self.nodes_requested * self.cpus_per_node

    @property
    def gpus(self) -> int:
        return self.nodes_requested * self.gpus_per_node

    @property
    def mem_req_mb(self) -> int:
        return self.nodes_requested * self.mem_per_node_mb

    @property
    def node_names(self) -> list[str]:
        return [a.node for a in self.allocations]

    def elapsed(self, now: float | None = None) -> float:
        if self.start_time is None:
            return 0.0
        end = self.end_time if self.end_time is not None else (now or time.time())
        return max(0.0, end - self.start_time)

    def wait_time(self) -> float:
        if self.start_time is None:
            return 0.0
        return max(0.0, self.start_time - self.submit_time)

    def to_dict(self, now: float | None = None) -> dict:
        return {
            "job_id": self.job_id,
            "name": self.name,
            "user": self.user,
            "partition": self.partition,
            "state": self.state.value,
            "submit_time": round(self.submit_time, 3),
            "start_time": round(self.start_time, 3) if self.start_time else None,
            "end_time": round(self.end_time, 3) if self.end_time else None,
            "nodes_requested": self.nodes_requested,
            "cpus": self.cpus,
            "gpus": self.gpus,
            "mem_req_mb": self.mem_req_mb,
            "mem_used_mb": round(self.mem_used_mb),
            "time_limit_s": self.time_limit_s,
            "elapsed_s": round(self.elapsed(now), 1),
            "wait_s": round(
                self.start_time - self.submit_time
                if self.start_time is not None
                else max(0.0, (now or time.time()) - self.submit_time),
                1,
            ),
            "cpu_pct": round(self.cpu_pct, 1),
            "gpu_util": round(self.gpu_util, 1),
            "gpu_mem_mb": round(self.gpu_mem_mb),
            "power_w": round(self.power_w),
            "progress": round(self.progress, 4),
            "step": self.step,
            "total_steps": self.total_steps,
            "exit_code": self.exit_code,
            "reason": self.reason,
            "log_format": self.log_format,
            "nodes": self.node_names,
            "history": [round(v, 1) for v in self.history[-40:]],
        }


@dataclass
class Node:
    name: str
    partition: str
    cpus: int
    mem_mb: int
    gpus: int
    gpu_type: str = ""
    state: str = "idle"
    cpu_used: int = 0
    mem_used_mb: float = 0.0
    mem_alloc_mb: int = 0
    gpu_used: int = 0
    gpu_util: list[float] = field(default_factory=list)
    gpu_mem_mb: list[float] = field(default_factory=list)
    temp_c: float = 31.0
    jobs: list[str] = field(default_factory=list)

    @property
    def free_cpus(self) -> int:
        return max(0, self.cpus - self.cpu_used)

    @property
    def free_mem_mb(self) -> int:
        return max(0, int(self.mem_mb - self.mem_alloc_mb))

    @property
    def free_gpus(self) -> int:
        return max(0, self.gpus - self.gpu_used)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "partition": self.partition,
            "state": self.state,
            "cpus": self.cpus,
            "cpu_used": self.cpu_used,
            "cpu_pct": round(100 * self.cpu_used / self.cpus, 1) if self.cpus else 0.0,
            "mem_mb": self.mem_mb,
            "mem_used_mb": round(self.mem_used_mb),
            "mem_alloc_mb": round(self.mem_alloc_mb),
            "mem_pct": round(100 * self.mem_used_mb / self.mem_mb, 1) if self.mem_mb else 0.0,
            "gpus": self.gpus,
            "gpu_type": self.gpu_type,
            "gpu_used": self.gpu_used,
            "gpu_util": [round(v, 1) for v in self.gpu_util],
            "gpu_mem_mb": [round(v) for v in self.gpu_mem_mb],
            "temp_c": round(self.temp_c, 1),
            "jobs": list(self.jobs),
        }
