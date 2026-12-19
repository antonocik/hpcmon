"""Live Slurm collector built on ``squeue``/``sinfo``/``sacct``.

The adapter is read-only by default. ``scancel`` is only executed when
``HPC_MONITOR_ALLOW_CONTROL=1`` is set, and job submission is never performed
from the dashboard.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import os
from pathlib import Path
import re
import statistics
import subprocess
import time
from typing import TYPE_CHECKING

from .config import Config
from .collectors import JobRequest, LogTail
from .models import Allocation, Job, JobState, Node

if TYPE_CHECKING:  # pragma: no cover
    from .store import Store


STATE_MAP = {
    "PENDING": JobState.PENDING,
    "CONFIGURING": JobState.PENDING,
    "RUNNING": JobState.RUNNING,
    "COMPLETING": JobState.RUNNING,
    "COMPLETED": JobState.COMPLETED,
    "FAILED": JobState.FAILED,
    "CANCELLED": JobState.CANCELLED,
    "TIMEOUT": JobState.TIMEOUT,
    "OUT_OF_MEMORY": JobState.FAILED,
    "NODE_FAIL": JobState.FAILED,
    "PREEMPTED": JobState.CANCELLED,
}

SQUEUE_FORMAT = "%i|%j|%u|%P|%T|%M|%l|%D|%C|%m|%b|%R|%V|%Z"
SINFO_FORMAT = "%N|%P|%t|%c|%m|%G|%e"


def _run(command: list[str], timeout: float = 6.0) -> str:
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return result.stdout if result.returncode == 0 else ""


def parse_duration(value: str) -> int:
    """Parse Slurm durations: ``MM:SS``, ``HH:MM:SS``, ``D-HH:MM:SS``."""
    value = value.strip()
    if not value or value in ("UNLIMITED", "INVALID", "N/A"):
        return 0
    days = 0
    if "-" in value:
        day_part, value = value.split("-", 1)
        days = int(day_part)
    parts = [int(p) for p in value.split(":")] if value else [0]
    seconds = 0
    for part in parts:
        seconds = seconds * 60 + part
    return days * 86400 + seconds


def parse_memory_mb(value: str) -> int:
    value = value.strip().upper()
    if not value or value in ("0", "N/A"):
        return 0
    match = re.match(r"([\d.]+)([KMGTP]?)", value)
    if not match:
        return 0
    amount = float(match.group(1))
    unit = match.group(2)
    factor = {"": 1, "K": 1 / 1024, "M": 1, "G": 1024, "T": 1024**2, "P": 1024**3}[unit]
    return int(amount * factor)


def parse_gres(value: str) -> tuple[int, str]:
    """Return ``(gpu_count, gpu_type)`` from a Slurm gres string."""
    match = re.search(r"gpu(?::([\w-]+))?:(\d+)", value or "")
    if not match:
        return 0, ""
    return int(match.group(2)), match.group(1) or ""


def parse_squeue(text: str) -> list[dict]:
    jobs: list[dict] = []
    for line in text.splitlines():
        parts = line.strip().split("|")
        if len(parts) < 14:
            continue
        job_id, name, user, partition, state, elapsed, limit, nodes, cpus, mem, gres, reason, submit, workdir = parts[:14]
        gpus, gpu_type = parse_gres(gres)
        jobs.append(
            {
                "job_id": job_id.split("_")[0],
                "name": name,
                "user": user,
                "partition": partition.rstrip("*"),
                "state": STATE_MAP.get(state.split()[0], JobState.PENDING),
                "elapsed": parse_duration(elapsed),
                "time_limit": parse_duration(limit),
                "nodes": max(1, int(nodes or 1)),
                "cpus": max(1, int(cpus or 1)),
                "mem_mb": parse_memory_mb(mem),
                "gpus": gpus,
                "gpu_type": gpu_type,
                "reason": reason if state.startswith("PEND") else "",
                "submit_time": _parse_slurm_time(submit),
                "workdir": workdir,
            }
        )
    return jobs


def _parse_slurm_time(value: str) -> float:
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return time.mktime(time.strptime(value.strip(), fmt))
        except ValueError:
            continue
    return time.time()


def parse_sinfo(text: str) -> list[dict]:
    nodes: list[dict] = []
    for line in text.splitlines():
        parts = line.strip().split("|")
        if len(parts) < 7:
            continue
        name, partition, state, cpus, mem, gres, free_mem = parts[:7]
        gpus, gpu_type = parse_gres(gres)
        nodes.append(
            {
                "name": name,
                "partition": partition.rstrip("*"),
                "state": state.split()[0].lower(),
                "cpus": max(1, int(cpus or 1)),
                "mem_mb": parse_memory_mb(mem),
                "gpus": gpus,
                "gpu_type": gpu_type,
                "free_mem_mb": parse_memory_mb(free_mem),
            }
        )
    return nodes


def parse_sacct(text: str, since: float) -> list[dict]:
    jobs: list[dict] = []
    for line in text.splitlines():
        parts = line.strip().split("|")
        if len(parts) < 12:
            continue
        job_id, name, user, partition, state, elapsed, limit, nodes, cpus, exit_code, start, end = parts[:12]
        if "." in job_id or job_id == "JobID":
            continue
        state_name = state.split()[0]
        end_time = _parse_slurm_time(end)
        if end_time < since:
            continue
        jobs.append(
            {
                "job_id": job_id,
                "name": name,
                "user": user,
                "partition": partition,
                "state": STATE_MAP.get(state_name, JobState.COMPLETED),
                "elapsed": parse_duration(elapsed),
                "time_limit": parse_duration(limit),
                "nodes": max(1, int(nodes or 1)),
                "cpus": max(1, int(cpus or 1)),
                "exit_code": int(exit_code.split(":")[0]) if exit_code.split(":")[0].isdigit() else None,
                "start_time": _parse_slurm_time(start),
                "end_time": end_time,
            }
        )
    return jobs


@dataclass
class _TailEntry:
    tail: LogTail
    size: int = 0


class SlurmCollector:
    source = "slurm"

    def __init__(self, config: Config, store: "Store"):
        self.config = config
        self.store = store
        self.started_at = time.time()
        self.nodes: dict[str, Node] = {}
        self.jobs: dict[str, Job] = {}
        self._series: deque[dict] = deque(maxlen=900)
        self._tails: dict[str, _TailEntry] = {}
        self._kpis: dict = {}
        self._last_tick = time.time()
        self._tick_count = 0
        self._completions: deque[float] = deque(maxlen=200)
        self._started_waits: deque[float] = deque(maxlen=60)
        self.allow_control = os.environ.get("HPC_MONITOR_ALLOW_CONTROL") == "1"

    # -- public API -----------------------------------------------------
    def tick(self, now: float | None = None) -> None:
        now = now or time.time()
        self._refresh_jobs(now)
        self._refresh_nodes()
        self._poll_logs(now)
        self._sample(now)
        self._persist(now)
        self._last_tick = now

    def submit(self, request: JobRequest) -> Job:
        raise PermissionError(
            "job submission is disabled for the live Slurm collector"
        )

    def cancel(self, job_id: str) -> bool:
        if not self.allow_control:
            raise PermissionError(
                "control operations disabled; set HPC_MONITOR_ALLOW_CONTROL=1"
            )
        try:
            result = subprocess.run(
                ["scancel", job_id], capture_output=True, text=True, timeout=6
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return result.returncode == 0

    def log_delta(self, job_id: str, after_seq: int) -> list[dict]:
        entry = self._tails.get(job_id)
        if entry is None:
            return []
        return [line for line in entry.tail.lines if line["seq"] > after_seq]

    def log_lines(self, job_id: str, limit: int = 300) -> list[dict]:
        entry = self._tails.get(job_id)
        return list(entry.tail.lines)[-limit:] if entry else []

    def parsed(self, job_id: str) -> dict | None:
        entry = self._tails.get(job_id)
        if entry is None:
            return None
        tail = entry.tail
        return {
            "format": tail.fmt,
            "metrics": {k: round(v, 6) for k, v in tail.metrics.items()},
            "progress": tail.progress,
            "parsed_lines": tail.parsed_lines,
            "parse_ms": round(tail.last_ms, 3),
            "file_bytes": tail.offset,
        }

    def kpis(self) -> dict:
        return dict(self._kpis)

    @property
    def series(self) -> list[dict]:
        return list(self._series)

    def shutdown(self) -> None:
        return None

    # -- collection -----------------------------------------------------
    def _refresh_nodes(self) -> None:
        text = _run(["sinfo", "-N", "-h", "-o", SINFO_FORMAT])
        parsed = parse_sinfo(text)
        for item in parsed:
            node = self.nodes.get(item["name"])
            if node is None:
                node = Node(
                    name=item["name"],
                    partition=item["partition"],
                    cpus=item["cpus"],
                    mem_mb=item["mem_mb"],
                    gpus=item["gpus"],
                    gpu_type=item["gpu_type"],
                    gpu_util=[0.0] * item["gpus"],
                    gpu_mem_mb=[0.0] * item["gpus"],
                )
                self.nodes[node.name] = node
            node.state = (
                "down"
                if item["state"] in ("down", "drain", "drained", "fail", "maint")
                else "idle"
            )
            node.mem_used_mb = max(0, node.mem_mb - item["free_mem_mb"])
            node.mem_alloc_mb = int(node.mem_used_mb)
            node.cpu_used = 0
            node.gpu_used = 0
            node.jobs = []
            node.gpu_util = [0.0] * node.gpus
            node.gpu_mem_mb = [0.0] * node.gpus

        for job in self.jobs.values():
            if job.state is not JobState.RUNNING:
                continue
            for alloc in job.allocations:
                node = self.nodes.get(alloc.node)
                if node is None:
                    continue
                node.cpu_used += alloc.cpus
                node.gpu_used += alloc.gpus
                node.jobs.append(job.job_id)
                if node.state != "down":
                    node.state = "alloc" if node.cpu_used >= node.cpus else "mixed"

    def _refresh_jobs(self, now: float) -> None:
        text = _run(["squeue", "-h", "-o", SQUEUE_FORMAT])
        rows = parse_squeue(text)
        seen: set[str] = set()
        for row in rows:
            job_id = row["job_id"]
            seen.add(job_id)
            job = self.jobs.get(job_id)
            if job is None:
                job = Job(
                    job_id=job_id,
                    name=row["name"],
                    user=row["user"],
                    partition=row["partition"],
                    submit_time=row["submit_time"],
                    nodes_requested=row["nodes"],
                    cpus_per_node=max(1, row["cpus"] // row["nodes"]),
                    gpus_per_node=row["gpus"] // row["nodes"],
                    mem_per_node_mb=max(1, row["mem_mb"] // row["nodes"]),
                    time_limit_s=row["time_limit"] or 0,
                    log_format="unknown",
                )
                self.jobs[job_id] = job
            job.state = row["state"]
            job.cpus_per_node = max(1, row["cpus"] // row["nodes"])
            job.gpus_per_node = row["gpus"] // row["nodes"]
            job.mem_per_node_mb = max(1, row["mem_mb"] // row["nodes"])
            if job.start_time is None and row["elapsed"]:
                job.start_time = now - row["elapsed"]
            job.reason = row["reason"]
            job.time_limit_s = row["time_limit"] or job.time_limit_s
            job.log_path = str(Path(row["workdir"] or ".") / f"slurm-{job_id}.out")
            if job.state is JobState.RUNNING:
                node_names = _run(["squeue", "-h", "-j", job_id, "-o", "%N"]).strip()
                if node_names:
                    job.allocations = [
                        Allocation(name, job.cpus_per_node, job.gpus_per_node, job.mem_per_node_mb)
                        for name in node_names.split(",")
                    ]

        since = now - 7200
        sacct_text = _run(
            [
                "sacct",
                "-X",
                "-n",
                "-P",
                "-S",
                time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(since)),
                "--format=JobID,JobName,User,Partition,State,Elapsed,Timelimit,NNodes,NCPUS,ExitCode,Start,End",
            ]
        )
        for row in parse_sacct(sacct_text, since):
            job_id = row["job_id"]
            if job_id in seen or job_id in self.jobs or len(self.jobs) >= 400:
                continue
            self.jobs[job_id] = Job(
                job_id=job_id,
                name=row["name"],
                user=row["user"],
                partition=row["partition"],
                state=row["state"],
                submit_time=row["start_time"],
                start_time=row["start_time"],
                end_time=row["end_time"],
                nodes_requested=row["nodes"],
                cpus_per_node=max(1, row["cpus"] // row["nodes"]),
                time_limit_s=row["time_limit"],
                exit_code=row["exit_code"],
            )

        for job in self.jobs.values():
            if job.state is JobState.COMPLETED and job.end_time and job.end_time not in self._completions:
                self._completions.append(job.end_time)

    def _poll_logs(self, now: float) -> None:
        for job in self.jobs.values():
            if job.state is not JobState.RUNNING or not job.log_path:
                continue
            entry = self._tails.get(job.job_id)
            if entry is None:
                if not Path(job.log_path).exists():
                    continue
                entry = _TailEntry(
                    LogTail(
                        job.log_path,
                        "unknown",
                        0,
                        lambda severity, message, ts, job_id=job.job_id: self.store.add_event(
                            job_id, severity, message, "log", ts
                        ),
                    )
                )
                self._tails[job.job_id] = entry
            try:
                entry.tail.poll(now)
            except OSError:
                continue
            if entry.tail.fmt != "unknown":
                job.log_format = entry.tail.fmt
            if entry.tail.progress is not None:
                job.progress = entry.tail.progress

    def _sample(self, now: float) -> None:
        running = [job for job in self.jobs.values() if job.state is JobState.RUNNING]
        pending = [job for job in self.jobs.values() if job.state is JobState.PENDING]
        total_cpus = sum(node.cpus for node in self.nodes.values()) or 1
        used_cpus = sum(job.cpus for job in running)
        total_mem = sum(node.mem_mb for node in self.nodes.values()) or 1
        gpu_jobs = [job for job in running if job.gpus]
        gpu_pct = statistics.fmean(job.gpu_util for job in gpu_jobs) if gpu_jobs else 0.0
        sample = {
            "ts": now,
            "cpu": round(100 * used_cpus / total_cpus, 1),
            "mem": round(100 * sum(node.mem_used_mb for node in self.nodes.values()) / total_mem, 1),
            "gpu": round(gpu_pct, 1),
            "running": len(running),
            "pending": len(pending),
            "power_kw": 0.0,
        }
        self._series.append(sample)
        waits = list(self._started_waits) or [max(0.0, now - job.submit_time) for job in pending]
        self._kpis = {
            "running": len(running),
            "pending": len(pending),
            "jobs_total": len(self.jobs),
            "cpu_pct": sample["cpu"],
            "mem_pct": sample["mem"],
            "mem_used_gb": round(sum(node.mem_used_mb for node in self.nodes.values()) / 1024, 1),
            "mem_total_gb": round(total_mem / 1024),
            "gpu_pct": sample["gpu"],
            "gpu_mem_gb": round(sum(sum(node.gpu_mem_mb) for node in self.nodes.values()) / 1024, 1),
            "gpu_allocated": sum(job.gpus for job in running),
            "gpu_total": sum(node.gpus for node in self.nodes.values()),
            "power_kw": 0.0,
            "queue_wait_s": round(statistics.median(waits) if waits else 0.0, 1),
            "throughput_per_hour": round(len(self._completions) * 2, 1),
            "nodes_allocated": sum(1 for node in self.nodes.values() if node.state != "idle"),
            "nodes_total": len(self.nodes),
            "uptime_s": round(now - self.started_at),
        }

    def _persist(self, now: float) -> None:
        self._tick_count += 1
        self.store.upsert_jobs(self.jobs.values(), now)
        if self._series:
            sample = self._series[-1]
            self.store.insert_cluster_sample(
                now,
                sample["running"],
                sample["pending"],
                sample["cpu"],
                sample["mem"],
                sample["gpu"],
                sample["power_kw"],
            )
        if self._tick_count % 120 == 0:
            self.store.prune(self.config.retention_hours)
