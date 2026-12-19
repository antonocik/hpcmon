"""Cluster collectors.

``SimulatedCollector`` runs a self-contained, deterministic-enough cluster
simulation (jobs, scheduler, GPU fleet and real log files on disk) so the
dashboard is fully usable without a scheduler. ``SlurmCollector`` (see
``slurm.py``) reads a live Slurm cluster through ``squeue``/``sinfo``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random
import statistics
import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from .config import Config
from .models import Allocation, Job, JobState, Node
from .parsers import LogParser, detect_parser, get_parser, read_new_lines

if TYPE_CHECKING:  # pragma: no cover
    from .store import Store


GPU_MEM_MB = 80 * 1024
USERS = [
    "a.novak",
    "r.patel",
    "m.sato",
    "l.ferreira",
    "k.osei",
    "j.mueller",
    "s.ivanova",
    "d.kim",
]


@dataclass(frozen=True)
class PartitionSpec:
    prefix: str
    nodes: int
    cpus: int
    mem_gb: int
    gpus: int = 0
    gpu_type: str = ""


PARTITIONS: dict[str, PartitionSpec] = {
    "gpu": PartitionSpec("gpu", 6, 64, 512, 4, "A100-SXM4-80GB"),
    "cpu": PartitionSpec("cpu", 8, 128, 768, 0),
    "bigmem": PartitionSpec("mem", 2, 96, 3072, 0),
    "debug": PartitionSpec("dbg", 2, 16, 128, 1, "A100-PCIE-40GB"),
}


@dataclass(frozen=True)
class Template:
    fmt: str
    name: str
    partition: str
    nodes: int
    cpus_per_node: int
    gpus_per_node: int
    mem_gb_per_node: int
    steps: int
    min_duration: int
    max_duration: int


TEMPLATES: list[Template] = [
    Template("lammps", "lammps-polymer-melt", "gpu", 1, 32, 2, 64, 48_000, 240, 720),
    Template("gromacs", "md-protein-lysis", "gpu", 1, 16, 1, 32, 30_000, 180, 600),
    Template("gromacs", "md-water-box-1m", "gpu", 2, 48, 4, 96, 60_000, 300, 900),
    Template("vasp", "dft-gan-interface", "cpu", 2, 64, 0, 128, 40, 240, 780),
    Template("generic", "openfoam-wing-r300", "cpu", 2, 128, 0, 256, 2_000, 300, 840),
    Template("generic", "wrf-conus-12km", "bigmem", 2, 96, 0, 1024, 720, 360, 900),
    Template("generic", "ml-potential-train", "gpu", 1, 48, 4, 256, 5_000, 300, 900),
    Template("vasp", "dft-li-ion-cathode", "cpu", 1, 64, 0, 128, 30, 180, 600),
    Template("lammps", "lammps-metal-quench", "cpu", 1, 96, 0, 128, 30_000, 180, 600),
    Template("generic", "smoke-test-mpi", "debug", 1, 4, 0, 8, 100, 30, 120),
]


@dataclass
class JobRequest:
    name: str = ""
    partition: str = "gpu"
    nodes: int = 1
    cpus_per_node: int = 8
    gpus_per_node: int = 0
    mem_gb_per_node: int = 16
    time_limit_min: int = 10
    fmt: str | None = None


class LogStream:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._handle = open(path, "w", encoding="utf-8", buffering=1)

    def write(self, line: str) -> None:
        self._handle.write(line + "\n")

    def close(self) -> None:
        try:
            self._handle.close()
        except OSError:
            pass


class LogTail:
    """Incremental tailer + parser for one job log file."""

    def __init__(
        self,
        path: str | Path,
        fmt: str,
        total_steps: int,
        on_event: Callable[[str, str, float], None],
    ):
        self.path = str(path)
        self.fmt = fmt
        self.total_steps = total_steps
        self.on_event = on_event
        self.parser: LogParser | None = (
            get_parser(fmt) if fmt not in ("", "unknown") else None
        )
        self.offset = 0
        self.line_no = 0
        self.seq = 0
        self.lines: deque[dict] = deque(maxlen=1000)
        self.metrics: dict[str, float] = {}
        self.progress: float | None = None
        self.parsed_lines = 0
        self.last_ms = 0.0
        self._seen_events: dict[str, float] = {}

    def poll(self, now: float) -> list[dict]:
        lines, offset = read_new_lines(self.path, self.offset)
        if not lines:
            return []
        self.offset = offset
        if self.parser is None:
            self.parser = detect_parser(lines[:80])
            self.fmt = self.parser.name

        started = time.perf_counter()
        outcome = self.parser.parse(lines, self.line_no + 1, self.total_steps)
        self.last_ms = (time.perf_counter() - started) * 1000
        self.line_no += len(lines)
        self.parsed_lines += len(lines)
        self.metrics.update(outcome.metrics)
        if outcome.progress is not None:
            self.progress = outcome.progress

        fresh: list[dict] = []
        for record in outcome.records:
            self.seq += 1
            item = {
                "seq": self.seq,
                "ts": now,
                "text": record.text[:2000],
                "severity": record.severity,
            }
            self.lines.append(item)
            fresh.append(item)
            if record.severity in ("warning", "error", "fatal"):
                key = record.text[:120]
                if now - self._seen_events.get(key, 0.0) > 45:
                    self._seen_events[key] = now
                    self.on_event(record.severity, record.text[:400], now)
        return fresh


@dataclass
class _Runtime:
    template: Template
    total_steps: int
    duration: float
    step: float = 0.0
    speed: float = 1.0
    stream: LogStream | None = None
    tail: LogTail | None = None
    next_log: float = 0.0
    next_warning: float = 0.0
    fail_at: float | None = None
    cpu_base: float = 88.0
    gpu_base: float = 76.0
    mem_ratio: float = 0.82


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class SimulatedCollector:
    source = "simulated"

    def __init__(self, config: Config, store: "Store"):
        self.config = config
        self.store = store
        self.rng = random.Random(config.seed)
        self.started_at = time.time()
        self.log_dir = config.log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.nodes: dict[str, Node] = {}
        for partition, spec in PARTITIONS.items():
            for index in range(1, spec.nodes + 1):
                name = f"{spec.prefix}{index:02d}"
                self.nodes[name] = Node(
                    name=name,
                    partition=partition,
                    cpus=spec.cpus,
                    mem_mb=spec.mem_gb * 1024,
                    gpus=spec.gpus,
                    gpu_type=spec.gpu_type,
                    gpu_util=[0.0] * spec.gpus,
                    gpu_mem_mb=[0.0] * spec.gpus,
                )

        self.jobs: dict[str, Job] = {}
        self._runtime: dict[str, _Runtime] = {}
        self._next_id = 4_120_000
        self._last_tick = time.time()
        self._tick_count = 0
        self._series: deque[dict] = deque(maxlen=900)
        self._completions: deque[float] = deque(maxlen=200)
        self._started_waits: deque[float] = deque(maxlen=60)
        self._hold: dict[str, float] = {}
        self._kpis: dict = {}

        self._seed(time.time())

    # -- public API -----------------------------------------------------
    def tick(self, now: float | None = None) -> None:
        now = now or time.time()
        dt = min(5.0, max(0.0, now - self._last_tick))
        self._last_tick = now
        if dt <= 0:
            return
        self._maybe_submit(now, dt)
        self._refresh_nodes()
        self._schedule(now)
        self._advance(now, dt)
        self._refresh_nodes()
        self._sample(now)
        self._persist(now)

    def submit(self, request: JobRequest) -> Job:
        spec = PARTITIONS.get(request.partition)
        if spec is None:
            raise ValueError(f"unknown partition {request.partition!r}")
        if not 1 <= request.nodes <= spec.nodes:
            raise ValueError(f"nodes must be between 1 and {spec.nodes}")
        if not 1 <= request.cpus_per_node <= spec.cpus:
            raise ValueError(f"cpus per node must be between 1 and {spec.cpus}")
        if not 0 <= request.gpus_per_node <= spec.gpus:
            raise ValueError(f"gpus per node must be between 0 and {spec.gpus}")
        if not 1 <= request.mem_gb_per_node <= spec.mem_gb:
            raise ValueError(f"memory per node must be between 1 and {spec.mem_gb} GB")
        if not 1 <= request.time_limit_min <= 1440:
            raise ValueError("walltime must be between 1 and 1440 minutes")

        fmt = request.fmt or ("gromacs" if request.gpus_per_node else "generic")
        steps = {"lammps": 20_000, "gromacs": 12_000, "vasp": 30, "generic": 800}[fmt]
        template = Template(
            fmt=fmt,
            name=request.name.strip() or f"interactive-{fmt}",
            partition=request.partition,
            nodes=request.nodes,
            cpus_per_node=request.cpus_per_node,
            gpus_per_node=request.gpus_per_node,
            mem_gb_per_node=request.mem_gb_per_node,
            steps=steps,
            min_duration=request.time_limit_min * 60,
            max_duration=request.time_limit_min * 60,
        )
        now = time.time()
        job = self._new_job(template, now)
        job.time_limit_s = request.time_limit_min * 60
        self._runtime[job.job_id].duration = job.time_limit_s * 0.9
        self.jobs[job.job_id] = job
        self._event(job, "info", "job submitted by operator", "scheduler", now)
        self.store.upsert_jobs([job], now)
        return job

    def cancel(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if job is None or not job.state.active:
            return False
        now = time.time()
        if job.state is JobState.RUNNING:
            self._append_log(job, [f"slurmstepd: *** JOB {job.job_id} CANCELLED AT {time.ctime(now)} ***"])
        job.state = JobState.CANCELLED
        job.end_time = now
        job.reason = "Cancelled by operator"
        self._close_log(job, now)
        self._event(job, "warning", "job cancelled by operator", "scheduler", now)
        self.store.upsert_jobs([job], now)
        return True

    def log_delta(self, job_id: str, after_seq: int) -> list[dict]:
        runtime = self._runtime.get(job_id)
        if runtime is None or runtime.tail is None:
            return []
        return [line for line in runtime.tail.lines if line["seq"] > after_seq]

    def log_lines(self, job_id: str, limit: int = 300) -> list[dict]:
        runtime = self._runtime.get(job_id)
        if runtime is None or runtime.tail is None:
            return []
        return list(runtime.tail.lines)[-limit:]

    def parsed(self, job_id: str) -> dict | None:
        runtime = self._runtime.get(job_id)
        if runtime is None or runtime.tail is None:
            return None
        tail = runtime.tail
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
        for runtime in self._runtime.values():
            if runtime.stream:
                runtime.stream.close()

    # -- simulation -----------------------------------------------------
    def _seed(self, now: float) -> None:
        running_templates = [
            TEMPLATES[0],
            TEMPLATES[1],
            TEMPLATES[3],
            TEMPLATES[4],
            TEMPLATES[5],
            TEMPLATES[6],
        ]
        for template in running_templates:
            job = self._new_job(template, now)
            self.jobs[job.job_id] = job
            runtime = self._runtime[job.job_id]
            progress = self.rng.uniform(0.08, 0.78)
            start = now - progress * runtime.duration
            job.submit_time = start - self.rng.uniform(10, 120)
            job.time_limit_s = int(runtime.duration * 1.15) + 20
            if not self._start_job(job, start):
                job.state = JobState.PENDING
                continue
            job.progress = progress
            runtime.step = progress * runtime.total_steps
            job.step = int(runtime.step)
            self._write_history(job, runtime, progress, lines=16)
            runtime.next_log = now + self.rng.uniform(0.5, 2.0)
            job.history = [job.cpu_pct or 80.0]

        for index, template in enumerate((TEMPLATES[7], TEMPLATES[9], TEMPLATES[2], TEMPLATES[8])):
            job = self._new_job(template, now)
            job.submit_time = now - self.rng.uniform(20, 240)
            job.reason = "Priority" if index < 2 else "Resources"
            self.jobs[job.job_id] = job
            self._hold[job.job_id] = now + self.rng.uniform(25, 110)

        for template, state in ((TEMPLATES[8], JobState.COMPLETED), (TEMPLATES[3], JobState.FAILED)):
            job = self._new_job(template, now)
            self.jobs[job.job_id] = job
            end = now - self.rng.uniform(180, 1500)
            start = end - self._runtime[job.job_id].duration * 0.95
            job.submit_time = start - self.rng.uniform(10, 120)
            if not self._start_job(job, start):
                job.state = state
                job.end_time = end
                continue
            runtime = self._runtime[job.job_id]
            if state is JobState.COMPLETED:
                runtime.step = runtime.total_steps
                job.progress = 1.0
                job.step = runtime.total_steps
                self._write_history(job, runtime, 1.0, lines=18)
                self._append_log(job, self._final_lines(job, runtime))
                job.exit_code = 0
            else:
                runtime.step = runtime.total_steps * 0.42
                job.progress = 0.42
                job.step = int(runtime.step)
                self._write_history(job, runtime, 0.42, lines=8)
                self._append_log(job, self._failure_lines(job, runtime))
                job.exit_code = 1
            job.state = state
            job.end_time = end
            if state is JobState.COMPLETED:
                self._completions.append(end)
            self._close_log(job, end)
            self._event(job, "info" if state is JobState.COMPLETED else "error",
                        "job completed" if state is JobState.COMPLETED else "job failed (seeded)", "scheduler", end)

    def _new_job(self, template: Template, now: float) -> Job:
        self._next_id += 1
        duration = self.rng.uniform(template.min_duration, template.max_duration)
        job = Job(
            job_id=str(self._next_id),
            name=template.name,
            user=self.rng.choice(USERS),
            partition=template.partition,
            submit_time=now,
            nodes_requested=template.nodes,
            cpus_per_node=template.cpus_per_node,
            gpus_per_node=template.gpus_per_node,
            mem_per_node_mb=template.mem_gb_per_node * 1024,
            time_limit_s=int(duration * 1.1) + 10,
            total_steps=template.steps,
            log_format=template.fmt,
            reason="Resources",
        )
        self._runtime[job.job_id] = _Runtime(
            template=template,
            total_steps=template.steps,
            duration=duration,
            cpu_base=self.rng.uniform(78, 96),
            gpu_base=self.rng.uniform(58, 92),
            mem_ratio=self.rng.uniform(0.62, 0.92),
            speed=self.rng.uniform(0.9, 1.1),
        )
        return job

    def _maybe_submit(self, now: float, dt: float) -> None:
        active = sum(1 for job in self.jobs.values() if job.state.active)
        pending = sum(1 for job in self.jobs.values() if job.state is JobState.PENDING)
        if active >= 26:
            return
        rate = 1 / 18.0 if pending >= 2 else 1 / 9.0
        if self.rng.random() > dt * rate:
            return
        template = self.rng.choices(TEMPLATES, weights=[3, 3, 1, 2, 2, 1, 2, 1, 1, 1])[0]
        job = self._new_job(template, now)
        job.reason = "Priority" if pending >= 4 else "Resources"
        self.jobs[job.job_id] = job
        self._event(job, "info", "job submitted", "scheduler", now)

    def _allocate(self, job: Job) -> list[Allocation] | None:
        candidates = [
            node
            for node in self.nodes.values()
            if node.partition == job.partition
            and node.state != "down"
            and node.free_cpus >= job.cpus_per_node
            and node.free_mem_mb >= job.mem_per_node_mb
            and node.free_gpus >= job.gpus_per_node
        ]
        candidates.sort(key=lambda node: (node.cpu_used, node.name))
        chosen = candidates[: job.nodes_requested]
        if len(chosen) < job.nodes_requested:
            return None
        return [
            Allocation(node.name, job.cpus_per_node, job.gpus_per_node, job.mem_per_node_mb)
            for node in chosen
        ]

    def _start_job(self, job: Job, now: float) -> bool:
        allocations = self._allocate(job)
        if allocations is None:
            return False
        for alloc in allocations:
            node = self.nodes[alloc.node]
            node.cpu_used += alloc.cpus
            node.mem_alloc_mb += alloc.mem_mb
            node.gpu_used += alloc.gpus
        job.allocations = allocations
        job.state = JobState.RUNNING
        job.start_time = now
        job.reason = ""
        runtime = self._runtime[job.job_id]

        path = self.log_dir / f"{job.job_id}-{job.name}.{runtime.template.fmt}.log"
        runtime.stream = LogStream(path)
        job.log_path = str(path)
        for line in self._header_lines(job, runtime):
            runtime.stream.write(line)
        runtime.tail = LogTail(
            path,
            runtime.template.fmt,
            runtime.total_steps,
            self._event_callback(job.job_id),
        )
        runtime.next_log = now
        runtime.next_warning = now + self.rng.uniform(25, 60)
        runtime.fail_at = (
            self.rng.uniform(0.18, 0.92) if self.rng.random() < 0.05 else None
        )
        self._started_waits.append(max(0.0, now - job.submit_time))
        self._event(job, "info", f"job started on {len(allocations)} node(s)", "scheduler", now)
        return True

    def _schedule(self, now: float) -> None:
        pending = sorted(
            (job for job in self.jobs.values() if job.state is JobState.PENDING),
            key=lambda job: job.submit_time,
        )
        for job in pending:
            if now < self._hold.get(job.job_id, 0.0):
                job.reason = "Priority"
                continue
            if self._start_job(job, now):
                self._hold.pop(job.job_id, None)
                continue
            job.reason = "Resources" if len(pending) < 5 else "Priority"

    def _advance(self, now: float, dt: float) -> None:
        for job in list(self.jobs.values()):
            if job.state is not JobState.RUNNING:
                continue
            runtime = self._runtime[job.job_id]
            runtime.speed = _clamp(runtime.speed + self.rng.uniform(-0.02, 0.02), 0.78, 1.22)
            runtime.step += runtime.total_steps / runtime.duration * dt * runtime.speed
            job.progress = min(1.0, runtime.step / runtime.total_steps)
            job.step = min(runtime.total_steps, int(runtime.step))

            job.cpu_pct = _clamp(runtime.cpu_base + self.rng.gauss(0, 2.2), 30, 100)
            target_mem = job.mem_req_mb * runtime.mem_ratio
            job.mem_used_mb = _clamp(
                job.mem_used_mb
                + (target_mem - job.mem_used_mb) * min(1.0, dt / 15.0)
                + self.rng.gauss(0, target_mem * 0.008),
                0,
                job.mem_req_mb,
            )
            if job.gpus:
                job.gpu_util = _clamp(runtime.gpu_base + self.rng.gauss(0, 3.5), 0, 100)
                job.gpu_mem_mb = job.gpus * GPU_MEM_MB * (0.62 + 0.18 * job.progress)
            else:
                job.gpu_util = 0.0
                job.gpu_mem_mb = 0.0
            job.power_w = (
                85
                + job.cpus * 6.2 * job.cpu_pct / 100
                + job.gpus * 300 * job.gpu_util / 100
            )
            job.history = (job.history + [job.cpu_pct])[-40:]

            if now >= runtime.next_log:
                self._append_log(job, self._log_rows(job, runtime))
                runtime.next_log = now + self.rng.uniform(1.0, 2.2)
            if now >= runtime.next_warning:
                self._append_log(job, [self._warning_line(job, runtime)])
                runtime.next_warning = now + self.rng.uniform(35, 90)
            if runtime.tail:
                runtime.tail.poll(now)

            if runtime.fail_at is not None and job.progress >= runtime.fail_at:
                self._fail(job, now)
            elif job.elapsed(now) > job.time_limit_s:
                self._timeout(job, now)
            elif job.progress >= 1.0:
                self._complete(job, now)

    def _complete(self, job: Job, now: float) -> None:
        runtime = self._runtime[job.job_id]
        job.progress = 1.0
        job.step = job.total_steps
        job.exit_code = 0
        job.state = JobState.COMPLETED
        job.end_time = now
        self._append_log(job, self._final_lines(job, runtime))
        self._close_log(job, now)
        job.cpu_pct = 0.0
        job.gpu_util = 0.0
        job.mem_used_mb = 0.0
        self._completions.append(now)
        self._event(job, "info", "job completed", "scheduler", now)

    def _fail(self, job: Job, now: float) -> None:
        runtime = self._runtime[job.job_id]
        job.exit_code = 1
        job.state = JobState.FAILED
        job.end_time = now
        lines = self._failure_lines(job, runtime)
        self._append_log(job, lines)
        self._close_log(job, now)
        job.cpu_pct = 0.0
        job.gpu_util = 0.0
        self._event(job, "error", f"job failed: {lines[0][:160]}", "scheduler", now)

    def _timeout(self, job: Job, now: float) -> None:
        runtime = self._runtime[job.job_id]
        job.exit_code = 124
        job.state = JobState.TIMEOUT
        job.end_time = now
        self._append_log(
            job,
            [f"slurmstepd: *** JOB {job.job_id} ON {job.node_names[0] if job.node_names else 'node'} CANCELLED AT {time.ctime(now)} DUE TO TIME LIMIT ***"],
        )
        self._close_log(job, now)
        job.cpu_pct = 0.0
        job.gpu_util = 0.0
        self._event(job, "warning", "job hit walltime limit", "scheduler", now)

    def _close_log(self, job: Job, now: float) -> None:
        runtime = self._runtime[job.job_id]
        if runtime.tail:
            runtime.tail.poll(now)
        if runtime.stream:
            runtime.stream.close()
            runtime.stream = None

    def _refresh_nodes(self) -> None:
        for node in self.nodes.values():
            node.cpu_used = 0
            node.mem_alloc_mb = 0
            node.mem_used_mb = 0.0
            node.gpu_used = 0
            node.jobs = []
            if node.gpus:
                node.gpu_util = [0.0] * node.gpus
                node.gpu_mem_mb = [0.0] * node.gpus

        for job in self.jobs.values():
            if job.state is not JobState.RUNNING or not job.allocations:
                continue
            share = job.mem_used_mb / max(1, len(job.allocations))
            for alloc in job.allocations:
                node = self.nodes.get(alloc.node)
                if node is None:
                    continue
                node.cpu_used += alloc.cpus
                node.mem_alloc_mb += alloc.mem_mb
                node.mem_used_mb += share
                node.gpu_used += alloc.gpus
                node.jobs.append(job.job_id)
                if alloc.gpus and node.gpus:
                    free_slots = [i for i, value in enumerate(node.gpu_util) if value == 0.0]
                    for slot in free_slots[: alloc.gpus]:
                        node.gpu_util[slot] = _clamp(
                            job.gpu_util + self.rng.uniform(-4, 4), 0, 100
                        )
                        node.gpu_mem_mb[slot] = job.gpu_mem_mb / max(1, job.gpus)

        for node in self.nodes.values():
            average_gpu = statistics.fmean(node.gpu_util) if node.gpu_util else 0.0
            load = node.cpu_used / node.cpus if node.cpus else 0.0
            node.temp_c = 29 + 0.26 * average_gpu + 9 * load + self.rng.uniform(-0.4, 0.4)
            if node.cpu_used >= node.cpus:
                node.state = "alloc"
            elif node.cpu_used > 0:
                node.state = "mixed"
            else:
                node.state = "idle"

    def _sample(self, now: float) -> None:
        running = [job for job in self.jobs.values() if job.state is JobState.RUNNING]
        pending = [job for job in self.jobs.values() if job.state is JobState.PENDING]
        total_cpus = sum(node.cpus for node in self.nodes.values()) or 1
        used_cpus = sum(node.cpu_used for node in self.nodes.values())
        total_mem = sum(node.mem_mb for node in self.nodes.values()) or 1
        mem_used = sum(job.mem_used_mb for job in running)
        device_utils = [value for node in self.nodes.values() for value in node.gpu_util]
        gpu_pct = statistics.fmean(device_utils) if device_utils else 0.0
        power_kw = sum(job.power_w for job in running) / 1000
        gpu_mem_gb = sum(sum(node.gpu_mem_mb) for node in self.nodes.values()) / 1024

        sample = {
            "ts": now,
            "cpu": round(100 * used_cpus / total_cpus, 1),
            "mem": round(100 * mem_used / total_mem, 1),
            "gpu": round(gpu_pct, 1),
            "running": len(running),
            "pending": len(pending),
            "power_kw": round(power_kw, 1),
        }
        self._series.append(sample)

        waits = list(self._started_waits) or [max(0.0, now - job.submit_time) for job in pending]
        queue_wait = statistics.median(waits) if waits else 0.0
        recent = [ts for ts in self._completions if now - ts <= 900]
        self._kpis = {
            "running": len(running),
            "pending": len(pending),
            "jobs_total": len(self.jobs),
            "cpu_pct": sample["cpu"],
            "mem_pct": sample["mem"],
            "mem_used_gb": round(mem_used / 1024, 1),
            "mem_total_gb": round(total_mem / 1024, 0),
            "gpu_pct": sample["gpu"],
            "gpu_mem_gb": round(gpu_mem_gb or 0.0, 1),
            "gpu_allocated": sum(node.gpu_used for node in self.nodes.values()),
            "gpu_total": sum(node.gpus for node in self.nodes.values()),
            "power_kw": sample["power_kw"],
            "queue_wait_s": round(queue_wait, 1),
            "throughput_per_hour": round(len(recent) * 4, 1),
            "nodes_allocated": sum(1 for node in self.nodes.values() if node.cpu_used > 0),
            "nodes_total": len(self.nodes),
            "uptime_s": round(now - self.started_at, 0),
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
        if self._tick_count % 3 == 0:
            for job in self.jobs.values():
                if job.state is JobState.RUNNING:
                    self.store.insert_job_sample(
                        job.job_id,
                        now,
                        job.cpu_pct,
                        job.mem_used_mb,
                        job.gpu_util,
                        job.gpu_mem_mb,
                        job.progress,
                    )
        if self._tick_count % 120 == 0:
            self.store.prune(self.config.retention_hours)
            self._prune_memory()

    def _prune_memory(self, keep: int = 220) -> None:
        if len(self.jobs) <= keep:
            return
        finished = sorted(
            (job for job in self.jobs.values() if not job.state.active),
            key=lambda job: job.end_time or 0.0,
        )
        for job in finished[: len(self.jobs) - keep]:
            self.jobs.pop(job.job_id, None)
            self._runtime.pop(job.job_id, None)

    # -- log generation -------------------------------------------------
    def _event_callback(self, job_id: str) -> Callable[[str, str, float], None]:
        def callback(severity: str, message: str, ts: float) -> None:
            self.store.add_event(job_id, severity, message, "log", ts)

        return callback

    def _event(self, job: Job, severity: str, message: str, category: str, ts: float) -> None:
        self.store.add_event(job.job_id, severity, message, category, ts)

    def _append_log(self, job: Job, lines: list[str]) -> None:
        runtime = self._runtime[job.job_id]
        if runtime.stream is None:
            return
        for line in lines:
            runtime.stream.write(line)

    def _write_history(self, job: Job, runtime: _Runtime, frac: float, lines: int) -> None:
        target = frac * runtime.total_steps
        for index in range(1, lines + 1):
            runtime.step = target * index / lines
            self._append_log(job, self._log_rows(job, runtime))
        runtime.step = target
        if runtime.tail:
            runtime.tail.poll(time.time())

    def _header_lines(self, job: Job, runtime: _Runtime) -> list[str]:
        fmt = runtime.template.fmt
        if fmt == "lammps":
            return [
                "LAMMPS (2 Aug 2023 - Update 1)",
                f"  using {job.cpus} OpenMP threads",
                "  unit style  : metal",
                "  atom style  : full",
                f"reading data file {job.name}.data ...",
                "  172800 atoms",
                "  216000 bonds",
                "Step Temp E_pair E_mol TotEng Press",
            ]
        if fmt == "gromacs":
            return [
                "GROMACS version:    2023.3",
                "Command line:",
                f"  gmx mdrun -deffnm md -nb gpu -pme gpu -ntomp {job.cpus_per_node}",
                "Input Parameters:",
                "   integrator           = md",
                f"   nsteps               = {job.total_steps}",
                "   dt                   = 0.002",
                "Step           Time",
            ]
        if fmt == "vasp":
            return [
                " vasp.6.4.2 05Apr23 (build Aug 02 2023)",
                f" POSCAR: {job.name}.vasp",
                " NIONS =   192",
                " IBRION =   2",
                f" NSW    =   {job.total_steps}",
            ]
        return [
            f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {job.name}: launching on {job.nodes_requested} node(s), {job.cpus} ranks",
            f"[INFO] solver=simpleFoam | maxIter={job.total_steps} | partition={job.partition}",
        ]

    def _log_rows(self, job: Job, runtime: _Runtime) -> list[str]:
        fmt = runtime.template.fmt
        step = min(job.total_steps, int(runtime.step))
        progress = job.progress
        rng = self.rng

        if fmt == "lammps":
            temp = 300 + 6 * math.sin(progress * 24) + rng.uniform(-0.6, 0.6)
            epair = -6.15 + 0.05 * math.sin(progress * 17)
            etotal = epair + 0.12 + rng.uniform(-0.002, 0.002)
            press = 1.2 + 0.4 * math.sin(progress * 9)
            return [f"{step:>8d} {temp:9.2f} {epair:14.4f} {0.0:10.4f} {etotal:14.4f} {press:10.2f}"]
        if fmt == "gromacs":
            rows = [f"{step:>8d} {step * 0.002:14.3f}"]
            if step % 2000 < 120:
                perf = 118 + 34 * math.sin(progress * 5) + rng.uniform(-2, 2)
                rows.append(f"Performance:      {perf:6.1f}     ns/day")
            return rows
        if fmt == "vasp":
            ionic = max(1, min(job.total_steps, int(progress * job.total_steps) + 1))
            energy = -412.83 + 0.4 * math.sin(progress * 8) + rng.uniform(-0.002, 0.002)
            return [
                "----------------------------------------",
                f"    Iteration    1(  {ionic:2d})",
                "----------------------------------------",
                f"    free  energy   TOTEN  =       {energy:.6f} eV",
            ]
        residual = 1e-3 * math.exp(-3 * progress) + 1e-7
        loss = 0.8 * math.exp(-2.2 * progress) + 0.02
        return [
            f"[INFO] step {step}/{job.total_steps} | {progress * 100:5.1f}% complete | "
            f"residual={residual:.2e} | loss={loss:.4f} | elapsed={job.elapsed():.0f}s"
        ]

    def _warning_line(self, job: Job, runtime: _Runtime) -> str:
        fmt = runtime.template.fmt
        if fmt == "lammps":
            return "WARNING: Inconsistent image flags (src/domain.cpp:1055)"
        if fmt == "gromacs":
            return "WARNING: Listed nonbonded interaction between particles 4212 and 4215 at distance 3.211"
        if fmt == "vasp":
            return "WARNING: DENTET: electronic entropy is large"
        node = job.node_names[0] if job.node_names else "node"
        return f"[WARNING] low memory headroom on {node} (12% free)"

    def _failure_lines(self, job: Job, runtime: _Runtime) -> list[str]:
        fmt = runtime.template.fmt
        if fmt == "lammps":
            return [
                "ERROR: Out of memory (src/memory.cpp:142)",
                f"Last command: run {max(0, job.total_steps - job.step)}",
                "Fatal error in PMPI_Abort: Aborting the MPI application",
            ]
        if fmt == "gromacs":
            return [
                "Fatal error:",
                f"There is no domain decomposition for {job.cpus} ranks that is compatible with the given box",
            ]
        if fmt == "vasp":
            return [
                "ZBRENT: fatal error in bracketing",
                "VERY BAD NEWS! internal error in subroutine IBZKPT",
            ]
        return [
            "[ERROR] CUDA error: an illegal memory access was encountered",
            "MPI_ABORT was invoked on rank 7 in communicator MPI_COMM_WORLD",
        ]

    def _final_lines(self, job: Job, runtime: _Runtime) -> list[str]:
        fmt = runtime.template.fmt
        if fmt == "lammps":
            return [
                f"Loop time of {runtime.duration * 0.97:.3f} on {job.cpus} procs for {job.total_steps} steps",
                f"Total wall time: {int(runtime.duration) // 3600}:{int(runtime.duration) % 3600 // 60:02d}:{int(runtime.duration) % 60:02d}",
            ]
        if fmt == "gromacs":
            return [
                f"Writing checkpoint, step {job.total_steps} at {time.strftime('%a %b %d %H:%M:%S %Y')}",
                "Finished mdrun on rank 0",
            ]
        if fmt == "vasp":
            return [
                " reached required accuracy - stopping structural energy minimisation",
                f" Total CPU time used (sec): {runtime.duration:.1f}",
            ]
        return [f"[INFO] run complete | 100.0% | wrote output to /scratch/{job.user}/{job.name}"]
