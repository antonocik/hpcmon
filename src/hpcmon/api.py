"""FastAPI application: REST snapshot/history endpoints plus a live WebSocket."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
import json
from pathlib import Path
import time

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .collectors import JobRequest, SimulatedCollector
from .config import Config
from .hub import Hub
from .models import JobState
from .store import Store

STATIC_DIR = Path(__file__).parent / "static"
STATE_ORDER = {
    JobState.RUNNING: 0,
    JobState.PENDING: 1,
    JobState.FAILED: 2,
    JobState.TIMEOUT: 2,
    JobState.CANCELLED: 3,
    JobState.COMPLETED: 4,
}


class SubmitRequest(BaseModel):
    name: str = ""
    partition: str = "gpu"
    nodes: int = Field(1, ge=1, le=8)
    cpus_per_node: int = Field(8, ge=1, le=256)
    gpus_per_node: int = Field(0, ge=0, le=8)
    mem_gb_per_node: int = Field(16, ge=1, le=4096)
    time_limit_min: int = Field(10, ge=1, le=1440)
    fmt: str | None = None


def build_collector(config: Config, store: Store):
    if config.source == "slurm":
        from .slurm import SlurmCollector

        return SlurmCollector(config, store)
    return SimulatedCollector(config, store)


def _partitions(nodes) -> list[dict]:
    grouped: dict[str, dict] = {}
    for node in nodes.values():
        entry = grouped.setdefault(
            node.partition,
            {
                "name": node.partition,
                "nodes": 0,
                "cpus": 0,
                "gpus": 0,
                "gpu_type": node.gpu_type,
                "down": 0,
            },
        )
        entry["nodes"] += 1
        entry["cpus"] += node.cpus
        entry["gpus"] += node.gpus
        if node.state == "down":
            entry["down"] += 1
    return [grouped[name] for name in sorted(grouped)]


def _stored_job(row: dict) -> dict:
    """Normalise a persisted job row to the live job payload shape."""
    start = row.get("start_time") or row["submit_time"]
    end = row.get("end_time") or time.time()
    return {
        "job_id": row["job_id"],
        "name": row["name"],
        "user": row["user"],
        "partition": row["partition"],
        "state": row["state"],
        "submit_time": row["submit_time"],
        "start_time": row.get("start_time"),
        "end_time": row.get("end_time"),
        "nodes_requested": row["nodes_requested"],
        "cpus": row["cpus"],
        "gpus": row["gpus"],
        "mem_req_mb": row["mem_req_mb"],
        "mem_used_mb": 0,
        "time_limit_s": row["time_limit_s"],
        "elapsed_s": round(max(0.0, end - start), 1),
        "wait_s": round(max(0.0, start - row["submit_time"]), 1),
        "cpu_pct": 0,
        "gpu_util": 0,
        "gpu_mem_mb": 0,
        "power_w": 0,
        "progress": row["progress"],
        "step": 0,
        "total_steps": 0,
        "exit_code": row["exit_code"],
        "reason": "",
        "log_format": row["log_format"] or "unknown",
        "nodes": [],
        "history": [],
    }


def _parser_summary(collector) -> dict:
    formats: dict[str, int] = {}
    parsed_lines = 0
    max_ms = 0.0
    tails = 0
    for job in collector.jobs.values():
        parsed = collector.parsed(job.job_id)
        if not parsed:
            continue
        tails += 1
        formats[parsed["format"]] = formats.get(parsed["format"], 0) + 1
        parsed_lines += parsed["parsed_lines"]
        max_ms = max(max_ms, parsed["parse_ms"])
    return {
        "formats": formats,
        "parsed_lines": parsed_lines,
        "last_parse_ms": round(max_ms, 3),
        "active_tails": tails,
    }


def build_snapshot(app: FastAPI, now: float | None = None) -> dict:
    now = now or time.time()
    state = app.state
    collector = state.collector
    jobs = sorted(
        collector.jobs.values(),
        key=lambda job: (STATE_ORDER.get(job.state, 9), -job.submit_time),
    )
    events = state.store.recent_events(50)
    alerts = sum(1 for event in events if event["severity"] in ("error", "fatal"))
    kpis = collector.kpis()
    kpis["alerts"] = alerts
    return {
        "ts": now,
        "source": collector.source,
        "cluster": state.config.cluster_name,
        "version": __version__,
        "kpis": kpis,
        "series": collector.series[-240:],
        "nodes": [node.to_dict() for node in collector.nodes.values()],
        "partitions": _partitions(collector.nodes),
        "jobs": [job.to_dict(now) for job in jobs[:80]],
        "events": events,
        "parsers": _parser_summary(collector),
        "clients": state.hub.client_count,
    }


def create_app(config: Config | None = None) -> FastAPI:
    cfg = config or Config.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg.log_dir.mkdir(parents=True, exist_ok=True)
        store = Store(cfg.db_path)
        collector = build_collector(cfg, store)
        hub = Hub()
        app.state.config = cfg
        app.state.store = store
        app.state.collector = collector
        app.state.hub = hub
        task = asyncio.create_task(_stream_loop(app))
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            collector.shutdown()
            store.close()

    app = FastAPI(title="hpcmon", version=__version__, lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    async def _stream_loop(app: FastAPI) -> None:
        while True:
            started = time.perf_counter()
            now = time.time()
            app.state.collector.tick(now)
            await app.state.hub.broadcast({"type": "snapshot", **build_snapshot(app, now)})
            await _push_logs(app)
            elapsed = time.perf_counter() - started
            await asyncio.sleep(max(0.05, app.state.config.tick - elapsed))

    async def _push_logs(app: FastAPI) -> None:
        collector = app.state.collector
        hub = app.state.hub
        for websocket, subscriptions in hub.subscriptions():
            for job_id, after_seq in list(subscriptions.items()):
                lines = collector.log_delta(job_id, after_seq)
                if not lines:
                    continue
                hub.advance(websocket, job_id, lines[-1]["seq"])
                job = collector.jobs.get(job_id)
                await hub.send(
                    websocket,
                    {
                        "type": "log",
                        "job_id": job_id,
                        "lines": lines[-400:],
                        "parsed": collector.parsed(job_id),
                        "job": job.to_dict(now=time.time()) if job else None,
                    },
                )

    # -- pages ----------------------------------------------------------
    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    # -- REST -----------------------------------------------------------
    @app.get("/api/health")
    def health() -> dict:
        collector = app.state.collector
        return {
            "ok": True,
            "version": __version__,
            "source": collector.source,
            "cluster": app.state.config.cluster_name,
            "jobs": len(collector.jobs),
            "clients": app.state.hub.client_count,
            "uptime_s": collector.kpis().get("uptime_s", 0),
        }

    @app.get("/api/overview")
    def overview() -> dict:
        return build_snapshot(app)

    @app.get("/api/jobs")
    def list_jobs(
        state: str | None = None,
        q: str | None = None,
        limit: int = Query(120, ge=1, le=500),
        history: bool = False,
    ) -> dict:
        now = time.time()
        collector = app.state.collector
        if history:
            wanted = state.split(",") if state else None
            return {"jobs": app.state.store.jobs(wanted, q, limit)}
        jobs = list(collector.jobs.values())
        if state:
            wanted = {value.strip().upper() for value in state.split(",") if value.strip()}
            jobs = [job for job in jobs if job.state.value in wanted]
        if q:
            needle = q.lower()
            jobs = [
                job
                for job in jobs
                if needle in job.name.lower()
                or needle in job.job_id
                or needle in job.user.lower()
            ]
        jobs.sort(key=lambda job: (STATE_ORDER.get(job.state, 9), -job.submit_time))
        return {"jobs": [job.to_dict(now) for job in jobs[:limit]]}

    @app.get("/api/jobs/{job_id}")
    def job_detail(job_id: str) -> dict:
        now = time.time()
        collector = app.state.collector
        job = collector.jobs.get(job_id)
        if job is None:
            row = app.state.store.get_job(job_id)
            if row is None:
                raise HTTPException(status_code=404, detail="job not found")
            return {
                "job": _stored_job(row),
                "parsed": None,
                "log": [],
                "samples": app.state.store.job_history(job_id, 240),
                "events": app.state.store.events_for_job(job_id, 50),
            }
        return {
            "job": job.to_dict(now),
            "parsed": collector.parsed(job_id),
            "log": collector.log_lines(job_id, 300),
            "samples": app.state.store.job_history(job_id, 240),
            "events": app.state.store.events_for_job(job_id, 50),
        }

    @app.get("/api/jobs/{job_id}/log")
    def job_log(
        job_id: str,
        after_seq: int = Query(0, ge=0),
        limit: int = Query(400, ge=1, le=2000),
    ) -> dict:
        collector = app.state.collector
        if job_id not in collector.jobs:
            raise HTTPException(status_code=404, detail="job not found")
        if after_seq:
            lines = collector.log_delta(job_id, after_seq)[-limit:]
        else:
            lines = collector.log_lines(job_id, limit)
        return {
            "job_id": job_id,
            "lines": lines,
            "parsed": collector.parsed(job_id),
        }

    @app.post("/api/jobs", status_code=201)
    def submit_job(payload: SubmitRequest) -> dict:
        collector = app.state.collector
        if not isinstance(collector, SimulatedCollector):
            raise HTTPException(status_code=403, detail="submission disabled for this collector")
        if payload.fmt and payload.fmt not in ("lammps", "gromacs", "vasp", "generic"):
            raise HTTPException(status_code=400, detail="unknown log format")
        try:
            job = collector.submit(
                JobRequest(
                    name=payload.name,
                    partition=payload.partition,
                    nodes=payload.nodes,
                    cpus_per_node=payload.cpus_per_node,
                    gpus_per_node=payload.gpus_per_node,
                    mem_gb_per_node=payload.mem_gb_per_node,
                    time_limit_min=payload.time_limit_min,
                    fmt=payload.fmt,
                )
            )
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"job": job.to_dict(time.time())}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict:
        collector = app.state.collector
        if job_id not in collector.jobs:
            raise HTTPException(status_code=404, detail="job not found")
        try:
            cancelled = collector.cancel(job_id)
        except PermissionError as error:
            raise HTTPException(status_code=403, detail=str(error)) from error
        if not cancelled:
            raise HTTPException(status_code=409, detail="job is not running or pending")
        return {"ok": True, "job_id": job_id}

    @app.get("/api/events")
    def events(
        limit: int = Query(100, ge=1, le=500),
        severity: str | None = None,
    ) -> dict:
        rows = app.state.store.recent_events(limit)
        if severity:
            wanted = {value.strip() for value in severity.split(",")}
            rows = [row for row in rows if row["severity"] in wanted]
        return {"events": rows}

    @app.get("/api/history/cluster")
    def cluster_history(
        minutes: float = Query(60, ge=1, le=1440),
        points: int = Query(240, ge=10, le=1000),
    ) -> dict:
        return {"samples": app.state.store.cluster_history(minutes, points)}

    # -- websocket ------------------------------------------------------
    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        hub: Hub = app.state.hub
        await hub.connect(websocket)
        try:
            await hub.send(websocket, {"type": "snapshot", **build_snapshot(app)})
            while True:
                raw = await websocket.receive_text()
                try:
                    message = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                kind = message.get("type")
                if kind == "subscribe" and message.get("job_id"):
                    hub.subscribe(
                        websocket,
                        str(message["job_id"]),
                        int(message.get("after_seq", 0)),
                    )
                elif kind == "unsubscribe" and message.get("job_id"):
                    hub.unsubscribe(websocket, str(message["job_id"]))
                elif kind == "ping":
                    await hub.send(websocket, {"type": "pong", "ts": time.time()})
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            hub.disconnect(websocket)

    return app
