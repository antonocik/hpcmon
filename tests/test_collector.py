import time

import pytest

from hpcmon.collectors import JobRequest, SimulatedCollector
from hpcmon.config import Config
from hpcmon.models import JobState
from hpcmon.store import Store


@pytest.fixture()
def cluster(tmp_path):
    config = Config(data_dir=tmp_path, seed=7, tick=1.0)
    store = Store(config.db_path)
    collector = SimulatedCollector(config, store)
    yield collector, store, config
    collector.shutdown()
    store.close()


def advance(collector, seconds, step=1.0):
    now = time.time()
    ticks = int(seconds / step)
    for index in range(1, ticks + 1):
        collector.tick(now + index * step)
    return now + ticks * step


def test_seed_creates_nodes_jobs_and_logs(cluster):
    collector, store, config = cluster
    assert len(collector.nodes) == 18
    assert any(node.gpus for node in collector.nodes.values())
    states = {job.state for job in collector.jobs.values()}
    assert JobState.RUNNING in states
    assert JobState.PENDING in states

    running = [job for job in collector.jobs.values() if job.state is JobState.RUNNING]
    assert running
    for job in running:
        assert job.allocations
        parsed = collector.parsed(job.job_id)
        assert parsed is not None
        assert parsed["format"] == job.log_format
        assert collector.log_lines(job.job_id)
    assert config.log_dir.exists()


def test_tick_updates_metrics_and_series(cluster):
    collector, _, _ = cluster
    advance(collector, 10)
    kpis = collector.kpis()
    assert kpis["running"] >= 1
    assert 0 <= kpis["cpu_pct"] <= 100
    assert kpis["nodes_total"] == 18
    assert len(collector.series) >= 10
    assert collector.series[-1]["ts"] > collector.series[0]["ts"]


def test_submit_and_allocate(cluster):
    collector, store, _ = cluster
    job = collector.submit(
        JobRequest(
            name="pytest-job",
            partition="debug",
            nodes=1,
            cpus_per_node=2,
            gpus_per_node=1,
            mem_gb_per_node=4,
            time_limit_min=1,
        )
    )
    assert job.state is JobState.PENDING
    assert store.get_job(job.job_id)["name"] == "pytest-job"

    collector._runtime[job.job_id].fail_at = None
    advance(collector, 3)

    assert job.state in (JobState.RUNNING, JobState.PENDING)
    if job.state is JobState.RUNNING:
        assert job.allocations
        node = collector.nodes[job.allocations[0].node]
        assert node.cpu_used >= 2
        assert node.gpu_used >= 1


def test_job_completes_and_releases_resources(cluster):
    collector, _, _ = cluster
    job = collector.submit(
        JobRequest(
            name="short-job",
            partition="debug",
            nodes=1,
            cpus_per_node=1,
            gpus_per_node=0,
            mem_gb_per_node=2,
            time_limit_min=1,
        )
    )
    runtime = collector._runtime[job.job_id]
    runtime.fail_at = None
    runtime.duration = 20.0

    now = time.time()
    for index in range(1, 40):
        collector.tick(now + index)
        if job.state is not JobState.RUNNING and job.start_time is not None:
            break

    assert job.state is JobState.COMPLETED
    assert job.exit_code == 0
    assert job.progress == pytest.approx(1.0)
    node = collector.nodes[job.allocations[0].node]
    assert node.cpu_used == 0
    assert job.job_id in {event["job_id"] for event in collector.store.recent_events(50)}


def test_cancel_running_job(cluster):
    collector, _, _ = cluster
    running = next(job for job in collector.jobs.values() if job.state is JobState.RUNNING)
    assert collector.cancel(running.job_id) is True
    assert running.state is JobState.CANCELLED
    assert collector.cancel(running.job_id) is False


def test_submit_validation(cluster):
    collector, _, _ = cluster
    with pytest.raises(ValueError):
        collector.submit(JobRequest(partition="nope"))
    with pytest.raises(ValueError):
        collector.submit(JobRequest(partition="cpu", gpus_per_node=2))
    with pytest.raises(ValueError):
        collector.submit(JobRequest(partition="gpu", cpus_per_node=999))


def test_log_delta_is_incremental(cluster):
    collector, _, _ = cluster
    advance(collector, 5)
    running = next(job for job in collector.jobs.values() if job.state is JobState.RUNNING)
    lines = collector.log_delta(running.job_id, 0)
    assert lines
    last_seq = lines[-1]["seq"]
    assert collector.log_delta(running.job_id, last_seq) == []
    advance(collector, 4)
    fresh = collector.log_delta(running.job_id, last_seq)
    assert all(line["seq"] > last_seq for line in fresh)
