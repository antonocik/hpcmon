import time

import pytest

from hpcmon.models import Job, JobState
from hpcmon.store import Store


@pytest.fixture()
def store(tmp_path):
    instance = Store(tmp_path / "test.db")
    yield instance
    instance.close()


def make_job(job_id="100", state=JobState.RUNNING, name="job-a", user="a.novak"):
    return Job(
        job_id=job_id,
        name=name,
        user=user,
        partition="gpu",
        state=state,
        submit_time=time.time() - 60,
        start_time=time.time() - 30,
        cpus_per_node=8,
        gpus_per_node=1,
        mem_per_node_mb=4096,
        total_steps=100,
    )


def test_upsert_and_query_jobs(store):
    store.upsert_jobs([make_job(), make_job("101", JobState.PENDING, "job-b", "r.patel")])
    assert len(store.jobs()) == 2
    assert [row["job_id"] for row in store.jobs(states=["PENDING"])] == ["101"]
    assert [row["job_id"] for row in store.jobs(search="job-a")] == ["100"]
    assert store.job_counts() == {"RUNNING": 1, "PENDING": 1}

    job = make_job()
    job.progress = 0.5
    store.upsert_jobs([job])
    assert store.get_job("100")["progress"] == pytest.approx(0.5)
    assert store.get_job("missing") is None


def test_events(store):
    now = time.time()
    store.add_event("100", "warning", "low memory", "log", now - 10)
    store.add_event("101", "error", "cuda error", "log", now)
    events = store.recent_events(10)
    assert [event["severity"] for event in events] == ["warning", "error"]
    assert len(store.recent_events(10, since=now - 1)) == 1
    assert [event["job_id"] for event in store.events_for_job("100")] == ["100"]


def test_samples_and_history(store):
    now = time.time()
    store.insert_cluster_sample(now, 3, 2, 55.5, 120.0, 70.0, 4.2)
    store.insert_cluster_sample(now + 1, 4, 1, 60.0, 130.0, 75.0, 4.5)
    history = store.cluster_history(minutes=5, max_points=10)
    assert len(history) == 2
    assert history[-1]["running"] == 4

    store.insert_job_sample("100", now, 80.0, 2048.0, 70.0, 4096.0, 0.4)
    store.insert_job_sample("100", now + 1, 82.0, 2100.0, 72.0, 4200.0, 0.45)
    samples = store.job_history("100")
    assert [sample["progress"] for sample in samples] == pytest.approx([0.4, 0.45])


def test_prune_removes_old_rows(store):
    old = time.time() - 7200
    store.insert_cluster_sample(old, 1, 0, 10.0, 10.0, 0.0, 1.0)
    store.insert_cluster_sample(time.time(), 2, 0, 20.0, 20.0, 0.0, 2.0)
    store.add_event("100", "info", "old", "scheduler", old)
    store.add_event("101", "info", "new", "scheduler", time.time())

    store.prune(retention_hours=1)

    assert len(store.cluster_history(minutes=120)) == 1
    assert [event["message"] for event in store.recent_events(10)] == ["new"]
