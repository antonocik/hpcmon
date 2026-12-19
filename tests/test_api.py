import time

import pytest
from fastapi.testclient import TestClient

from hpcmon.api import create_app
from hpcmon.config import Config


@pytest.fixture()
def client(tmp_path):
    app = create_app(Config(data_dir=tmp_path, seed=11, tick=0.25))
    with TestClient(app) as test_client:
        deadline = time.time() + 5
        while time.time() < deadline:
            overview = test_client.get("/api/overview").json()
            if overview["kpis"]:
                break
            time.sleep(0.05)
        yield test_client


def test_health_and_overview(client):
    health = client.get("/api/health").json()
    assert health["ok"] is True
    assert health["source"] == "simulated"

    overview = client.get("/api/overview").json()
    assert overview["cluster"] == "orbit-a100"
    assert len(overview["nodes"]) == 18
    assert overview["jobs"]
    assert overview["kpis"]["running"] >= 1
    assert overview["partitions"]
    assert {"ts", "cpu", "mem", "gpu"} <= set(overview["series"][0])
    assert overview["parsers"]["active_tails"] >= 1


def test_job_filters_and_detail(client):
    jobs = client.get("/api/jobs?state=RUNNING").json()["jobs"]
    assert jobs and all(job["state"] == "RUNNING" for job in jobs)

    job = jobs[0]
    detail = client.get(f"/api/jobs/{job['job_id']}").json()
    assert detail["job"]["job_id"] == job["job_id"]
    assert detail["parsed"]["format"] in {"lammps", "gromacs", "vasp", "generic"}
    assert detail["log"]

    log = client.get(f"/api/jobs/{job['job_id']}/log?limit=10").json()
    assert 0 < len(log["lines"]) <= 10
    last_seq = log["lines"][-1]["seq"]
    delta = client.get(
        f"/api/jobs/{job['job_id']}/log?after_seq={last_seq}"
    ).json()
    assert all(line["seq"] > last_seq for line in delta["lines"])

    assert client.get("/api/jobs/does-not-exist").status_code == 404


def test_submit_and_cancel(client):
    payload = {
        "name": "api-test",
        "partition": "debug",
        "nodes": 1,
        "cpus_per_node": 2,
        "gpus_per_node": 1,
        "mem_gb_per_node": 4,
        "time_limit_min": 2,
    }
    created = client.post("/api/jobs", json=payload)
    assert created.status_code == 201
    job_id = created.json()["job"]["job_id"]

    cancelled = client.post(f"/api/jobs/{job_id}/cancel")
    assert cancelled.status_code == 200
    assert client.post(f"/api/jobs/{job_id}/cancel").status_code == 409

    invalid = client.post("/api/jobs", json={**payload, "gpus_per_node": 6})
    assert invalid.status_code == 400
    assert client.post("/api/jobs", json={**payload, "partition": "nope"}).status_code == 400


def test_events_and_history(client):
    events = client.get("/api/events?limit=20").json()["events"]
    assert events
    errors = client.get("/api/events?severity=error,fatal").json()["events"]
    assert all(event["severity"] in ("error", "fatal") for event in errors)

    history = client.get("/api/history/cluster?minutes=10").json()["samples"]
    assert history


def test_websocket_snapshot_and_log_stream(client):
    running = client.get("/api/jobs?state=RUNNING").json()["jobs"][0]
    with client.websocket_connect("/ws") as websocket:
        snapshot = websocket.receive_json()
        assert snapshot["type"] == "snapshot"
        assert snapshot["jobs"]

        websocket.send_json({"type": "subscribe", "job_id": running["job_id"], "after_seq": 0})
        for _ in range(20):
            message = websocket.receive_json()
            if message["type"] == "log":
                assert message["job_id"] == running["job_id"]
                assert message["lines"]
                assert message["parsed"] is not None
                return
        pytest.fail("no log message received")
