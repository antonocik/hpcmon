import pytest

from hpcmon.slurm import (
    parse_duration,
    parse_gres,
    parse_memory_mb,
    parse_sacct,
    parse_sinfo,
    parse_squeue,
)


@pytest.mark.parametrize(
    "value,expected",
    [("12:34", 754), ("3:04:05", 11045), ("1-02:03:04", 93784), ("", 0), ("UNLIMITED", 0)],
)
def test_parse_duration(value, expected):
    assert parse_duration(value) == expected


@pytest.mark.parametrize(
    "value,expected",
    [("64G", 65536), ("512000M", 512000), ("2T", 2 * 1024 * 1024), ("0", 0), ("", 0)],
)
def test_parse_memory(value, expected):
    assert parse_memory_mb(value) == expected


def test_parse_gres():
    assert parse_gres("gpu:a100:4(S:0-1)") == (4, "a100")
    assert parse_gres("gpu:2") == (2, "")
    assert parse_gres("(null)") == (0, "")


def test_parse_squeue_row():
    line = "123|train|a.novak|gpu|RUNNING|1:02:03|1-00:00:00|1|32|64G|gpu:a100:2|None|2024-01-01T10:00:00|/scratch/a"
    job = parse_squeue(line)[0]
    assert job["job_id"] == "123"
    assert job["state"].value == "RUNNING"
    assert job["elapsed"] == 3723
    assert job["time_limit"] == 86400
    assert job["gpus"] == 2
    assert job["gpu_type"] == "a100"
    assert job["workdir"] == "/scratch/a"


def test_parse_squeue_pending_reason():
    line = "124|md|r.patel|gpu|PENDING|0:00|1:00:00|2|64|128G|gpu:4|Priority|2024-01-01T10:00:00|/home/r"
    job = parse_squeue(line)[0]
    assert job["state"].value == "PENDING"
    assert job["reason"] == "Priority"


def test_parse_sinfo_row():
    node = parse_sinfo("gpu01|gpu*|mixed|64|515000|gpu:a100:4|200000")[0]
    assert node["name"] == "gpu01"
    assert node["partition"] == "gpu"
    assert node["gpus"] == 4
    assert node["free_mem_mb"] == 200000


def test_parse_sacct_rows():
    text = (
        "200|md-run|a.novak|gpu|COMPLETED|01:00:00|02:00:00|2|64|0:0|"
        "2024-01-01T10:00:00|2024-01-01T11:00:00\n"
        "200.batch|batch|a.novak|gpu|COMPLETED|01:00:00|02:00:00|2|64|0:0|"
        "2024-01-01T10:00:00|2024-01-01T11:00:00\n"
    )
    jobs = parse_sacct(text, since=0)
    assert len(jobs) == 1
    assert jobs[0]["job_id"] == "200"
    assert jobs[0]["state"].value == "COMPLETED"
    assert jobs[0]["exit_code"] == 0
