# ORBIT — HPC job monitor

Real-time dashboard for HPC simulation clusters: live job queue, CPU / memory /
GPU telemetry, and an automatic log parser that turns raw solver output into
structured metrics and alerts.

![stack](https://img.shields.io/badge/python-3.11%2B-5eead4) ![stack](https://img.shields.io/badge/fastapi-websocket-a78bfa)

```
┌──────────────┐   tick    ┌──────────────┐   websocket   ┌──────────────┐
│ collector    │ ────────▶ │ SQLite store │ ◀── REST ───▶ │ dashboard    │
│ sim / slurm  │           │ jobs, events │               │ vanilla JS   │
│ log tailer   │ ────────▶ │ samples      │ ◀── WS ─────▶ │ SVG charts   │
└──────────────┘           └──────────────┘               └──────────────┘
```

## What it does

- **Queue monitoring** — running / pending jobs with resources, walltime,
  placement, progress and per-job load sparklines.
- **Memory and GPU consumption** — cluster time series, per-node strip, and a
  GPU fleet view with per-device utilisation, VRAM and temperature.
- **Automatic log parsing** — tails each job's log file, detects the solver
  format (LAMMPS, GROMACS, VASP or generic), extracts step/energy/performance
  metrics, flags warnings and fatal errors, and streams new lines to the UI.
- **Live everywhere** — one WebSocket snapshot per tick plus per-job log
  subscriptions; the dashboard reconnects automatically.
- **History** — SQLite persistence for jobs, events and downsampled metric
  samples, so the queue and charts survive restarts.

## Quick start

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e .
.venv/bin/hpcmon serve --port 12000
```

Open <http://localhost:12000>. No scheduler or GPU required: the default
`simulated` source runs a realistic 18-node cluster (GPU, CPU, bigmem, debug
partitions), schedules jobs, writes real log files to `runtime/logs/`, and
streams everything through the same code path used for a live cluster.

Useful flags:

```bash
hpcmon serve --port 8000 --seed 7 --tick 1.0     # reproducible demo, faster tick
HPC_MONITOR_SOURCE=slurm hpcmon serve            # read a live Slurm cluster
```

## Dashboard

| Area | Content |
| --- | --- |
| KPI row | running/queued jobs, queue wait p50, CPU, memory, GPU utilisation, power draw |
| Cluster load | SVG area chart (CPU / memory / GPU) with hover inspection and per-node strip |
| GPU fleet | per-device utilisation chips with VRAM and temperature, hotspot summary |
| Job queue | filter, search, sort, progress, elapsed vs walltime, placement, click for details |
| Event stream | parsed warnings/errors plus scheduler transitions, filterable |
| Job drawer | resource gauges, parsed metrics, resource history, live log tail with follow mode |
| New job | submit a simulated job with partition-aware limits |

Keyboard: `/` search, `n` new job, `p` pause stream, `Esc` close drawer/modal.

## Log parsers

Parsers are stateless and incremental: the collector keeps a byte offset per
log file, reads only complete appended lines, and merges metrics between ticks.

| Format | Detection | Extracted metrics |
| --- | --- | --- |
| LAMMPS | banner, `Step Temp ...` header, `Loop time of` | step, temp, e_pair, toteng, press, loop time |
| GROMACS | `GROMACS version`, `Step Time`, `Performance:` | step, time, ns/day, checkpoint step |
| VASP | `vasp.x`, `POSCAR`, `free energy TOTEN` | TOTEN, ionic step, convergence |
| generic | fallback | `step x/y`, percentages, `key=value` pairs |

Severity classification catches `ERROR`/`FATAL`/`WARNING` lines while ignoring
benign phrases such as `0 errors` or VASP's `error estimate`.

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/overview` | full snapshot (KPIs, series, nodes, jobs, events, parser stats) |
| `GET` | `/api/jobs?state=RUNNING,PENDING&q=md` | live jobs |
| `GET` | `/api/jobs/{id}` | job detail, parsed metrics, log tail, samples, events |
| `GET` | `/api/jobs/{id}/log?after_seq=120` | incremental log lines |
| `POST` | `/api/jobs` | submit a simulated job |
| `POST` | `/api/jobs/{id}/cancel` | cancel a simulated job |
| `GET` | `/api/events?severity=error` | recent parsed/scheduler events |
| `GET` | `/api/history/cluster?minutes=60` | persisted cluster samples |
| `WS` | `/ws` | snapshots every tick + `subscribe`/`unsubscribe` log channels |

WebSocket client messages:

```json
{"type": "subscribe", "job_id": "4120007", "after_seq": 120}
{"type": "unsubscribe", "job_id": "4120007"}
{"type": "ping"}
```

## Live Slurm mode

```bash
HPC_MONITOR_SOURCE=slurm hpcmon serve
```

The adapter reads `sinfo -N`, `squeue` and `sacct` (last two hours), tails
`slurm-<jobid>.out` from each job's work directory, and keeps the same REST/WS
contract. It is read-only by default:

- job submission from the UI is disabled;
- `POST /api/jobs/{id}/cancel` returns 403 unless `HPC_MONITOR_ALLOW_CONTROL=1`
  is set, in which case it runs `scancel`.

GPU utilisation is only available in simulated mode out of the box; on a real
cluster wire it from DCGM or the node exporter into the same fields.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `HPC_MONITOR_SOURCE` | `simulated` | `simulated` or `slurm` |
| `HPC_MONITOR_HOST` / `HPC_MONITOR_PORT` | `0.0.0.0` / `12000` | bind address |
| `HPC_MONITOR_TICK` | `1.5` | seconds between snapshots |
| `HPC_MONITOR_SEED` | random | simulator RNG seed |
| `HPC_MONITOR_DATA` | `runtime` | SQLite DB and log directory |
| `HPC_MONITOR_CLUSTER` | `orbit-a100` | cluster label in the UI |
| `HPC_MONITOR_RETENTION_HOURS` | `24` | history retention |
| `HPC_MONITOR_ALLOW_CONTROL` | unset | allow `scancel` in Slurm mode |

## Tests

```bash
.venv/bin/python -m pytest
```

Coverage includes format detection and metric extraction for all four parsers,
severity classification, incremental tailing with partial lines, simulator
lifecycle/resource accounting, SQLite queries, and the REST/WebSocket API.

## Layout

```
src/hpcmon/
  api.py          FastAPI app, snapshot builder, REST + WS
  collectors.py   simulated cluster, scheduler, log generation/tailing
  slurm.py        live Slurm adapter and output parsers
  parsers.py      incremental log parsers and detection
  store.py        SQLite persistence
  hub.py          WebSocket fan-out and subscriptions
  static/         dashboard (index.html, styles.css, app.js)
tests/            parser, simulator, store and API tests
```
