# AGENTS.md — hpcmon

Real-time HPC job monitor: FastAPI backend, SQLite history, vanilla JS dashboard.
No frontend build step and no external CDN assets.

## Commands

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e .
.venv/bin/hpcmon serve --port 12000 --seed 11 --tick 1.2
.venv/bin/python -m pytest
```

The editable install is required for `hpcmon` imports and the console script.
The server binds `0.0.0.0:12000` by default; runtime data (SQLite + job logs)
goes to `runtime/` (`HPC_MONITOR_DATA` overrides).

## Layout

- `src/hpcmon/collectors.py` — `SimulatedCollector`: nodes, scheduler,
  job lifecycle, real log files in `runtime/logs/`, per-job `LogTail`.
- `src/hpcmon/slurm.py` — read-only Slurm adapter (`sinfo`, `squeue`, `sacct`,
  `slurm-<id>.out` tailing) plus pure parsing helpers used by tests.
- `src/hpcmon/parsers.py` — stateless incremental parsers (LAMMPS, GROMACS,
  VASP, generic), severity classification, `read_new_lines`.
- `src/hpcmon/store.py` — SQLite (WAL, one lock), jobs/events/samples.
- `src/hpcmon/api.py` — snapshot builder, REST, WebSocket loop; `hub.py` fans
  out snapshots and per-job log deltas.
- `src/hpcmon/static/` — dashboard; `app.js` re-renders from the snapshot.

## Conventions and gotchas

- All timestamps are epoch seconds; durations are seconds.
- Snapshot payload shape is the UI contract: `kpis`, `series`, `nodes`,
  `partitions`, `jobs`, `events`, `parsers`. Update `static/app.js` together
  with `build_snapshot`.
- Parsers must stay stateless and tolerate chunks that start mid-file; the
  collector supplies `total_steps` as a progress hint.
- The simulated collector writes real log files; tests assert parsed metrics
  come from those files, not from in-memory strings.
- GPU utilisation is fleet-wide in simulated mode (`sum(device util)/devices`);
  Slurm mode leaves it at 0 unless a DCGM feed is wired in.
- Job submission is simulated-only; `scancel` requires
  `HPC_MONITOR_ALLOW_CONTROL=1`.
- API tests rely on the app lifespan loop; wait for a non-empty `kpis` before
  asserting on metrics.
- Static assets are served from disk, so UI edits only need a browser reload;
  Python edits need a server restart.
