"""Command line entry point: ``hpcmon serve``."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from .api import create_app
from .config import Config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="hpcmon", description="Real-time HPC job monitor"
    )
    parser.add_argument("command", nargs="?", default="serve", choices=["serve"])
    parser.add_argument("--host", help="bind address (default 0.0.0.0)")
    parser.add_argument("--port", type=int, help="HTTP port (default 12000)")
    parser.add_argument(
        "--source",
        choices=["simulated", "slurm"],
        help="cluster data source (default simulated)",
    )
    parser.add_argument("--seed", type=int, help="RNG seed for the simulator")
    parser.add_argument("--data-dir", type=Path, help="runtime data directory")
    parser.add_argument("--tick", type=float, help="refresh interval in seconds")
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)

    config = Config.from_env()
    if args.host:
        config.host = args.host
    if args.port:
        config.port = args.port
    if args.source:
        config.source = args.source
    if args.seed is not None:
        config.seed = args.seed
    if args.data_dir:
        config.data_dir = args.data_dir
    if args.tick:
        config.tick = max(0.25, args.tick)

    uvicorn.run(
        create_app(config),
        host=config.host,
        port=config.port,
        log_level=args.log_level,
        access_log=False,
    )


if __name__ == "__main__":
    main()
