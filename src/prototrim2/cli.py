"""ProtoTRIM2 command-line interface.

``run`` (alias ``train``) is the single atomic experiment command: it trains,
evaluates, writes the complete reporting set, and finalizes the run directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .runner import run_and_save


def _train(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    split = None
    if args.split is not None:
        split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    final_dir = run_and_save(
        config,
        split=split,
        progress=False if args.no_progress else None,
        cpu_threads=args.cpu_threads,
    )
    print(f"Run complete: {final_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="prototrim2")
    subparsers = parser.add_subparsers(dest="command")

    train_parser = subparsers.add_parser(
        "run", aliases=["train"], help="Run one atomic experiment (train, evaluate, and report)"
    )
    train_parser.add_argument("--config", required=True, help="Path to YAML config")
    train_parser.add_argument(
        "--split", default=None, help="Optional JSON file with train_ids/test_ids"
    )
    train_parser.add_argument(
        "--no-progress", action="store_true", help="Disable runtime progress displays"
    )
    train_parser.add_argument(
        "--cpu-threads",
        type=int,
        default=None,
        help="Optional PyTorch CPU intra-op thread count (runtime only)",
    )

    args = parser.parse_args(argv)
    if args.command in ("run", "train"):
        if args.cpu_threads is not None and args.cpu_threads < 1:
            parser.error("--cpu-threads must be >= 1")
        return _train(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
