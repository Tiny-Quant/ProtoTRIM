"""ProtoTRIM2 command-line interface.

Every command uses the canonical runner, reporting and audit modules:

* ``train``: trains, then writes the complete reporting set and manifests.
* ``report``: regenerates reporting from an existing checkpoint (no training).
  Parity with the stored records is required before anything is installed.
* ``audit``: verifies the artifact contract of one run.
* ``aggregate``: audits and summarizes several runs.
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


def _report(args: argparse.Namespace) -> int:
    from .reporting.regenerate import report_run

    result = report_run(args.run, install=not args.no_install)
    summary = {
        "output": result["output"],
        "passed": result["passed"],
        "installed": result["installed"],
        "history": result.get("history", []),
        "records": result["records"],
        "prediction_metrics_identical": result["prediction_metrics"]["identical"],
    }
    print(json.dumps(summary, indent=2, default=str))
    return 0 if result["passed"] else 2


def _audit(args: argparse.Namespace) -> int:
    from .reporting.audit import audit_run

    result = audit_run(args.run)
    print(json.dumps(result, indent=2, default=str))
    return 0 if result["passed"] else 2


def _aggregate(args: argparse.Namespace) -> int:
    from .reporting.aggregate import aggregate

    payload = aggregate(args.runs, args.out)
    failed = sum(len(block["failed_audit"]) for block in payload["datasets"].values())
    print(json.dumps({"out": args.out,
                      "datasets": {name: len(block["runs"])
                                   for name, block in payload["datasets"].items()},
                      "failed_audit": failed}, indent=2))
    return 0 if failed == 0 else 2


def _diagnose_logits(args: argparse.Namespace) -> int:
    from .diagnostics.rationale_logits import analyze_run, oracle_checks

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": "prototrim2.diagnostics.logits.v1",
               "partition": args.partition,
               "oracle_checks": oracle_checks(), "runs": []}
    for run in args.run:
        result = analyze_run(run, partition=args.partition)
        payload["runs"].append(result)
    target = out / f"rationale_logits_{args.partition}.json"
    target.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"out": str(target), "runs": len(payload["runs"])}, indent=2))
    return 0


def _diagnose_mutag_followup(args: argparse.Namespace) -> int:
    from .diagnostics.mutag_followup import followup_run

    summaries = []
    for run in args.run:
        name = Path(run).name
        result = followup_run(run, Path(args.out) / name)
        summaries.append({
            "run": name,
            "c_minus_1_original": result["nondegeneracy_original"]["c_minus_1_satisfied"],
            "c_minus_1_relaxed": result["nondegeneracy_relaxed"]["c_minus_1_satisfied"],
        })
    print(json.dumps(summaries, indent=2))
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

    report_parser = subparsers.add_parser(
        "report", help="Regenerate reporting from a completed run's checkpoint (no training)"
    )
    report_parser.add_argument("--run", required=True, help="Completed run directory")
    report_parser.add_argument(
        "--no-install",
        action="store_true",
        help="Stage the regenerated reporting only; do not replace the run's reporting files",
    )

    audit_parser = subparsers.add_parser("audit", help="Verify one run's artifact contract")
    audit_parser.add_argument("--run", required=True, help="Run directory")

    aggregate_parser = subparsers.add_parser(
        "aggregate", help="Audit and summarize several runs across seeds"
    )
    aggregate_parser.add_argument("--runs", nargs="+", required=True, help="Run directories")
    aggregate_parser.add_argument("--out", required=True, help="Output directory")

    diagnose_parser = subparsers.add_parser(
        "diagnose", help="Evaluation-only diagnostics on completed runs (never writes into runs)"
    )
    diagnose_sub = diagnose_parser.add_subparsers(dest="diagnose_command")
    logits_parser = diagnose_sub.add_parser(
        "logits", help="Raw-logit and probability rationale diagnostics for truth-bearing runs"
    )
    logits_parser.add_argument("--run", required=True, nargs="+", help="Completed run directories")
    logits_parser.add_argument("--out", required=True, help="Diagnostics output directory")
    logits_parser.add_argument(
        "--partition", default="test", choices=("validation", "test"),
        help="Evaluation partition (use validation for development decisions)",
    )

    sweep_parser = subparsers.add_parser(
        "sweep", help="Manifest-driven, resumable experiment sweeps (validation-only summaries)"
    )
    sweep_sub = sweep_parser.add_subparsers(dest="sweep_command")
    for name, help_text in (
        ("plan", "Freeze the manifest and materialize trial configurations (no training)"),
        ("run", "Train and audit every pending trial (resumable)"),
        ("diagnose", "Validation-partition rationale diagnostics for completed trials"),
        ("summarize", "Validation-only per-trial summary (JSON and Markdown)"),
    ):
        sub = sweep_sub.add_parser(name, help=help_text)
        sub.add_argument("--manifest", required=True, help="Sweep manifest YAML")
        if name == "run":
            sub.add_argument("--concurrency", type=int, default=2)

    followup_parser = diagnose_sub.add_parser(
        "mutag-followup",
        help="Validation-partition MUTAG rationale follow-up (thresholds, slots, proxy, figures)",
    )
    followup_parser.add_argument(
        "--run", required=True, nargs="+", help="Completed run directories"
    )
    followup_parser.add_argument(
        "--out", required=True, help="Output directory (one subfolder per run)"
    )

    args = parser.parse_args(argv)
    if args.command == "sweep":
        from . import sweep as sweeps

        if args.sweep_command == "plan":
            record = sweeps.plan(args.manifest)
            summary = {"trials": len(record["trials"]),
                       "manifest_sha256": record["manifest_sha256"]}
            print(json.dumps(summary, indent=2))
            return 0
        if args.sweep_command == "run":
            results = sweeps.run(args.manifest, concurrency=args.concurrency)
            print(json.dumps(results, indent=2, default=str))
            return 0 if all(r.get("status") == "complete" for r in results) else 2
        if args.sweep_command == "diagnose":
            print(json.dumps(sweeps.diagnose(args.manifest), indent=2))
            return 0
        if args.sweep_command == "summarize":
            summary = sweeps.summarize(args.manifest)
            print(json.dumps({"trials": len(summary["trials"])}, indent=2))
            return 0
        sweep_parser.print_help()
        return 1
    if args.command == "diagnose":
        if getattr(args, "diagnose_command", None) == "logits":
            return _diagnose_logits(args)
        if getattr(args, "diagnose_command", None) == "mutag-followup":
            return _diagnose_mutag_followup(args)
        diagnose_parser.print_help()
        return 1
    if args.command in ("run", "train"):
        if args.cpu_threads is not None and args.cpu_threads < 1:
            parser.error("--cpu-threads must be >= 1")
        return _train(args)
    if args.command == "report":
        return _report(args)
    if args.command == "audit":
        return _audit(args)
    if args.command == "aggregate":
        return _aggregate(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
