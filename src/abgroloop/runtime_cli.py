#!/usr/bin/env python3
"""Configuration-only CLI bridge for the private modular AbGROLoop runner.

This file deliberately contains no machine paths, model paths, credentials, or
upload code.  The reviewed WSL runner is supplied explicitly with ``--runner``
or ``ABGROLOOP_PRIVATE_CLOSED_LOOP_RUNNER``.  It is an integration bridge for a
private runtime, not a public-release gate override.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any


OUTPUT_RE = re.compile(r"\[AbGROLoop\] private output:\s*(\S+)")
REPORT_RE = re.compile(r"\[AbGROLoop\] final report:\s*(\S+)")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def regular_file(value: str | Path, label: str) -> Path:
    raw_path = Path(value).expanduser()
    if raw_path.is_symlink() or not raw_path.is_file():
        raise SystemExit(f"{label} must be an existing regular file: {raw_path}")
    return raw_path.resolve()


def new_json(path: Path, payload: dict[str, Any]) -> None:
    path = path.expanduser().resolve()
    if path.exists() or path.is_symlink():
        raise SystemExit(f"refusing to overwrite existing report: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists() or temporary.is_symlink():
        raise SystemExit(f"refusing to overwrite temporary report: {temporary}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Invoke an explicitly supplied private AbGROLoop modular runner."
    )
    result.add_argument(
        "--runner",
        type=Path,
        default=os.environ.get("ABGROLOOP_PRIVATE_CLOSED_LOOP_RUNNER"),
        help="reviewed WSL runner; may also be set with ABGROLOOP_PRIVATE_CLOSED_LOOP_RUNNER",
    )
    result.add_argument(
        "--mode",
        choices=("generate", "generate_rank", "full_loop", "rank_existing", "optimize_existing"),
        default="full_loop",
    )
    source = result.add_mutually_exclusive_group(required=True)
    source.add_argument("--sequence-file", type=Path)
    source.add_argument("--records-file", type=Path)
    source.add_argument(
        "--technical-fixture",
        action="store_true",
        help="run the synthetic software-only fixture (not a biological result)",
    )
    result.add_argument("--iterations", type=int, default=3)
    result.add_argument("--optimize-percent", type=int, default=50)
    result.add_argument("--final-top-percent", type=int, default=50)
    result.add_argument("--persistent-top-percent", type=int, default=50)
    result.add_argument(
        "--retention-rule",
        choices=("final_round", "persistent", "both", "either"),
        default="persistent",
    )
    result.add_argument("--final-top-k", type=int, default=0)
    result.add_argument("--max-initial-candidates", type=int)
    result.add_argument("--ranking-batch-size", type=int, default=64)
    result.add_argument("--output-dir", type=Path)
    result.add_argument(
        "--report",
        type=Path,
        help="optional new JSON bridge report; never overwrites an existing file",
    )
    return result


def validate_integer(value: int, name: str, minimum: int, maximum: int | None = None) -> None:
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"{minimum}..{maximum}" if maximum is not None else f">={minimum}"
        raise SystemExit(f"{name} must be {bound}")


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if os.environ.get("ABGROLOOP_ALLOW_PRIVATE_CLOSED_LOOP") != "1":
        raise SystemExit(
            "set ABGROLOOP_ALLOW_PRIVATE_CLOSED_LOOP=1 to authorize private inference"
        )
    if args.runner is None:
        raise SystemExit(
            "provide --runner or ABGROLOOP_PRIVATE_CLOSED_LOOP_RUNNER; no runner path is embedded"
        )
    runner = regular_file(args.runner, "private closed-loop runner")
    if args.sequence_file is not None:
        sequence_file = regular_file(args.sequence_file, "sequence file")
    else:
        sequence_file = None
    if args.records_file is not None:
        records_file = regular_file(args.records_file, "records file")
    else:
        records_file = None
    generation_modes = {"generate", "generate_rank", "full_loop"}
    record_modes = {"rank_existing", "optimize_existing"}
    if args.mode in generation_modes and records_file is not None:
        raise SystemExit(f"{args.mode} requires --sequence-file or --technical-fixture")
    if args.mode in generation_modes and sequence_file is None and not args.technical_fixture:
        raise SystemExit(f"{args.mode} requires --sequence-file or --technical-fixture")
    if args.mode in record_modes and records_file is None:
        raise SystemExit(f"{args.mode} requires --records-file")
    if args.mode in record_modes and (sequence_file is not None or args.technical_fixture):
        raise SystemExit(f"{args.mode} accepts --records-file only")
    validate_integer(args.iterations, "--iterations", 1)
    validate_integer(args.optimize_percent, "--optimize-percent", 1, 100)
    validate_integer(args.final_top_percent, "--final-top-percent", 1, 100)
    validate_integer(args.persistent_top_percent, "--persistent-top-percent", 1, 100)
    validate_integer(args.final_top_k, "--final-top-k", 0)
    validate_integer(args.ranking_batch_size, "--ranking-batch-size", 1)
    max_initial_candidates = (
        8 if args.mode in generation_modes else 0
    ) if args.max_initial_candidates is None else args.max_initial_candidates
    if args.mode in record_modes and max_initial_candidates != 0:
        raise SystemExit("user-record modes require --max-initial-candidates 0")
    if max_initial_candidates != 0:
        validate_integer(
            max_initial_candidates,
            "--max-initial-candidates",
            1 if args.mode == "generate" else 2,
            100,
        )

    command = ["bash", str(runner), "--mode", args.mode]
    if sequence_file is not None:
        command.extend(["--sequence-file", str(sequence_file)])
    elif records_file is not None:
        command.extend(["--records-file", str(records_file)])
    else:
        command.append("--technical-fixture")
    command.extend(
        [
            "--iterations",
            str(args.iterations),
            "--optimize-percent",
            str(args.optimize_percent),
            "--final-top-percent",
            str(args.final_top_percent),
            "--persistent-top-percent",
            str(args.persistent_top_percent),
            "--retention-rule",
            args.retention_rule,
            "--final-top-k",
            str(args.final_top_k),
            "--max-initial-candidates",
            str(max_initial_candidates),
            "--ranking-batch-size",
            str(args.ranking_batch_size),
        ]
    )
    if args.output_dir is not None:
        output_dir = args.output_dir.expanduser().resolve()
        if output_dir.exists() or output_dir.is_symlink():
            raise SystemExit(f"--output-dir must not already exist: {output_dir}")
        command.extend(["--output-dir", str(output_dir)])
    else:
        output_dir = None
    environment = os.environ.copy()
    # The bridge is private/offline by construction.  The runner still performs
    # its own model/checkpoint hash checks and explicit authorization checks.
    environment["ABGROLOOP_ALLOW_PRIVATE_CLOSED_LOOP"] = "1"
    environment["ABGROLOOP_ALLOW_NETWORK_INSTALL"] = "0"
    environment["HF_HUB_OFFLINE"] = "1"
    environment["TRANSFORMERS_OFFLINE"] = "1"

    observed_output: str | None = None
    observed_report: str | None = None
    print(f"[AbGROLoop bridge] starting private mode: {args.mode}", flush=True)
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=environment,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="")
        match = OUTPUT_RE.search(line)
        if match:
            observed_output = match.group(1)
        match = REPORT_RE.search(line)
        if match:
            observed_report = match.group(1)
    return_code = process.wait()
    payload: dict[str, Any] = {
        "schema": "abgroloop.private_cli_bridge.v1",
        "status": "PASS_PRIVATE_EXECUTION" if return_code == 0 else "FAILED",
        "mode": args.mode,
        "runner": str(runner),
        "runner_sha256": sha256_file(runner),
        "sequence_file": None if sequence_file is None else str(sequence_file),
        "records_file": None if records_file is None else str(records_file),
        "technical_fixture": bool(args.technical_fixture),
        "iterations": args.iterations,
        "optimize_percent": args.optimize_percent,
        "final_top_percent": args.final_top_percent,
        "persistent_top_percent": args.persistent_top_percent,
        "retention_rule": args.retention_rule,
        "final_top_k": args.final_top_k,
        "max_initial_candidates": max_initial_candidates,
        "ranking_batch_size": args.ranking_batch_size,
        "requested_output_dir": None if output_dir is None else str(output_dir),
        "output_dir": observed_output,
        "summary_report": observed_report,
        "upload_performed": False,
        "network_install_performed": False,
        "public_release_allowed": False,
        "runner_returncode": return_code,
    }
    if args.report is not None:
        new_json(args.report, payload)
        print(f"[AbGROLoop bridge] bridge report: {Path(args.report).expanduser().resolve()}")
    if return_code != 0:
        print("[AbGROLoop bridge] private runner failed; output was retained", file=sys.stderr)
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
