#!/usr/bin/env python3
"""Run the one-time GPU closed-loop smoke before sealing release readiness.

This maintainer entry point breaks the unavoidable bootstrap cycle safely: it
verifies the final release-ready model lock and every locked model/base file,
but it does not require the readiness document that this smoke will later
allow ``attest_abgroloop_release.py`` to create.  The installed public
``abgroloop run`` command remains fail-closed and always requires readiness.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Callable, Mapping, Sequence

from abgroloop.cli import (
    READINESS_RELATIVE_PATH,
    build_runtime_resources,
    read_single_fasta,
    resolve_for_release_smoke,
)
from abgroloop.artifacts import ArtifactError


HEX40 = re.compile(r"^[0-9a-f]{40}$")
COMPONENTS = ("selabgen", "acrrank", "abranklift")


class ReleaseSmokeError(RuntimeError):
    pass


def git_revision(source_root: str | Path) -> str:
    source = Path(source_root).expanduser()
    if source.is_symlink() or not source.is_dir():
        raise ReleaseSmokeError("source root must be an ordinary Git working tree")
    try:
        result = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ReleaseSmokeError("cannot resolve the source Git revision") from error
    revision = result.stdout.strip().lower()
    if not HEX40.fullmatch(revision):
        raise ReleaseSmokeError("source Git revision is not immutable")
    return revision


def verify_gpu_runtime(lock: Mapping[str, Any]) -> dict[str, str]:
    required = lock.get("runtime_versions")
    if not isinstance(required, Mapping) or any(
        not isinstance(required.get(key), str) or not required[key]
        for key in ("python", "torch", "cuda")
    ):
        raise ReleaseSmokeError("model lock lacks exact Python, PyTorch, or CUDA versions")
    try:
        import torch
    except ImportError as error:
        raise ReleaseSmokeError("PyTorch is required for the release smoke") from error
    if not torch.cuda.is_available():
        raise ReleaseSmokeError("CUDA is unavailable for the release smoke")
    if not torch.cuda.is_bf16_supported():
        raise ReleaseSmokeError("the release-smoke GPU does not support BF16")
    observed = {
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "gpu": str(torch.cuda.get_device_name(0)),
    }
    for key in ("python", "torch", "cuda"):
        if observed[key] != required[key]:
            raise ReleaseSmokeError(
                f"release-smoke runtime differs for {key}: "
                f"{observed[key]} != {required[key]}"
            )
    if not observed["gpu"]:
        raise ReleaseSmokeError("release-smoke GPU identity is empty")
    return observed


def validate_full_loop_summary(summary: Mapping[str, Any]) -> None:
    # Import after CUBLAS_WORKSPACE_CONFIG has been fixed by the caller.
    from abgroloop.pipeline import PUBLISHED_PROFILE

    if summary.get("schema") != "abgroloop.closed-loop.v1" or summary.get("status") != "PASS":
        raise ReleaseSmokeError("full-loop smoke did not return a PASS summary")
    if summary.get("profile") != asdict(PUBLISHED_PROFILE):
        raise ReleaseSmokeError("full-loop smoke used a non-publication profile")
    components = summary.get("components")
    if not isinstance(components, Mapping) or set(components) != set(COMPONENTS):
        raise ReleaseSmokeError("full-loop smoke did not execute exactly three components")
    for component in COMPONENTS:
        value = components[component]
        if not isinstance(value, Mapping) or value.get("weighted_inference") is not True:
            raise ReleaseSmokeError(f"full-loop smoke lacks weighted inference: {component}")
    semantics = summary.get("semantics")
    if (
        not isinstance(semantics, Mapping)
        or semantics.get("affinity_measured") is not False
        or semantics.get("clinical_evidence") is not False
    ):
        raise ReleaseSmokeError("full-loop smoke has invalid scientific semantics")


def run_release_smoke(
    *,
    source_root: str | Path,
    artifact_root: str | Path,
    sequence_file: str | Path,
    output: str | Path,
    observed_source_revision: str | None = None,
    runtime_checker: Callable[[Mapping[str, Any]], Mapping[str, str]] = verify_gpu_runtime,
    runner: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    artifact = Path(artifact_root).expanduser().resolve(strict=True)
    readiness_path = artifact / READINESS_RELATIVE_PATH
    if readiness_path.exists() or readiness_path.is_symlink():
        raise ReleaseSmokeError(
            "release readiness already exists; use the sealed public abgroloop run command"
        )
    destination = Path(output).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"output directory already exists: {destination}")

    # cuBLAS reads this setting when CUDA is initialized.  Set it before the
    # runtime check imports torch and before weighted model modules are loaded.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    release = resolve_for_release_smoke(artifact)
    revision = (observed_source_revision or git_revision(source_root)).lower()
    if not HEX40.fullmatch(revision) or revision != release.lock.get("source_revision"):
        raise ReleaseSmokeError("checked-out source revision differs from the model lock")
    runtime_checker(release.lock)
    antigen = read_single_fasta(sequence_file)
    resources = build_runtime_resources(release)
    if runner is None:
        from abgroloop.pipeline import run_full_loop

        runner = run_full_loop
    summary = runner(
        antigen,
        destination,
        selabgen_resources=resources["selabgen"],
        acrrank_resources=resources["acrrank"],
        abranklift_weight=resources["abranklift_weight"],
        abranklift_sha256=resources["abranklift_sha256"],
    )
    validate_full_loop_summary(summary)
    summary_path = destination / "AbGROLoop_summary.json"
    if summary_path.is_symlink() or not summary_path.is_file():
        raise ReleaseSmokeError("full-loop runner did not write AbGROLoop_summary.json")
    try:
        persisted = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ReleaseSmokeError("persisted full-loop summary is invalid") from error
    if persisted != summary:
        raise ReleaseSmokeError("persisted full-loop summary differs from the returned evidence")
    return dict(summary)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--sequence-file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_release_smoke(
            source_root=args.source_root,
            artifact_root=args.artifact_root,
            sequence_file=args.sequence_file,
            output=args.output,
        )
    except (
        ArtifactError,
        FileNotFoundError,
        OSError,
        ReleaseSmokeError,
        RuntimeError,
        ValueError,
    ) as error:
        print(f"AbGROLoop release smoke failed: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
