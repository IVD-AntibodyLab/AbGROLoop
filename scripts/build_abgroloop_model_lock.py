#!/usr/bin/env python3
"""Build the immutable AbGROLoop model lock from reviewed release evidence."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from typing import Any, Mapping, Sequence


BASE_SCHEMA = "abgroloop.base-dependencies.audit.v1"
WEIGHT_SCHEMA = "abgroloop.weight-repack.v1"
LOCK_SCHEMA = "abgroloop.models.lock.v1"
COMPONENTS = ("selabgen", "acrrank", "abranklift")
BASE_DEPENDENCIES = (
    "mage",
    "progen2",
    "esmc-600m-2024-12",
    "palm-roformer-heavy",
    "palm-roformer-light",
)
WEIGHT_NAMES = {
    "selabgen": "AbGROLoop_SelAbGen_adapter.pt",
    "acrrank": "AbGROLoop_ACRRank_ranker.pt",
    "abranklift": "AbGROLoop_AbRankLift_policy.pt",
}
HF_REPOSITORIES = {
    "selabgen": "IVD-AntibodyLab/selabgen",
    "acrrank": "IVD-AntibodyLab/acrrank",
    "abranklift": "IVD-AntibodyLab/abranklift",
}
RUNTIME_VERSIONS = {
    "python": "3.10.13",
    "cuda": "12.8",
    "torch": "2.10.0+cu128",
    "torchvision": "0.25.0+cu128",
    "setuptools": "80.9.0",
    "wheel": "0.48.0",
    "packaging": "24.2",
    "pandas": "2.3.3",
    "scikit-learn": "1.7.2",
    "transformers": "4.48.1",
    "tokenizers": "0.21.4",
    "numpy": "2.2.6",
    "esm": "3.2.1.post1",
    "httpx": "0.28.1",
    "abnumber": "0.4.4",
    "anarcii": "2.0.5",
    "biopython": "1.88",
    "biotite": "1.2.0",
    "einops": "0.8.2",
    "lightning": "2.6.6",
}
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
UNSAFE_PUBLIC_TEXT = (
    re.compile(r"(?i)(^|[^A-Za-z0-9_])\x2f(?:home|mnt\x2f[a-z])(?:\x2f|$)"),
    re.compile(r"(?i)(^|[^A-Za-z0-9_])[A-Z]:[\\/]"),
    re.compile(r"(?i)-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"(?i)\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"(?i)\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"(?i)\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
)


class LockBuildError(RuntimeError):
    pass


def _read_json(path: str | Path, label: str) -> dict[str, Any]:
    source = Path(path).expanduser()
    if source.is_symlink() or not source.is_file():
        raise LockBuildError(f"{label} must be an ordinary JSON file")
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise LockBuildError(f"cannot read {label}: {error}") from error
    if not isinstance(value, dict):
        raise LockBuildError(f"{label} must contain a JSON object")
    return value


def _revision(value: str, label: str) -> str:
    normalized = str(value).lower()
    if not HEX40.fullmatch(normalized):
        raise LockBuildError(f"{label} must be an immutable 40-character revision")
    return normalized


def _public_json_copy(value: Any, label: str) -> Any:
    """Return a JSON-native copy after excluding machine-local or secret text."""
    try:
        serialized = json.dumps(
            value, ensure_ascii=False, allow_nan=False, sort_keys=True
        )
    except (TypeError, ValueError) as error:
        raise LockBuildError(f"{label} is not portable JSON") from error
    if any(pattern.search(serialized) for pattern in UNSAFE_PUBLIC_TEXT):
        raise LockBuildError(f"{label} contains a local path or secret")
    return json.loads(serialized)


def _safe_file_pin(raw: Mapping[str, Any], label: str) -> dict[str, Any]:
    relative = raw.get("path", raw.get("file"))
    size = raw.get("bytes", raw.get("size"))
    digest = str(raw.get("sha256", "")).lower()
    if (
        not isinstance(relative, str)
        or not relative
        or "\\" in relative
        or ":" in relative
        or relative.startswith("~")
        or "\x00" in relative
    ):
        raise LockBuildError(f"{label} has no portable file path")
    path = PurePosixPath(relative)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise LockBuildError(f"{label} contains an unsafe path")
    if type(size) is not int or size < 0 or not HEX64.fullmatch(digest):
        raise LockBuildError(f"{label} has an invalid size or SHA-256")
    return {"path": path.as_posix(), "size": size, "sha256": digest}


def _validated_weight_outputs(report: Mapping[str, Any]) -> dict[str, Any]:
    if (
        report.get("schema") != WEIGHT_SCHEMA
        or report.get("status") != "PASS"
        or report.get("source_tensor_values_modified") is not False
        or report.get("metadata_policy") != "inference-only allowlist"
    ):
        raise LockBuildError("weight repack report is not a passing inference-only report")
    outputs = report.get("outputs")
    if not isinstance(outputs, Mapping) or set(outputs) != set(COMPONENTS):
        raise LockBuildError("weight repack report does not contain exactly three components")
    result: dict[str, Any] = {}
    for component in COMPONENTS:
        raw = outputs[component]
        if not isinstance(raw, Mapping) or raw.get("file") != WEIGHT_NAMES[component]:
            raise LockBuildError(f"{component} has a non-canonical released filename")
        evidence = raw.get("tensor_equivalence")
        if not isinstance(evidence, Mapping) or any(
            evidence.get(field) is not True
            for field in ("key_set_equal", "shape_dtype_equal", "all_tensors_torch_equal")
        ):
            raise LockBuildError(f"{component} lacks exact tensor-equivalence evidence")
        result[component] = {
            "file": raw["file"],
            "bytes": raw.get("bytes"),
            "sha256": raw.get("sha256"),
        }
        _safe_file_pin(result[component], f"weight report {component}")
    return result


def build_model_lock(
    base_audit: Mapping[str, Any],
    weight_report: Mapping[str, Any],
    *,
    source_revision: str,
    model_revisions: Mapping[str, str],
) -> dict[str, Any]:
    if base_audit.get("schema") != BASE_SCHEMA:
        raise LockBuildError(f"base audit schema must be {BASE_SCHEMA}")
    dependencies = base_audit.get("dependencies")
    if not isinstance(dependencies, Mapping) or set(dependencies) != set(BASE_DEPENDENCIES):
        raise LockBuildError("base audit must contain exactly five dependencies")
    if not isinstance(model_revisions, Mapping) or set(model_revisions) != set(COMPONENTS):
        raise LockBuildError("exactly three Hugging Face revisions are required")
    outputs = _validated_weight_outputs(weight_report)

    base_lock: dict[str, Any] = {}
    for name in BASE_DEPENDENCIES:
        entry = dependencies[name]
        if not isinstance(entry, Mapping) or entry.get("verification_status") != "PROVEN":
            raise LockBuildError(f"base dependency is not PROVEN: {name}")
        if entry.get("pending_evidence") not in (None, ""):
            raise LockBuildError(f"base dependency still has pending evidence: {name}")
        source = entry.get("source")
        files = entry.get("files")
        if not isinstance(source, Mapping) or not source or not isinstance(files, list) or not files:
            raise LockBuildError(f"base dependency lacks source or file evidence: {name}")
        pins = [_safe_file_pin(pin, f"base dependency {name}") for pin in files]
        if len({pin["path"] for pin in pins}) != len(pins):
            raise LockBuildError(f"base dependency contains duplicate paths: {name}")
        base_lock[name] = {
            "display_name": _public_json_copy(entry.get("display_name", name), f"{name} display name"),
            "source": _public_json_copy(source, f"{name} source"),
            "verification_status": "PROVEN",
            "files": pins,
        }

    project_lock = {}
    for component in COMPONENTS:
        output = outputs[component]
        project_lock[component] = {
            "repository": HF_REPOSITORIES[component],
            "revision": _revision(model_revisions[component], f"{component} revision"),
            "verification_status": "PROVEN",
            "files": [
                _safe_file_pin(
                    {
                        "path": output["file"],
                        "bytes": output["bytes"],
                        "sha256": output["sha256"],
                    },
                    f"{component} released weight",
                )
            ],
        }
    return {
        "schema": LOCK_SCHEMA,
        "release_ready": True,
        "source_repository": "IVD-AntibodyLab/AbGROLoop",
        "source_revision": _revision(source_revision, "AbGROLoop source revision"),
        "runtime_versions": dict(RUNTIME_VERSIONS),
        "project_models": project_lock,
        "base_dependencies": base_lock,
    }


def _atomic_new_json(path: Path, value: object) -> None:
    destination = path.expanduser().resolve()
    if destination.exists():
        raise LockBuildError(f"refusing to overwrite output: {destination.name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-audit", required=True, type=Path)
    parser.add_argument("--weight-report", required=True, type=Path)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--selabgen-revision", required=True)
    parser.add_argument("--acrrank-revision", required=True)
    parser.add_argument("--abranklift-revision", required=True)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = build_model_lock(
            _read_json(args.base_audit, "base audit"),
            _read_json(args.weight_report, "weight report"),
            source_revision=args.source_revision,
            model_revisions={
                "selabgen": args.selabgen_revision,
                "acrrank": args.acrrank_revision,
                "abranklift": args.abranklift_revision,
            },
        )
        _atomic_new_json(args.output, result)
    except (OSError, LockBuildError) as error:
        print(f"AbGROLoop model-lock build failed: {error}")
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
