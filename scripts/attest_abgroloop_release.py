#!/usr/bin/env python3
"""Create fail-closed AbGROLoop release-readiness evidence after GPU smoke."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from pathlib import PurePosixPath
import re
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence


CODE_VERSION = "1.0.0rc2"
COMPONENTS = ("selabgen", "acrrank", "abranklift")
BASE_DEPENDENCIES = (
    "mage",
    "progen2",
    "esmc-600m-2024-12",
    "palm-roformer-heavy",
    "palm-roformer-light",
)
GATES = ("source_scan", "weight_integrity", "base_dependencies", "full_loop_smoke")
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
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
TEXT_EXTENSIONS = {
    "",
    ".cfg",
    ".ini",
    ".json",
    ".lock",
    ".md",
    ".py",
    ".sh",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
FORBIDDEN_BINARY_EXTENSIONS = {
    ".dll",
    ".dylib",
    ".exe",
    ".pyc",
    ".pyo",
    ".so",
    ".whl",
    ".zip",
}
FORBIDDEN_TEXT = (
    re.compile(r"(?i)(^|[^A-Za-z0-9_])\x2fhome\x2f"),
    re.compile(r"(?i)(^|[^A-Za-z0-9_])\x2fmnt\x2f[a-z]\x2f"),
    re.compile(r"(?i)(^|[^A-Za-z0-9_])[A-Z]:[\\/]"),
    re.compile(r"(?i)-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"(?i)\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"(?i)\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"(?i)\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"(?i)\bstage[0-9]+\b"),
    re.compile(r"(?i)\br[0-9]+(?:[._-][0-9]+)+[._-]conditioned(?:[._-]portable)?\b"),
    re.compile(r"(?i)\bfinal[._-]residue[._-]rank[0-9]+\b"),
    re.compile(r"(?i)\b" + "d" + r"aem[._-]rank(?:lift)?\b"),
    re.compile(r"(?i)\b[0-9]+[._-]residue\b"),
    re.compile(r"(?i)\babgroloop[._-](?:private|isolated[._-]runtime|runtime[._-]mirror)\b"),
    re.compile(r"(?i)\bmodel[._-]construction[._-]tool\b"),
)
EXPECTED_PROFILE = {
    "iterations": 1,
    "optimize_percent": 50,
    "final_top_percent": 100,
    "persistent_top_percent": 100,
    "retention_rule": "all_survivors",
    "final_top_k": 0,
    "max_initial_candidates": 0,
    "ranking_batch_size": 8,
    "selabgen_raw_draws": 1000,
    "abranklift_candidate_budget": 64,
    "abranklift_inner_rounds": 2,
    "abranklift_actions_per_round": 1,
}


class AttestationError(RuntimeError):
    pass


def _reject_forbidden_text(content: str, label: str) -> None:
    for pattern in FORBIDDEN_TEXT:
        if pattern.search(content):
            raise AttestationError(f"forbidden path, secret, or construction name in {label}")


def _validate_public_evidence(value: object, label: str) -> None:
    try:
        serialized = json.dumps(
            value, ensure_ascii=False, allow_nan=False, sort_keys=True
        )
    except (TypeError, ValueError) as error:
        raise AttestationError(f"{label} is not portable JSON") from error
    _reject_forbidden_text(serialized, label)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: str | Path, label: str) -> tuple[Path, dict[str, Any]]:
    source = Path(path).expanduser()
    if source.is_symlink() or not source.is_file():
        raise AttestationError(f"{label} must be an ordinary JSON file")
    source = source.resolve(strict=True)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AttestationError(f"cannot read {label}: {error}") from error
    if not isinstance(value, dict):
        raise AttestationError(f"{label} must contain a JSON object")
    return source, value


def scan_source(root: str | Path) -> dict[str, Any]:
    source = Path(root).expanduser()
    if source.is_symlink() or not source.is_dir():
        raise AttestationError("source root must be an ordinary directory")
    source = source.resolve(strict=True)
    inventory: list[tuple[str, str]] = []
    for path in sorted(source.rglob("*"), key=lambda item: item.as_posix()):
        relative = path.relative_to(source).as_posix()
        if relative == ".git" or relative.startswith(".git/"):
            continue
        if path.is_symlink():
            raise AttestationError(f"source tree contains a symbolic link: {relative}")
        _reject_forbidden_text(relative, f"source path {relative}")
        if path.is_dir():
            if path.name in {"__pycache__", ".venv", ".pytest_cache"}:
                raise AttestationError(f"source tree contains a development cache: {relative}")
            continue
        if not path.is_file():
            raise AttestationError(f"source tree contains a non-file entry: {relative}")
        lowered = relative.lower()
        if any(part in lowered.split("/") for part in ("__pycache__", ".venv", ".pytest_cache")):
            raise AttestationError(f"source tree contains a development cache: {relative}")
        if path.suffix.lower() in FORBIDDEN_BINARY_EXTENSIONS:
            raise AttestationError(f"compiled or archived artifacts are forbidden in source: {relative}")
        if path.suffix.lower() in {".pt", ".pth", ".ckpt", ".bin", ".safetensors"}:
            raise AttestationError(f"project or base weights are forbidden in source: {relative}")
        if path.suffix.lower() in {".csv", ".tsv", ".fasta", ".fastq", ".parquet", ".h5"}:
            raise AttestationError(f"training or sequence data are forbidden in source: {relative}")
        digest = sha256_file(path)
        inventory.append((relative, digest))
        raw_content = path.read_bytes()
        if b"\x00" not in raw_content:
            try:
                content = raw_content.decode("utf-8")
            except UnicodeDecodeError as error:
                if path.suffix.lower() in TEXT_EXTENSIONS:
                    raise AttestationError(f"text source is not UTF-8: {relative}") from error
            else:
                _reject_forbidden_text(content, f"source file {relative}")
        elif path.suffix.lower() in TEXT_EXTENSIONS:
            raise AttestationError(f"text source contains binary data: {relative}")
    if not inventory:
        raise AttestationError("source tree is empty")
    tree_payload = "".join(f"{digest}  {name}\n" for name, digest in inventory)
    return {
        "status": "PASS",
        "file_count": len(inventory),
        "tree_sha256": hashlib.sha256(tree_payload.encode("utf-8")).hexdigest(),
    }


def _normalized_files(entry: Mapping[str, Any]) -> list[tuple[str, int, str]]:
    files = entry.get("files")
    if not isinstance(files, list) or not files:
        raise AttestationError("release evidence contains no files")
    normalized = []
    for raw in files:
        if not isinstance(raw, Mapping):
            raise AttestationError("release evidence contains a malformed file pin")
        name = raw.get("path", raw.get("file"))
        size = raw.get("size", raw.get("bytes"))
        digest = str(raw.get("sha256", "")).lower()
        if not isinstance(name, str) or type(size) is not int or not HEX64.fullmatch(digest):
            raise AttestationError("release evidence contains an invalid file pin")
        path = PurePosixPath(name)
        if (
            not name
            or "\\" in name
            or ":" in name
            or name.startswith("~")
            or path.is_absolute()
            or any(part in ("", ".", "..") for part in path.parts)
            or size < 0
        ):
            raise AttestationError("release evidence contains an unsafe file pin")
        normalized.append((path.as_posix(), size, digest))
    return sorted(normalized)


def verify_model_lock(lock: Mapping[str, Any]) -> None:
    _validate_public_evidence(lock, "model lock")
    if lock.get("schema") != "abgroloop.models.lock.v1" or lock.get("release_ready") is not True:
        raise AttestationError("model lock is not release-ready")
    if lock.get("source_repository") != "IVD-AntibodyLab/AbGROLoop":
        raise AttestationError("model lock has an unexpected source repository")
    if not HEX40.fullmatch(str(lock.get("source_revision", ""))):
        raise AttestationError("model lock has no immutable source revision")
    project = lock.get("project_models")
    if not isinstance(project, Mapping) or set(project) != set(COMPONENTS):
        raise AttestationError("model lock does not contain three components")
    for name in COMPONENTS:
        entry = project[name]
        if (
            not isinstance(entry, Mapping)
            or entry.get("repository") != HF_REPOSITORIES[name]
            or entry.get("verification_status") != "PROVEN"
            or not HEX40.fullmatch(str(entry.get("revision", "")))
        ):
            raise AttestationError(f"model lock component is not immutable and PROVEN: {name}")
        files = _normalized_files(entry)
        if len(files) != 1 or files[0][0] != WEIGHT_NAMES[name]:
            raise AttestationError(f"model lock component filename is not canonical: {name}")
    bases = lock.get("base_dependencies")
    if not isinstance(bases, Mapping) or set(bases) != set(BASE_DEPENDENCIES):
        raise AttestationError("model lock does not contain five dependencies")
    for name in BASE_DEPENDENCIES:
        entry = bases[name]
        if (
            not isinstance(entry, Mapping)
            or entry.get("verification_status") != "PROVEN"
            or not isinstance(entry.get("source"), Mapping)
            or not entry["source"]
        ):
            raise AttestationError(f"model lock base dependency is not PROVEN: {name}")
        _normalized_files(entry)
    runtime = lock.get("runtime_versions")
    if not isinstance(runtime, Mapping) or any(
        not isinstance(runtime.get(key), str) or not runtime[key]
        for key in ("python", "torch", "cuda")
    ):
        raise AttestationError("model lock lacks runtime versions")


def verify_weight_evidence(lock: Mapping[str, Any], report: Mapping[str, Any]) -> None:
    _validate_public_evidence(report, "weight repack report")
    if (
        report.get("schema") != "abgroloop.weight-repack.v1"
        or report.get("status") != "PASS"
        or report.get("metadata_policy") != "inference-only allowlist"
    ):
        raise AttestationError("weight repack report is not PASS")
    if report.get("source_tensor_values_modified") is not False:
        raise AttestationError("weight repack report modified source tensor values")
    outputs = report.get("outputs")
    project = lock.get("project_models")
    if not isinstance(outputs, Mapping) or set(outputs) != set(COMPONENTS):
        raise AttestationError("weight report does not contain three components")
    if not isinstance(project, Mapping) or set(project) != set(COMPONENTS):
        raise AttestationError("model lock does not contain three components")
    for name in COMPONENTS:
        output = outputs[name]
        if not isinstance(output, Mapping):
            raise AttestationError(f"weight output is malformed: {name}")
        if output.get("file") != WEIGHT_NAMES[name]:
            raise AttestationError(f"weight output filename is not canonical: {name}")
        tensor = output.get("tensor_equivalence")
        if not isinstance(tensor, Mapping) or any(
            tensor.get(field) is not True
            for field in ("key_set_equal", "shape_dtype_equal", "all_tensors_torch_equal")
        ):
            raise AttestationError(f"weight tensor equivalence is incomplete: {name}")
        output_files = _normalized_files(
            {
                "files": [
                    {
                        "file": output.get("file"),
                        "bytes": output.get("bytes"),
                        "sha256": output.get("sha256"),
                    }
                ]
            }
        )
        if _normalized_files(project[name]) != output_files:
            raise AttestationError(f"weight report differs from model lock: {name}")


def verify_base_evidence(lock: Mapping[str, Any], report: Mapping[str, Any]) -> None:
    _validate_public_evidence(report, "base verification report")
    if (
        report.get("schema") != "abgroloop.base-dependencies.verification.v1"
        or report.get("status") != "PASS"
        or report.get("require_proven") is not True
    ):
        raise AttestationError("base-dependency verification is not strict PASS")
    observed = report.get("dependencies")
    expected = lock.get("base_dependencies")
    if not isinstance(observed, Mapping) or set(observed) != set(BASE_DEPENDENCIES):
        raise AttestationError("base verification does not contain five dependencies")
    if not isinstance(expected, Mapping) or set(expected) != set(BASE_DEPENDENCIES):
        raise AttestationError("model lock does not contain five dependencies")
    for name in BASE_DEPENDENCIES:
        if not isinstance(observed[name], Mapping):
            raise AttestationError(f"base dependency result is malformed: {name}")
        if observed[name].get("verification_status") != "PROVEN":
            raise AttestationError(f"base dependency is not PROVEN: {name}")
        if not isinstance(expected[name], Mapping) or expected[name].get("verification_status") != "PROVEN":
            raise AttestationError(f"model lock base dependency is not PROVEN: {name}")
        if _normalized_files(observed[name]) != _normalized_files(expected[name]):
            raise AttestationError(f"base verification differs from model lock: {name}")


def verify_full_loop(summary: Mapping[str, Any]) -> None:
    _validate_public_evidence(summary, "full-loop summary")
    if summary.get("schema") != "abgroloop.closed-loop.v1" or summary.get("status") != "PASS":
        raise AttestationError("full-loop summary is not PASS")
    if summary.get("profile") != EXPECTED_PROFILE:
        raise AttestationError("full-loop summary used a non-publication profile")
    components = summary.get("components")
    if not isinstance(components, Mapping) or set(components) != set(COMPONENTS):
        raise AttestationError("full-loop summary does not contain three components")
    if any(
        not isinstance(components[name], Mapping)
        or components[name].get("weighted_inference") is not True
        for name in COMPONENTS
    ):
        raise AttestationError("full-loop summary lacks weighted inference evidence")
    semantics = summary.get("semantics")
    if (
        not isinstance(semantics, Mapping)
        or semantics.get("affinity_measured") is not False
        or semantics.get("clinical_evidence") is not False
    ):
        raise AttestationError("full-loop summary has invalid scientific semantics")


def detect_runtime_identity() -> dict[str, str]:
    try:
        import torch
    except ImportError as error:
        raise AttestationError("PyTorch is required to attest the GPU smoke runtime") from error
    if not torch.cuda.is_available():
        raise AttestationError("CUDA is unavailable during release attestation")
    return {
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "gpu": str(torch.cuda.get_device_name(0)),
    }


def git_revision(source_root: str | Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(Path(source_root)), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise AttestationError("cannot resolve the source Git revision") from error
    revision = result.stdout.strip().lower()
    if not HEX40.fullmatch(revision):
        raise AttestationError("source Git revision is not immutable")
    return revision


def attest_release(
    *,
    source_root: str | Path,
    model_lock_path: str | Path,
    weight_report_path: str | Path,
    base_report_path: str | Path,
    full_loop_summary_path: str | Path,
    runtime_identity: Mapping[str, str] | None = None,
    observed_source_revision: str | None = None,
) -> dict[str, Any]:
    lock_file, lock = read_json(model_lock_path, "model lock")
    weight_file, weights = read_json(weight_report_path, "weight report")
    base_file, bases = read_json(base_report_path, "base verification report")
    summary_file, summary = read_json(full_loop_summary_path, "full-loop summary")
    verify_model_lock(lock)
    source_revision = observed_source_revision or git_revision(source_root)
    if not HEX40.fullmatch(source_revision) or lock.get("source_revision") != source_revision:
        raise AttestationError("checked-out source revision differs from the model lock")
    source_evidence = scan_source(source_root)
    verify_weight_evidence(lock, weights)
    verify_base_evidence(lock, bases)
    verify_full_loop(summary)
    runtime = dict(runtime_identity or detect_runtime_identity())
    required_runtime = lock.get("runtime_versions")
    if not isinstance(required_runtime, Mapping):
        raise AttestationError("model lock lacks runtime versions")
    for key in ("python", "torch", "cuda"):
        if runtime.get(key) != required_runtime.get(key):
            raise AttestationError(f"GPU smoke runtime differs for {key}")
    if not isinstance(runtime.get("gpu"), str) or not runtime["gpu"]:
        raise AttestationError("GPU identity is empty")
    return {
        "schema": "abgroloop.release-readiness.v1",
        "status": "PASS",
        "code_version": CODE_VERSION,
        "source_revision": source_revision,
        "model_lock_sha256": sha256_file(lock_file),
        "gates": {gate: "PASS" for gate in GATES},
        "source_scan": source_evidence,
        "gpu_smoke": {
            "summary_sha256": sha256_file(summary_file),
            "gpu": runtime["gpu"],
            "python": runtime["python"],
            "torch": runtime["torch"],
            "cuda": runtime["cuda"],
        },
        "evidence_sha256": {
            "weight_repack": sha256_file(weight_file),
            "base_dependencies": sha256_file(base_file),
        },
        "absolute_paths_exported": False,
    }


def _atomic_new_json(path: Path, value: object) -> None:
    destination = path.expanduser().resolve()
    if destination.exists():
        raise AttestationError(f"refusing to overwrite output: {destination.name}")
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
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--model-lock", required=True, type=Path)
    parser.add_argument("--weight-report", required=True, type=Path)
    parser.add_argument("--base-report", required=True, type=Path)
    parser.add_argument("--full-loop-summary", required=True, type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        help="default: <source-root>/validation/release-readiness.json",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = attest_release(
            source_root=args.source_root,
            model_lock_path=args.model_lock,
            weight_report_path=args.weight_report,
            base_report_path=args.base_report,
            full_loop_summary_path=args.full_loop_summary,
        )
        output = args.output or (
            args.source_root / "validation" / "release-readiness.json"
        )
        _atomic_new_json(output, result)
    except (OSError, AttestationError) as error:
        print(f"AbGROLoop release attestation failed: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
