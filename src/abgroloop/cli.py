"""Public command line interface for a locked AbGROLoop release.

The CLI performs no network access and accepts no construction-time paths. A
single portable artifact root contains the three released project weights, the
official base-model snapshots, and the immutable release lock.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Mapping, Sequence

from . import __version__
from .artifacts import ArtifactError, load_release_lock, verify_release_artifacts


LOCK_RELATIVE_PATH = Path("metadata") / "AbGROLoop-models.lock.json"
READINESS_RELATIVE_PATH = Path("validation") / "release-readiness.json"
PROJECT_DIRECTORIES = {
    "selabgen": Path("models") / "selabgen",
    "acrrank": Path("models") / "acrrank",
    "abranklift": Path("models") / "abranklift",
}
PROJECT_WEIGHT_NAMES = {
    "selabgen": "AbGROLoop_SelAbGen_adapter.pt",
    "acrrank": "AbGROLoop_ACRRank_ranker.pt",
    "abranklift": "AbGROLoop_AbRankLift_policy.pt",
}
DEPENDENCY_DIRECTORIES = {
    "mage": Path("base") / "mage",
    "progen2": Path("base") / "progen2",
    "esmc-600m-2024-12": Path("base") / "esmc-600m-2024-12",
    "palm-roformer-heavy": Path("base") / "palm-roformer-heavy",
    "palm-roformer-light": Path("base") / "palm-roformer-light",
}
OFFICIAL_BASE_SOURCES = {
    "mage": {
        "type": "huggingface",
        "repository": "perrywasdin/MAGE_V1",
        "revision": "f017d7c3166b3e5b31fd1d0cb0ecb59bde7f8b6f",
        "source_subdirectory": "model_epoch4",
    },
    "progen2": {
        "type": "github",
        "repository": "enijkamp/progen2",
        "revision": "9b4d4fb5ec19c9e55c4bb06305c0e613e46c1cf5",
    },
    "esmc-600m-2024-12": {
        "type": "huggingface",
        "repository": "biohub/esmc-600m-2024-12",
        "revision": "7e4f32b401da05820ac00a8be676a85959dc475d",
        "source_path": "data/weights/esmc_600m_2024_12_v0.pth",
    },
    "palm-roformer-heavy": {
        "type": "zenodo",
        "record_doi": "10.5281/zenodo.7794583",
    },
    "palm-roformer-light": {
        "type": "zenodo",
        "record_doi": "10.5281/zenodo.7794583",
    },
}
_HEX_40 = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class ResolvedRelease:
    root: Path
    lock: dict[str, Any]
    project_roots: dict[str, Path]
    dependency_roots: dict[str, Path]
    evidence: dict[str, dict[str, str]]
    readiness: dict[str, Any] | None


def _pin_size(pin: Mapping[str, Any]) -> int:
    size = pin.get("size", pin.get("bytes"))
    if type(size) is not int or size < 0:
        raise ArtifactError(f"locked file has no valid size: {pin!r}")
    return size


def _portable_pin(pin: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "path": str(pin.get("path", "")).replace("\\", "/"),
        "bytes": _pin_size(pin),
        "sha256": str(pin.get("sha256", "")).lower(),
    }


def _entry_files(entry: Mapping[str, Any]) -> list[dict[str, Any]]:
    files = entry.get("files")
    if not isinstance(files, list) or not files or not all(
        isinstance(item, Mapping) for item in files
    ):
        raise ArtifactError("locked artifact entry has no valid files list")
    return [_portable_pin(item) for item in files]


def _file_names(entry: Mapping[str, Any]) -> set[str]:
    return {item["path"] for item in _entry_files(entry)}


def _require_release_inventory(lock: Mapping[str, Any]) -> None:
    project = lock.get("project_models")
    dependencies = lock.get("base_dependencies")
    if not isinstance(project, Mapping) or set(project) != set(PROJECT_DIRECTORIES):
        raise ArtifactError("model lock must contain exactly selabgen, acrrank, and abranklift")
    if not isinstance(dependencies, Mapping) or set(dependencies) != set(
        DEPENDENCY_DIRECTORIES
    ):
        raise ArtifactError("model lock does not contain the five required base snapshots")

    for name, filename in PROJECT_WEIGHT_NAMES.items():
        entry = project[name]
        if not isinstance(entry, Mapping) or _file_names(entry) != {filename}:
            raise ArtifactError(f"{name} must contain exactly the canonical released weight")
        revision = str(entry.get("revision", "")).lower()
        if not _HEX_40.fullmatch(revision):
            raise ArtifactError(f"{name} has no immutable 40-character repository revision")

    required_exact = {
        "mage": {
            "config.json",
            "generation_config.json",
            "pytorch_model.bin",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
        },
        "progen2": {
            "progen2/models/progen/configuration_progen.py",
            "progen2/models/progen/modeling_progen.py",
        },
        "esmc-600m-2024-12": {"esmc_600m_2024_12_v0.pth"},
    }
    for name, required in required_exact.items():
        names = _file_names(dependencies[name])
        if names != required:
            raise ArtifactError(f"{name} release-lock inventory differs from the runtime contract")
    for name in ("palm-roformer-heavy", "palm-roformer-light"):
        names = _file_names(dependencies[name])
        common = {
            "config.json",
            "special_tokens_map.json",
            "tokenizer_config.json",
            "vocab.txt",
        }
        checkpoints = names & {"model.safetensors", "pytorch_model.bin"}
        if not common <= names or len(checkpoints) != 1 or names != common | checkpoints:
            raise ArtifactError(f"{name} release-lock inventory differs from the runtime contract")

    for name, expected in OFFICIAL_BASE_SOURCES.items():
        source = dependencies[name].get("source")
        if not isinstance(source, Mapping) or any(source.get(key) != value for key, value in expected.items()):
            raise ArtifactError(f"{name} official source identity differs from the runtime contract")

    source_revision = str(lock.get("source_revision", "")).lower()
    if not _HEX_40.fullmatch(source_revision):
        raise ArtifactError("model lock has no immutable AbGROLoop source revision")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_readiness(root: Path, lock_path: Path, lock: Mapping[str, Any]) -> dict[str, Any]:
    path = root / READINESS_RELATIVE_PATH
    if path.is_symlink() or not path.is_file():
        raise ArtifactError("release-readiness evidence is missing")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ArtifactError(f"cannot read release-readiness evidence: {error}") from error
    if not isinstance(value, dict) or value.get("schema") != "abgroloop.release-readiness.v1":
        raise ArtifactError("invalid release-readiness schema")
    if value.get("status") != "PASS":
        raise ArtifactError("release-readiness status is not PASS")
    gates = value.get("gates")
    required_gates = {
        "source_scan",
        "weight_integrity",
        "base_dependencies",
        "full_loop_smoke",
    }
    if not isinstance(gates, Mapping) or set(gates) != required_gates or any(
        gates[name] != "PASS" for name in required_gates
    ):
        raise ArtifactError("release-readiness gates are incomplete")
    if value.get("code_version") != __version__:
        raise ArtifactError("release-readiness code version differs from the installed package")
    if value.get("source_revision") != lock.get("source_revision"):
        raise ArtifactError("release-readiness source revision differs from the model lock")
    if value.get("model_lock_sha256") != _sha256(lock_path):
        raise ArtifactError("release-readiness is not bound to this model lock")
    smoke = value.get("gpu_smoke")
    if not isinstance(smoke, Mapping):
        raise ArtifactError("release-readiness has no GPU smoke evidence")
    smoke_hash = str(smoke.get("summary_sha256", "")).lower()
    if len(smoke_hash) != 64 or any(character not in "0123456789abcdef" for character in smoke_hash):
        raise ArtifactError("release-readiness GPU smoke hash is invalid")
    if any(not isinstance(smoke.get(key), str) or not smoke[key] for key in ("gpu", "torch", "cuda")):
        raise ArtifactError("release-readiness GPU runtime identity is incomplete")
    return value


def _resolve_release(
    artifact_root: str | Path, *, require_readiness: bool,
    validate_readiness_if_present: bool = False,
) -> ResolvedRelease:
    root = Path(artifact_root).expanduser().resolve(strict=True)
    if not root.is_dir() or root.is_symlink():
        raise ArtifactError("artifact root must be an ordinary directory")
    lock_path = root / LOCK_RELATIVE_PATH
    lock = load_release_lock(lock_path)
    _require_release_inventory(lock)
    readiness_path = root / READINESS_RELATIVE_PATH
    has_readiness = readiness_path.exists() or readiness_path.is_symlink()
    readiness = (
        _load_readiness(root, lock_path, lock)
        if require_readiness or (validate_readiness_if_present and has_readiness)
        else None
    )
    project_roots = {name: root / relative for name, relative in PROJECT_DIRECTORIES.items()}
    dependency_roots = {
        name: root / relative for name, relative in DEPENDENCY_DIRECTORIES.items()
    }
    verification_lock = copy.deepcopy(lock)
    for section in ("project_models", "base_dependencies"):
        for entry in verification_lock[section].values():
            for pin in entry["files"]:
                pin["size"] = _pin_size(pin)
    evidence = verify_release_artifacts(
        verification_lock,
        project_roots=project_roots,
        dependency_roots=dependency_roots,
    )
    return ResolvedRelease(root, lock, project_roots, dependency_roots, evidence, readiness)


def resolve_for_release_smoke(artifact_root: str | Path) -> ResolvedRelease:
    """Verify all locked artifacts before the one-time readiness smoke.

    This is deliberately narrower than :func:`resolve_and_verify`: it skips
    only the not-yet-created release-readiness document.  The model lock must
    already be marked release-ready, all three project models and all five
    base dependencies must be ``PROVEN``, official source identities must
    match the runtime contract, and every locked file must pass size/SHA-256
    verification.
    """

    return _resolve_release(artifact_root, require_readiness=False)


def resolve_and_verify(artifact_root: str | Path) -> ResolvedRelease:
    """Verify a sealed public release, including readiness evidence."""

    return _resolve_release(artifact_root, require_readiness=True)


def resolve_for_use(artifact_root: str | Path) -> ResolvedRelease:
    """Verify all locked files and validate readiness when it is present."""

    return _resolve_release(
        artifact_root, require_readiness=False, validate_readiness_if_present=True
    )


def verify_source_checkout(source_root: str | Path, source_revision: str) -> None:
    """Bind an optional source checkout to the immutable release lock."""
    root = Path(source_root).expanduser()
    if root.is_symlink() or not root.is_dir():
        raise ArtifactError("source root must be an ordinary Git checkout")
    root = root.resolve(strict=True)

    def git(*args: str) -> str:
        try:
            result = subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ArtifactError(f"cannot verify source checkout: {error}") from error
        if result.returncode != 0:
            raise ArtifactError("source root is not a readable Git checkout")
        return result.stdout.strip()

    top = Path(git("rev-parse", "--show-toplevel")).resolve(strict=True)
    if top != root:
        raise ArtifactError("source root must be the Git checkout root")
    if git("rev-parse", "--verify", "HEAD").lower() != source_revision.lower():
        raise ArtifactError("source checkout HEAD differs from the model lock")
    if git("status", "--porcelain=v1", "--untracked-files=all"):
        raise ArtifactError("source checkout has local changes or untracked files")


def _weight_path(release: ResolvedRelease, component: str) -> Path:
    return release.project_roots[component] / PROJECT_WEIGHT_NAMES[component]


def _weight_sha(release: ResolvedRelease, component: str) -> str:
    entry = release.lock["project_models"][component]
    return str(entry["files"][0]["sha256"]).lower()


def _selabgen_pins(release: ResolvedRelease) -> dict[str, dict[str, Any]]:
    dependencies = release.lock["base_dependencies"]
    pins: dict[str, dict[str, Any]] = {}
    for name, prefix in (("mage", "mage"), ("progen2", "progen")):
        for pin in _entry_files(dependencies[name]):
            pins[f"{prefix}/{pin['path']}"] = {
                "bytes": pin["bytes"],
                "sha256": pin["sha256"],
            }
    weight = release.lock["project_models"]["selabgen"]["files"][0]
    pins["selabgen/adapter_weight"] = {
        "bytes": _pin_size(weight),
        "sha256": str(weight["sha256"]).lower(),
    }
    return pins


def _acrrank_resources(release: ResolvedRelease) -> dict[str, Any]:
    dependencies = release.lock["base_dependencies"]
    mappings = {
        "antigen": "esmc-600m-2024-12",
        "VH": "palm-roformer-heavy",
        "VL": "palm-roformer-light",
    }
    return {
        "weight": {
            "path": _weight_path(release, "acrrank"),
            "sha256": _weight_sha(release, "acrrank"),
        },
        "base_models": {
            chain: {
                "path": release.dependency_roots[name],
                "files": _entry_files(dependencies[name]),
            }
            for chain, name in mappings.items()
        },
    }


def _runtime_versions(lock: Mapping[str, Any]) -> dict[str, str]:
    value = lock.get("runtime_versions", {})
    if not isinstance(value, Mapping):
        raise ArtifactError("runtime_versions must be a mapping")
    return {str(key): str(version) for key, version in value.items()}


def build_runtime_resources(release: ResolvedRelease):
    """Translate the portable lock into the three runtime interfaces."""
    from ._selabgen import SelAbGenResources

    selabgen = SelAbGenResources(
        mage_snapshot=release.dependency_roots["mage"],
        progen_source=release.dependency_roots["progen2"],
        adapter_weight=_weight_path(release, "selabgen"),
        pins=_selabgen_pins(release),
        runtime_versions=_runtime_versions(release.lock),
    )
    return {
        "selabgen": selabgen,
        "acrrank": _acrrank_resources(release),
        "abranklift_weight": _weight_path(release, "abranklift"),
        "abranklift_sha256": _weight_sha(release, "abranklift"),
    }


def read_single_fasta(path: str | Path) -> str:
    source = Path(path).expanduser().resolve(strict=True)
    if not source.is_file() or source.is_symlink():
        raise ValueError("sequence file must be an ordinary FASTA file")
    records: list[str] = []
    current: list[str] | None = None
    for number, raw in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if len(line) == 1:
                raise ValueError(f"FASTA header is empty at line {number}")
            if current is not None:
                records.append("".join(current))
            current = []
        else:
            if current is None:
                raise ValueError("FASTA sequence appeared before its header")
            current.append(line)
    if current is not None:
        records.append("".join(current))
    if len(records) != 1 or not records[0]:
        raise ValueError("sequence file must contain exactly one non-empty FASTA record")
    sequence = records[0]
    if sequence != sequence.upper() or set(sequence) - set("ACDEFGHIKLMNPQRSTVWY"):
        raise ValueError("antigen FASTA must contain uppercase canonical amino acids only")
    return sequence


def _verification_result(release: ResolvedRelease) -> dict[str, Any]:
    return {
        "schema": "abgroloop.artifact-verification.v1",
        "status": "PASS",
        "code_version": __version__,
        "source_revision": release.lock["source_revision"],
        "readiness_status": (
            release.readiness["status"] if release.readiness is not None else "NOT_ATTESTED"
        ),
        "project_models": sorted(release.lock["project_models"]),
        "base_dependencies": sorted(release.lock["base_dependencies"]),
        "verified_files": sum(len(files) for files in release.evidence.values()),
        "absolute_paths_exported": False,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="abgroloop",
        description="Verify a locked release or run its three-model workflow.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    verify = subcommands.add_parser("verify", help="verify every locked model artifact")
    verify.add_argument("--artifact-root", required=True, type=Path)
    verify.add_argument("--source-root", type=Path)
    run = subcommands.add_parser("run", help="run the three-model closed loop")
    run.add_argument("--artifact-root", required=True, type=Path)
    run.add_argument("--source-root", type=Path)
    run.add_argument("--sequence-file", required=True, type=Path)
    run.add_argument("--output", required=True, type=Path)
    for name in (
        "iterations",
        "optimize_percent",
        "final_top_percent",
        "persistent_top_percent",
        "final_top_k",
        "max_initial_candidates",
        "ranking_batch_size",
        "selabgen_raw_draws",
    ):
        help_text = (
            "SelAbGen 原始采样数；按十条一块处理，默认 1000"
            if name == "selabgen_raw_draws"
            else None
        )
        run.add_argument("--" + name.replace("_", "-"), type=int, help=help_text)
    run.add_argument(
        "--retention-rule",
        choices=("final_round", "persistent", "both", "either", "all_survivors"),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        profile = None
        if args.command == "run":
            # cuBLAS reads this before CUDA and the weighted runtimes load.
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            from .pipeline import PUBLISHED_PROFILE, run_full_loop, validate_runtime_profile

            controls = (
                "iterations",
                "optimize_percent",
                "final_top_percent",
                "persistent_top_percent",
                "retention_rule",
                "final_top_k",
                "max_initial_candidates",
                "ranking_batch_size",
                "selabgen_raw_draws",
            )
            overrides = {
                name: getattr(args, name)
                for name in controls
                if getattr(args, name) is not None
            }
            profile = replace(PUBLISHED_PROFILE, **overrides)
            validate_runtime_profile(profile)
        release = resolve_for_use(args.artifact_root)
        if args.source_root is not None:
            verify_source_checkout(args.source_root, release.lock["source_revision"])
        if args.command == "verify":
            result = _verification_result(release)
        else:
            antigen = read_single_fasta(args.sequence_file)
            resources = build_runtime_resources(release)
            result = run_full_loop(
                antigen,
                args.output,
                selabgen_resources=resources["selabgen"],
                acrrank_resources=resources["acrrank"],
                abranklift_weight=resources["abranklift_weight"],
                abranklift_sha256=resources["abranklift_sha256"],
                profile=profile,
            )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ArtifactError, FileNotFoundError, OSError, ValueError, RuntimeError) as error:
        print(f"AbGROLoop error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
