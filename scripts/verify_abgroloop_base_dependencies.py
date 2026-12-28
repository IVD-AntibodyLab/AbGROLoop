#!/usr/bin/env python3
"""Verify the exact official base artifacts used by an AbGROLoop release.

This command is deliberately offline and read-only.  It neither downloads nor
repairs files, and it never promotes an UNKNOWN compatibility decision to
PROVEN.  Compatibility promotion requires the separately reviewed evidence
named in the lock.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys
from typing import Any, Mapping, Sequence


SCHEMA = "abgroloop.base-dependencies.audit.v1"
EXPECTED_SUBDIRECTORIES = {
    "mage": "base/mage",
    "progen2": "base/progen2",
    "esmc-600m-2024-12": "base/esmc-600m-2024-12",
    "palm-roformer-heavy": "base/palm-roformer-heavy",
    "palm-roformer-light": "base/palm-roformer-light",
}
SHA256 = re.compile(r"^[0-9a-f]{64}$")


class VerificationError(RuntimeError):
    """Raised when a lock or local artifact is not release-verifiable."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_relative(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise VerificationError(f"{label} must be a non-empty POSIX relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise VerificationError(f"unsafe relative path in {label}: {value!r}")
    if ":" in value or value.startswith("~"):
        raise VerificationError(f"unsafe relative path in {label}: {value!r}")
    return path.as_posix()


def _ordinary_directory(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_dir():
        raise VerificationError(f"{label} must be an ordinary directory")
    return path.resolve(strict=True)


def _ordinary_locked_file(root: Path, relative: str) -> Path:
    candidate = root.joinpath(*PurePosixPath(relative).parts)
    cursor = root
    for part in PurePosixPath(relative).parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise VerificationError(f"symbolic links are forbidden: {relative}")
    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        raise VerificationError(f"locked file is missing: {relative}") from exc
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise VerificationError(f"locked file escapes its dependency root: {relative}") from exc
    if not resolved.is_file():
        raise VerificationError(f"locked artifact is not a regular file: {relative}")
    return resolved


def load_lock(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser()
    if source.is_symlink() or not source.is_file():
        raise VerificationError("base-dependency lock must be an ordinary file")
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise VerificationError(f"cannot read base-dependency lock: {exc}") from exc
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise VerificationError(f"lock schema must be {SCHEMA}")
    if value.get("release_ready") is not False:
        raise VerificationError(
            "audit template must remain release_ready=false; the final model lock carries release status"
        )
    dependencies = value.get("dependencies")
    if not isinstance(dependencies, Mapping) or set(dependencies) != set(
        EXPECTED_SUBDIRECTORIES
    ):
        raise VerificationError("lock must contain exactly the five AbGROLoop base dependencies")
    return value


def verify_dependencies(
    lock: Mapping[str, Any], artifact_root: str | Path, *, require_proven: bool = False
) -> dict[str, Any]:
    root_input = Path(artifact_root).expanduser()
    root = _ordinary_directory(root_input, "artifact root")
    dependencies = lock.get("dependencies")
    if not isinstance(dependencies, Mapping) or set(dependencies) != set(
        EXPECTED_SUBDIRECTORIES
    ):
        raise VerificationError("lock dependency inventory differs from the fixed runtime contract")

    results: dict[str, Any] = {}
    total_files = 0
    for name, expected_subdir in EXPECTED_SUBDIRECTORIES.items():
        entry = dependencies[name]
        if not isinstance(entry, Mapping):
            raise VerificationError(f"dependency entry is not an object: {name}")
        subdir = _safe_relative(entry.get("artifact_subdir"), f"{name}.artifact_subdir")
        if subdir != expected_subdir:
            raise VerificationError(
                f"{name} artifact_subdir must be exactly {expected_subdir}"
            )
        status = entry.get("verification_status")
        if status not in {"PROVEN", "UNKNOWN"}:
            raise VerificationError(f"invalid verification_status for {name}")
        if require_proven and status != "PROVEN":
            raise VerificationError(
                f"{name} remains {status}; complete the named compatibility evidence first"
            )
        dependency_root = _ordinary_directory(
            root.joinpath(*PurePosixPath(subdir).parts), f"{name} artifact directory"
        )
        try:
            dependency_root.relative_to(root)
        except ValueError as exc:
            raise VerificationError(f"{name} artifact directory escapes artifact root") from exc
        files = entry.get("files")
        if not isinstance(files, list) or not files:
            raise VerificationError(f"{name} has no locked files")
        seen: set[str] = set()
        observed: list[dict[str, Any]] = []
        for pin in files:
            if not isinstance(pin, Mapping):
                raise VerificationError(f"{name} contains a malformed file pin")
            relative = _safe_relative(pin.get("path"), f"{name}.files.path")
            expected_bytes = pin.get("bytes", pin.get("size"))
            expected_sha = pin.get("sha256")
            if (
                relative in seen
                or type(expected_bytes) is not int
                or expected_bytes < 0
                or not isinstance(expected_sha, str)
                or not SHA256.fullmatch(expected_sha)
            ):
                raise VerificationError(f"invalid or duplicate file pin for {name}: {relative}")
            seen.add(relative)
            file_path = _ordinary_locked_file(dependency_root, relative)
            actual_bytes = file_path.stat().st_size
            if actual_bytes != expected_bytes:
                raise VerificationError(
                    f"size differs for {name}/{relative}: expected {expected_bytes}, observed {actual_bytes}"
                )
            actual_sha = sha256_file(file_path)
            if actual_sha != expected_sha:
                raise VerificationError(f"SHA-256 differs for {name}/{relative}")
            observed.append(
                {"path": relative, "bytes": actual_bytes, "sha256": actual_sha}
            )
        total_files += len(observed)
        results[name] = {
            "verification_status": status,
            "files": observed,
            "bytes_verified": sum(item["bytes"] for item in observed),
        }
    return {
        "schema": "abgroloop.base-dependencies.verification.v1",
        "status": "PASS",
        "require_proven": require_proven,
        "dependency_count": len(results),
        "file_count": total_files,
        "dependencies": results,
        "network_accessed": False,
        "files_modified": False,
        "absolute_paths_exported": False,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument(
        "--require-proven",
        action="store_true",
        help="reject every dependency whose reviewed compatibility status is not PROVEN",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        lock = load_lock(args.lock)
        report = verify_dependencies(
            lock, args.artifact_root, require_proven=args.require_proven
        )
    except (OSError, VerificationError) as exc:
        print(f"AbGROLoop base-dependency verification failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
