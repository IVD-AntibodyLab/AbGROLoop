"""Integrity checks for AbGROLoop project and third-party model artifacts.

This module deliberately performs no implicit downloads.  A release lock names
the official source and immutable revision, while callers provide local
directories.  Every file used for inference is checked before a model loader is
imported.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


class ArtifactError(RuntimeError):
    """An artifact is absent, mutable, or differs from the release lock."""


@dataclass(frozen=True)
class FilePin:
    relative_path: str
    sha256: str
    size: int

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "FilePin":
        relative = str(value.get("path", ""))
        digest = str(value.get("sha256", "")).lower()
        size = value.get("size")
        if (
            not relative
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or len(digest) != 64
            or any(ch not in "0123456789abcdef" for ch in digest)
            or type(size) is not int
            or size < 0
        ):
            raise ArtifactError(f"invalid file pin: {value!r}")
        return cls(relative, digest, size)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file(root: str | Path, pin: FilePin) -> Path:
    root_path = Path(root).expanduser()
    if root_path.is_symlink():
        raise ArtifactError(f"artifact root is a symbolic link: {root_path}")
    base = root_path.resolve(strict=True)
    relative = Path(pin.relative_path)
    if not pin.relative_path or relative.is_absolute() or ".." in relative.parts:
        raise ArtifactError(f"invalid locked path: {pin.relative_path}")
    unresolved = base
    for part in relative.parts:
        unresolved = unresolved / part
        if unresolved.is_symlink():
            raise ArtifactError(f"artifact is a symbolic link: {pin.relative_path}")
    candidate = unresolved.resolve(strict=True)
    if candidate != unresolved:
        raise ArtifactError(f"artifact traverses a symbolic link: {pin.relative_path}")
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise ArtifactError(f"artifact escaped its declared root: {pin.relative_path}") from exc
    if not candidate.is_file():
        raise ArtifactError(f"artifact is not an ordinary file: {pin.relative_path}")
    observed_size = candidate.stat().st_size
    if observed_size != pin.size:
        raise ArtifactError(
            f"artifact size differs for {pin.relative_path}: {observed_size} != {pin.size}"
        )
    observed_hash = sha256_file(candidate)
    if observed_hash != pin.sha256:
        raise ArtifactError(f"artifact SHA-256 differs for {pin.relative_path}")
    return candidate


def load_release_lock(path: str | Path, *, require_ready: bool = True) -> dict[str, Any]:
    lock_path = Path(path).expanduser().resolve(strict=True)
    try:
        value = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"cannot read model lock: {exc}") from exc
    if not isinstance(value, dict) or value.get("schema") != "abgroloop.models.lock.v1":
        raise ArtifactError("expected an abgroloop.models.lock.v1 document")
    if require_ready and value.get("release_ready") is not True:
        raise ArtifactError("model lock is not marked release_ready")
    for section in ("project_models", "base_dependencies"):
        if not isinstance(value.get(section), dict) or not value[section]:
            raise ArtifactError(f"model lock is missing {section}")
        for name, entry in value[section].items():
            if not isinstance(entry, dict):
                raise ArtifactError(f"invalid lock entry: {section}.{name}")
            if require_ready and entry.get("verification_status") != "PROVEN":
                raise ArtifactError(f"unproven lock entry: {section}.{name}")
    return value


def verify_locked_entry(root: str | Path, entry: Mapping[str, Any]) -> dict[str, Path]:
    return {relative: path for relative, (path, _) in _verified_locked_pins(root, entry).items()}


def _verified_locked_pins(
    root: str | Path, entry: Mapping[str, Any]
) -> dict[str, tuple[Path, str]]:
    files = entry.get("files")
    if not isinstance(files, list) or not files:
        raise ArtifactError("locked artifact entry has no files")
    verified: dict[str, tuple[Path, str]] = {}
    for raw_pin in files:
        if not isinstance(raw_pin, dict):
            raise ArtifactError("locked file pin must be an object")
        pin = FilePin.from_mapping(raw_pin)
        if pin.relative_path in verified:
            raise ArtifactError(f"duplicate locked path: {pin.relative_path}")
        verified[pin.relative_path] = (verify_file(root, pin), pin.sha256)
    return verified


def verify_release_artifacts(
    lock: Mapping[str, Any],
    *,
    project_roots: Mapping[str, str | Path],
    dependency_roots: Mapping[str, str | Path],
) -> dict[str, dict[str, str]]:
    """Verify all locked files and return portable, relative evidence."""
    evidence: dict[str, dict[str, str]] = {}
    for section_name, roots in (
        ("project_models", project_roots),
        ("base_dependencies", dependency_roots),
    ):
        entries = lock.get(section_name)
        if not isinstance(entries, dict):
            raise ArtifactError(f"model lock is missing {section_name}")
        for name, entry in entries.items():
            if name not in roots:
                raise ArtifactError(f"no local root supplied for {section_name}.{name}")
            verified = _verified_locked_pins(roots[name], entry)
            evidence[f"{section_name}.{name}"] = {
                relative: digest for relative, (_, digest) in verified.items()
            }
    return evidence
