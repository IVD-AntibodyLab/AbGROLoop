from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Mapping, Sequence

from ..errors import DeploymentGateError

def expand_path(value: str | os.PathLike[str]) -> Path:
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    if "${" in expanded:
        raise DeploymentGateError(f"unresolved runtime placeholder: {value}")
    return Path(expanded).resolve()

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def verify_sha256(path: Path, expected: str) -> None:
    if not path.is_file():
        raise DeploymentGateError(f"missing locked artifact: {path}")
    observed = sha256_file(path)
    if observed != expected:
        raise DeploymentGateError(f"SHA-256 mismatch for {path}: expected {expected}, observed {observed}")

def require_attestation(path_value: str, schema: str, required: tuple[str, ...]) -> dict:
    path = expand_path(path_value)
    if not path.is_file():
        raise DeploymentGateError(f"runtime attestation is missing: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DeploymentGateError(f"runtime attestation is unreadable: {exc}") from exc
    if value.get("schema") != schema or value.get("status") != "VERIFIED":
        raise DeploymentGateError(f"runtime attestation is not VERIFIED with schema {schema}")
    missing = [key for key in required if key not in value]
    if missing:
        raise DeploymentGateError(f"runtime attestation is missing fields: {', '.join(missing)}")
    return value

def run_checked(command: Sequence[str], *, cwd: Path, log_path: Path, env: Mapping[str, str] | None = None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = subprocess.run(list(command), cwd=str(cwd), env=dict(env) if env else None, shell=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    except OSError as exc:
        raise DeploymentGateError(f"could not start external runner: {exc}") from exc
    log_path.write_text(result.stdout, encoding="utf-8")
    if result.returncode != 0:
        raise DeploymentGateError(f"external runner exited with code {result.returncode}; see {log_path}")
