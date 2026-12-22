from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping

from ..errors import DeploymentGateError
from .common import expand_path, run_checked, verify_sha256

class ACRRankAdapter:
    def __init__(self, settings: Mapping[str, Any]):
        self.settings = settings

    def preflight(self) -> None:
        if not self.settings.get("allow_hardened_runtime", False):
            raise DeploymentGateError("ACRRank runtime must pass the zip-extraction hardening review before execution")
        if not self.settings.get("runtime_mirror_manifest"):
            raise DeploymentGateError("ACRRank runtime_mirror_manifest is required")
        attestation = require_attestation(self.settings["runtime_mirror_manifest"], "abgroloop.acrrank_runtime_mirror.v1", ("safe_extract_test", "archive_sha256", "archive_member_audit_sha256", "runner_sha256"))
        if attestation["safe_extract_test"] != "pass" or attestation["archive_sha256"] != self.settings.get("archive_sha256"):
            raise DeploymentGateError("ACRRank runtime mirror attestation does not prove safe extraction of the locked archive")

    def run(self, records_csv: str | Path, output_dir: str | Path) -> Path:
        self.preflight()
        records = expand_path(records_csv); python = expand_path(self.settings["python_executable"]); runner = expand_path(self.settings["runner"])
        checkpoint = expand_path(self.settings["checkpoint"])
        if not records.is_file() or not python.is_file() or not runner.is_file():
            raise DeploymentGateError("ACRRank runtime path is missing")
        verify_sha256(checkpoint, self.settings["checkpoint_sha256"])
        receipt = expand_path(self.settings["receipt"])
        if not receipt.is_file():
            raise DeploymentGateError("ACRRank checkpoint receipt is missing")
        try:
            receipt_data = json.loads(receipt.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DeploymentGateError(f"ACRRank checkpoint receipt is unreadable: {exc}") from exc
        if receipt_data.get("checkpoint_sha256") != self.settings["checkpoint_sha256"]:
            raise DeploymentGateError("ACRRank receipt checkpoint SHA-256 disagrees with the locked checkpoint")
        with records.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        required = {"object_id", "record_id", "antigen_sequence", "VH", "VL"}
        if not rows or not required.issubset(rows[0]):
            raise DeploymentGateError("ACRRank records require object_id, record_id, antigen_sequence, VH, VL")
        groups: dict[str, list[str]] = {}; antigens: dict[str, str] = {}
        for row in rows:
            object_id = row["object_id"]; groups.setdefault(object_id, []).append(row["record_id"])
            if object_id in antigens and antigens[object_id] != row["antigen_sequence"]:
                raise DeploymentGateError(f"different antigens in ACRRank object {object_id}")
            antigens[object_id] = row["antigen_sequence"]
        if any(len(ids) < 2 for ids in groups.values()):
            raise DeploymentGateError("ACRRank requires at least two records per object")
        destination = expand_path(output_dir); destination.mkdir(parents=True, exist_ok=True)
        command = [str(python), str(runner), "--records", str(records), "--output-dir", str(destination), "--checkpoint-dir", str(checkpoint.parent)]
        if self.settings.get("pair_mode") == "all": command.extend(["--pair-mode", "all"])
        for key, flag in (("data_root", "--data-root"), ("feature_cache", "--feature-cache"), ("antigen_model", "--antigen-model"), ("heavy_model", "--heavy-model"), ("light_model", "--light-model")):
            if self.settings.get(key): command.extend([flag, str(expand_path(self.settings[key]))])
        run_checked(command, cwd=runner.parent, log_path=destination / "abgroloop_acrrank.log")
        result = destination / "rankings.csv"
        if not result.is_file():
            raise DeploymentGateError(f"ACRRank output is missing: {result}")
        return result
