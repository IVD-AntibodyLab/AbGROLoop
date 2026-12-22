from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping

from ..errors import DeploymentGateError
from .common import expand_path, run_checked, verify_sha256

AA = set("ACDEFGHIKLMNPQRSTVWY")

def read_sequence(path: str | Path) -> str:
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    if any(line.strip().startswith(">") for line in lines):
        headers = [i for i, line in enumerate(lines) if line.strip().startswith(">")]
        if len(headers) != 1:
            raise DeploymentGateError("SelAbGen expects one plain sequence or one-entry FASTA")
        lines = lines[headers[0] + 1:]
    sequence = "".join("".join(lines).split()).upper()
    if not sequence or set(sequence) - AA or not 50 <= len(sequence) <= 299:
        raise DeploymentGateError("SelAbGen requires standard AA antigen length 50-299")
    return sequence

class SelAbGenAdapter:
    def __init__(self, settings: Mapping[str, Any]):
        self.settings = settings

    def run(self, sequence_file: str | Path, output_dir: str | Path) -> Path:
        if not self.settings.get("allow_private_mirror", False):
            raise DeploymentGateError("canonical SelAbGen pins absolute base/training paths; build and attest a private runtime mirror before execution")
        if not self.settings.get("runtime_mirror_manifest"):
            raise DeploymentGateError("SelAbGen runtime_mirror_manifest is required")
        attestation = require_attestation(self.settings["runtime_mirror_manifest"], "abgroloop.selabgen_runtime_mirror.v1", ("pins_sha256", "adapter_sha256", "base_inventory_verified", "runner_sha256"))
        if attestation["adapter_sha256"] != self.settings["adapter_weight_sha256"] or attestation["base_inventory_verified"] is not True:
            raise DeploymentGateError("SelAbGen runtime mirror attestation does not match the locked adapter/base inventory")
        sequence_path = expand_path(sequence_file)
        python = expand_path(self.settings["python_executable"])
        runner = expand_path(self.settings["runner"])
        weight = expand_path(self.settings["adapter_weight"])
        if not sequence_path.is_file() or not python.is_file() or not runner.is_file():
            raise DeploymentGateError("SelAbGen runtime path is missing")
        read_sequence(sequence_path)
        verify_sha256(weight, self.settings["adapter_weight_sha256"])
        raw_draws = int(self.settings.get("raw_draws", 100))
        if raw_draws != 100:
            raise DeploymentGateError("reviewed SelAbGen runner accepts exactly 100 raw draws")
        destination = expand_path(output_dir); destination.mkdir(parents=True, exist_ok=True)
        run_checked([str(python), str(runner), "--sequence-file", str(sequence_path), "--samples", "100", "--output-dir", str(destination)], cwd=runner.parent, log_path=destination / "abgroloop_selabgen.log")
        result = destination / "MAGE_Pro_sequences.csv"
        if not result.is_file():
            raise DeploymentGateError(f"SelAbGen output is missing: {result}")
        with result.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows or not {"antigen_sequence", "VH", "VL"}.issubset(rows[0]):
            raise DeploymentGateError("SelAbGen output schema is invalid")
        return result
