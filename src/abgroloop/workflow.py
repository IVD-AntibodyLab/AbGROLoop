from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping

from .adapters.abranklift import AbRankLiftAdapter
from .adapters.acrrank import ACRRankAdapter
from .adapters.selabgen import SelAbGenAdapter
from .errors import DeploymentGateError

class Workflow:
    def __init__(self, config: Mapping[str, Any]):
        self.config = config

    def _records_from_generation(self, generated: Path, destination: Path, object_id: str) -> Path:
        records = destination / "records.csv"
        with generated.open("r", encoding="utf-8-sig", newline="") as source:
            rows = list(csv.DictReader(source))
        with records.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["object_id", "record_id", "antigen_sequence", "VH", "VL"]); writer.writeheader()
            for index, row in enumerate(rows, 1):
                writer.writerow({"object_id": object_id, "record_id": f"sel_{index:06d}", **{key: row[key] for key in ("antigen_sequence", "VH", "VL")}})
        return records

    def run(self, *, sequence_file: str | Path | None = None, records_file: str | Path | None = None, output_dir: str | Path = "run_output") -> dict[str, Any]:
        mode = self.config["mode"]; output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
        if mode in ("full_loop", "optimize_existing"):
            AbRankLiftAdapter(self.config.get("runtime", {}).get("abranklift", {})).require_unlocked()
        generated = None; ranked = None
        if mode in ("generate", "generate_rank", "full_loop"):
            if sequence_file is None: raise ValueError("sequence_file is required")
            generated = SelAbGenAdapter(self.config["runtime"]["selabgen"]).run(sequence_file, output / "selabgen")
        if mode in ("generate_rank", "rank_existing"):
            records = records_file or self._records_from_generation(generated, output, self.config.get("input", {}).get("object_id", "target_001"))
            ranked = ACRRankAdapter(self.config["runtime"]["acrrank"]).run(records, output / "acrrank")
        result = {"mode": mode, "status": "completed", "generated_csv": str(generated) if generated else None, "rankings_csv": str(ranked) if ranked else None}
        (output / "run_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return result
