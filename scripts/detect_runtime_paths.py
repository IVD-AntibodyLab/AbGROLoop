from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""): h.update(block)
    return h.hexdigest()

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase2-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.phase2_root.resolve()
    candidates = [Path(os.environ["ABGROLOOP_SEL_PYTHON"])] if os.environ.get("ABGROLOOP_SEL_PYTHON") else []
    candidates.append(Path(shutil.which("python3") or ""))
    result = {"schema": "abgroloop.runtime_paths_private.v1", "upload_allowed": False, "attestation": "not_an_attestation; builder preflight is authoritative", "phase2_root": str(root), "python_candidates": [str(p) for p in candidates if str(p) and p.is_file()]}
    result["selabgen_runner"] = str(root / "01_GitHub_Workspace_REVIEW_REQUIRED/AbGROLoop/upstream_review/SelAbGen/canonical_inference/magepro_single100/generate_single.py")
    result["acrrank_runner"] = str(root / "01_GitHub_Workspace_REVIEW_REQUIRED/AbGROLoop/upstream_review/ACRRank/canonical_application/predict_rankings.py")
    result["abranklift_package_root"] = str(root / "01_GitHub_Workspace_REVIEW_REQUIRED/AbGROLoop/upstream_review/AbRankLift/frozen_daem_ranklift_0_3_2/src")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0

if __name__ == "__main__": raise SystemExit(main())
