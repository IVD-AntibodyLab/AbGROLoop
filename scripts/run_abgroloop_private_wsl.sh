#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

# AbGROLoop private modular runner.
# This script is intentionally private: it exposes the five application modes
# over the reviewed SelAbGen, ACRRank, and AbRankLift runtimes, but it never
# uploads weights/results and never changes the older release workspace.
SCRIPT_VERSION="2026-12-23.private-modular-runner.v6"

usage() {
  cat <<'EOF'
Usage:
  ABGROLOOP_ALLOW_PRIVATE_CLOSED_LOOP=1 bash run_abgroloop_private_closed_loop_wsl.sh \
    --mode full_loop --sequence-file /path/to/target.fasta [options]

  ABGROLOOP_ALLOW_PRIVATE_CLOSED_LOOP=1 bash run_abgroloop_private_closed_loop_wsl.sh \
    --mode rank_existing --records-file /path/to/candidates.csv [options]

Options:
  --mode MODE                generate|generate_rank|full_loop|rank_existing|optimize_existing
                             (default: full_loop, for v5 command compatibility).
  --sequence-file PATH       One-entry FASTA/plain amino-acid file (50-299 AA).
                             Required by generate/generate_rank/full_loop.
  --records-file PATH        CSV with object_id,record_id,antigen_sequence,VH,VL.
                             Required by rank_existing/optimize_existing.
  --technical-fixture        Use a 100-AA synthetic sequence for a software-only test.
  --iterations N             AbGROLoop outer iterations (default: 3).
  --optimize-percent N       Bottom percentage sent to AbRankLift (default: 50; allowed: 1-100).
  --final-top-percent N      Final-round percentage (default: 50; allowed: 1-100).
  --persistent-top-percent N Require this percentage at every outer-round ranking (default: 50; allowed: 1-100).
  --retention-rule RULE      final_round|persistent|both|either (default: persistent).
  --final-top-k N            Retain exactly N final candidates; caps the selected set.
  --ranking-batch-size N     ACRRank inference batch size (default: 64).
  --max-initial-candidates N Limit initial SelAbGen rows (default: 8; 0 = all).
                             User-record modes default to all unless explicitly set.
  --output-dir PATH          New output directory; default is a timestamped private path.
  --help                     Show this message.

SelAbGen's reviewed runner is fixed at 100 raw draws. The candidate limit only
controls how many accepted rows enter the closed loop; it does not alter the
SelAbGen contract.
EOF
}

MODE="full_loop"
SEQUENCE_FILE=""
RECORDS_FILE=""
REQUESTED_OUTPUT_DIR=""
TECHNICAL_FIXTURE=0
ITERATIONS=3
OPTIMIZE_PERCENT=50
FINAL_TOP_PERCENT=50
PERSISTENT_TOP_PERCENT=50
RETENTION_RULE="persistent"
FINAL_TOP_K=0
RANKING_BATCH_SIZE=64
# SelAbGen still performs its reviewed 100 raw draws.  Limiting the number of
# accepted rows entering the iterative loop avoids reloading the three ACRRank
# encoders once per parent by default.  Pass 0 explicitly to process all rows.
MAX_INITIAL=8
MAX_INITIAL_EXPLICIT=0

while (($#)); do
  case "$1" in
    --mode)
      (($# >= 2)) || { echo "[AbGROLoop] --mode requires a value" >&2; exit 2; }
      MODE=$2; shift 2 ;;
    --sequence-file)
      (($# >= 2)) || { echo "[AbGROLoop] --sequence-file requires a path" >&2; exit 2; }
      SEQUENCE_FILE=$2; shift 2 ;;
    --records-file)
      (($# >= 2)) || { echo "[AbGROLoop] --records-file requires a path" >&2; exit 2; }
      RECORDS_FILE=$2; shift 2 ;;
    --technical-fixture) TECHNICAL_FIXTURE=1; shift ;;
    --iterations)
      (($# >= 2)) || { echo "[AbGROLoop] --iterations requires an integer" >&2; exit 2; }
      ITERATIONS=$2; shift 2 ;;
    --optimize-percent)
      (($# >= 2)) || { echo "[AbGROLoop] --optimize-percent requires 0-100" >&2; exit 2; }
      OPTIMIZE_PERCENT=$2; shift 2 ;;
    --final-top-percent)
      (($# >= 2)) || { echo "[AbGROLoop] --final-top-percent requires 0-100" >&2; exit 2; }
      FINAL_TOP_PERCENT=$2; shift 2 ;;
    --persistent-top-percent)
      (($# >= 2)) || { echo "[AbGROLoop] --persistent-top-percent requires 1-100" >&2; exit 2; }
      PERSISTENT_TOP_PERCENT=$2; shift 2 ;;
    --retention-rule)
      (($# >= 2)) || { echo "[AbGROLoop] --retention-rule requires final_round, persistent, both, or either" >&2; exit 2; }
      RETENTION_RULE=$2; shift 2 ;;
    --final-top-k)
      (($# >= 2)) || { echo "[AbGROLoop] --final-top-k requires a non-negative integer" >&2; exit 2; }
      FINAL_TOP_K=$2; shift 2 ;;
    --max-initial-candidates)
      (($# >= 2)) || { echo "[AbGROLoop] --max-initial-candidates requires a non-negative integer" >&2; exit 2; }
      MAX_INITIAL=$2; MAX_INITIAL_EXPLICIT=1; shift 2 ;;
    --ranking-batch-size)
      (($# >= 2)) || { echo "[AbGROLoop] --ranking-batch-size requires a positive integer" >&2; exit 2; }
      RANKING_BATCH_SIZE=$2; shift 2 ;;
    --output-dir)
      (($# >= 2)) || { echo "[AbGROLoop] --output-dir requires a path" >&2; exit 2; }
      REQUESTED_OUTPUT_DIR=$2; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "[AbGROLoop] unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "${ABGROLOOP_ALLOW_PRIVATE_CLOSED_LOOP:-0}" != "1" ]]; then
  echo "[AbGROLoop] Refusing private model inference without explicit authorization." >&2
  echo "[AbGROLoop] Set ABGROLOOP_ALLOW_PRIVATE_CLOSED_LOOP=1 explicitly." >&2
  exit 2
fi

case "$MODE" in
  generate|generate_rank|full_loop)
    [[ -z "$RECORDS_FILE" ]] || { echo "[AbGROLoop] --records-file is only valid for user-record modes" >&2; exit 2; }
    if ((TECHNICAL_FIXTURE == 1)) && [[ -n "$SEQUENCE_FILE" ]]; then
      echo "[AbGROLoop] choose either --sequence-file or --technical-fixture, not both" >&2
      exit 2
    fi
    if ((TECHNICAL_FIXTURE == 0)) && [[ -z "$SEQUENCE_FILE" ]]; then
      echo "[AbGROLoop] $MODE requires --sequence-file or explicitly --technical-fixture" >&2
      exit 2
    fi
    ;;
  rank_existing|optimize_existing)
    ((TECHNICAL_FIXTURE == 0)) || { echo "[AbGROLoop] --technical-fixture is not valid for $MODE" >&2; exit 2; }
    [[ -z "$SEQUENCE_FILE" ]] || { echo "[AbGROLoop] --sequence-file is not valid for $MODE" >&2; exit 2; }
    [[ -n "$RECORDS_FILE" ]] || { echo "[AbGROLoop] $MODE requires --records-file" >&2; exit 2; }
    if ((MAX_INITIAL_EXPLICIT == 1 && MAX_INITIAL != 0)); then
      echo "[AbGROLoop] --max-initial-candidates applies only to SelAbGen modes; user-record modes process the supplied table" >&2
      exit 2
    fi
    MAX_INITIAL=0
    ;;
  *)
    echo "[AbGROLoop] --mode must be generate, generate_rank, full_loop, rank_existing, or optimize_existing" >&2
    exit 2
    ;;
esac

for value_name in ITERATIONS OPTIMIZE_PERCENT FINAL_TOP_PERCENT PERSISTENT_TOP_PERCENT FINAL_TOP_K MAX_INITIAL RANKING_BATCH_SIZE; do
  value=${!value_name}
  [[ "$value" =~ ^[0-9]+$ ]] || { echo "[AbGROLoop] $value_name must be a non-negative integer" >&2; exit 2; }
done
((ITERATIONS >= 1)) || { echo "[AbGROLoop] --iterations must be >= 1" >&2; exit 2; }
((OPTIMIZE_PERCENT >= 1 && OPTIMIZE_PERCENT <= 100 && FINAL_TOP_PERCENT >= 1 && FINAL_TOP_PERCENT <= 100 && PERSISTENT_TOP_PERCENT >= 1 && PERSISTENT_TOP_PERCENT <= 100)) || { echo "[AbGROLoop] percentage parameters must be 1-100" >&2; exit 2; }
((RANKING_BATCH_SIZE >= 1)) || { echo "[AbGROLoop] --ranking-batch-size must be >= 1" >&2; exit 2; }
case "$RETENTION_RULE" in
  final_round|persistent|both|either) ;;
  *) echo "[AbGROLoop] --retention-rule must be final_round, persistent, both, or either" >&2; exit 2 ;;
esac
if [[ "$MODE" == "generate" ]]; then
  ((MAX_INITIAL == 0 || (MAX_INITIAL >= 1 && MAX_INITIAL <= 100))) || { echo "[AbGROLoop] --max-initial-candidates must be 0 or 1-100 for generate" >&2; exit 2; }
else
  ((MAX_INITIAL == 0 || (MAX_INITIAL >= 2 && MAX_INITIAL <= 100))) || { echo "[AbGROLoop] --max-initial-candidates must be 0 or 2-100" >&2; exit 2; }
fi

for required_env in ABGROLOOP_RUNTIME_ROOT ABGROLOOP_MIRROR_ROOT ABGROLOOP_RELEASE_ROOT ABGROLOOP_ACR_DATA_ROOT; do
  [[ -n "${!required_env:-}" ]] || {
    echo "[AbGROLoop] required environment variable is not set: $required_env" >&2
    exit 2
  }
done
RUNTIME_ROOT="$ABGROLOOP_RUNTIME_ROOT"
MIRROR_ROOT="$ABGROLOOP_MIRROR_ROOT"
RELEASE_ROOT="$ABGROLOOP_RELEASE_ROOT"
RUNTIME_PYTHON="${ABGROLOOP_RUNTIME_PYTHON:-${ABGROLOOP_SEL_PYTHON:-}}"
[[ -n "$RUNTIME_PYTHON" ]] || {
  echo "[AbGROLoop] set ABGROLOOP_RUNTIME_PYTHON to the reviewed Python executable" >&2
  exit 2
}
ACTIVATION_HELPER="$RUNTIME_ROOT/activate_abgroloop_runtime.sh"
SEL_WRAPPER="$MIRROR_ROOT/selabgen/run_selabgen_private.sh"
ACR_WRAPPER="$MIRROR_ROOT/acrrank/canonical_application/run_predict.sh"
ABR_PACKAGE_ROOT="$RELEASE_ROOT/01_GitHub_Workspace_REVIEW_REQUIRED/AbGROLoop/upstream_review/AbRankLift/frozen_daem_ranklift_0_3_2/src"
ABRANKLIFT_DIR="$RELEASE_ROOT/02_HuggingFace_Candidates_PRIVATE/abranklift"
ABR_MODEL="$ABRANKLIFT_DIR/daem_ranklift_model.pt"
ABR_MANIFEST="$ABRANKLIFT_DIR/daem_ranklift_manifest.json"
ACR_CHECKPOINT_DIR="$RELEASE_ROOT/02_HuggingFace_Candidates_PRIVATE/acrrank-r17.1-conditioned"
SEL_ARTIFACT_DIR="$RELEASE_ROOT/02_HuggingFace_Candidates_PRIVATE/selabgen"
SEL_ADAPTER="$SEL_ARTIFACT_DIR/adapter_model.pt"
DATA_ROOT="$ABGROLOOP_ACR_DATA_ROOT"
EXPECTED_SEL_ADAPTER_SHA256="a085e4046060c503f44bca0672d75634d0558b7b3b28f2e6f299dfd2965acaa1"
EXPECTED_ABR_MODEL_SHA256="317df6d3240739737cce452b3dcf962a8fb03690242d14282e0b9ea5656fb636"
EXPECTED_ABR_MANIFEST_SHA256="7fb86d2245ca489ce8a981b1af594dbad30166622a2675b3f62052d3f9a0e45e"
EXPECTED_ACR_CHECKPOINT_SHA256="1301dbc39249a72b515bed6351bea4d2a00d84dc7ab73ea9818a1767d4dd4b43"
EXPECTED_ACR_RECEIPT_SHA256="9c0e9cc75e8eeeed77e2d3aaf0c0e25f13408184ab4b9f436f3691c4a2f965ab"

required_paths=("$RUNTIME_PYTHON" "$ACTIVATION_HELPER")
case "$MODE" in
  generate)
    required_paths+=("$SEL_WRAPPER" "$SEL_ADAPTER") ;;
  generate_rank)
    required_paths+=("$SEL_WRAPPER" "$SEL_ADAPTER" "$ACR_WRAPPER"
      "$ACR_CHECKPOINT_DIR/final_residue_rank31.pt" "$ACR_CHECKPOINT_DIR/residue_final31.json") ;;
  rank_existing)
    required_paths+=("$ACR_WRAPPER" "$ACR_CHECKPOINT_DIR/final_residue_rank31.pt"
      "$ACR_CHECKPOINT_DIR/residue_final31.json") ;;
  full_loop)
    required_paths+=("$SEL_WRAPPER" "$SEL_ADAPTER" "$ACR_WRAPPER"
      "$ABR_PACKAGE_ROOT/daem_ranklift/model.py" "$ABR_PACKAGE_ROOT/daem_ranklift/mutations.py"
      "$ABR_PACKAGE_ROOT/daem_ranklift/external_validation.py" "$ABR_PACKAGE_ROOT/daem_ranklift/external_deployment.py"
      "$ABR_MODEL" "$ABR_MANIFEST" "$ACR_CHECKPOINT_DIR/final_residue_rank31.pt"
      "$ACR_CHECKPOINT_DIR/residue_final31.json") ;;
  optimize_existing)
    required_paths+=("$ACR_WRAPPER"
      "$ABR_PACKAGE_ROOT/daem_ranklift/model.py" "$ABR_PACKAGE_ROOT/daem_ranklift/mutations.py"
      "$ABR_PACKAGE_ROOT/daem_ranklift/external_validation.py" "$ABR_PACKAGE_ROOT/daem_ranklift/external_deployment.py"
      "$ABR_MODEL" "$ABR_MANIFEST" "$ACR_CHECKPOINT_DIR/final_residue_rank31.pt"
      "$ACR_CHECKPOINT_DIR/residue_final31.json") ;;
esac
for required in "${required_paths[@]}"; do
  [[ -f "$required" ]] || { echo "[AbGROLoop] missing required private runtime path: $required" >&2; exit 3; }
done
[[ -x "$RUNTIME_PYTHON" ]] || { echo "[AbGROLoop] Python is not executable: $RUNTIME_PYTHON" >&2; exit 3; }

check_sha256() {
  local expected=$1
  local path=$2
  local observed
  observed=$(sha256sum "$path" | awk '{print $1}')
  [[ "$observed" == "$expected" ]] || {
    echo "[AbGROLoop] SHA-256 mismatch: $path" >&2
    echo "[AbGROLoop] expected=$expected observed=$observed" >&2
    exit 3
  }
}
case "$MODE" in
  generate|generate_rank|full_loop)
    check_sha256 "$EXPECTED_SEL_ADAPTER_SHA256" "$SEL_ADAPTER" ;;
esac
case "$MODE" in
  generate_rank|rank_existing|full_loop|optimize_existing)
    check_sha256 "$EXPECTED_ACR_CHECKPOINT_SHA256" "$ACR_CHECKPOINT_DIR/final_residue_rank31.pt"
    check_sha256 "$EXPECTED_ACR_RECEIPT_SHA256" "$ACR_CHECKPOINT_DIR/residue_final31.json" ;;
esac
case "$MODE" in
  full_loop|optimize_existing)
    check_sha256 "$EXPECTED_ABR_MODEL_SHA256" "$ABR_MODEL"
    check_sha256 "$EXPECTED_ABR_MANIFEST_SHA256" "$ABR_MANIFEST" ;;
esac

# The helper pins the reviewed SelAbGen/ACRRank paths and offline behavior.
# It is sourced only after the required files have been checked.
# shellcheck disable=SC1090
source "$ACTIVATION_HELPER"
export ABGROLOOP_SEL_PYTHON="$RUNTIME_PYTHON"
export STAGE32_PYTHON="$RUNTIME_PYTHON"
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
# Keep the reviewed runtime hermetic even when the invoking shell has a
# user/site Python override or a startup hook configured.
unset PYTHONPATH PYTHONHOME BASH_ENV ENV
export PYTHONPATH=

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
if [[ -n "$REQUESTED_OUTPUT_DIR" ]]; then
  OUT="$REQUESTED_OUTPUT_DIR"
  [[ ! -e "$OUT" && ! -L "$OUT" ]] || { echo "[AbGROLoop] --output-dir must not already exist: $OUT" >&2; exit 3; }
else
  OUTPUT_ROOT="${ABGROLOOP_OUTPUT_ROOT:-$PWD}"
  [[ -d "$OUTPUT_ROOT" && ! -L "$OUTPUT_ROOT" ]] || { echo "[AbGROLoop] output root must be an existing non-symlink directory: $OUTPUT_ROOT" >&2; exit 3; }
  OUT="$OUTPUT_ROOT/AbGROLoop_Private_${MODE}_${STAMP}_$$"
fi
mkdir -- "$OUT"
FAILURE_MARKER="$OUT/PRIVATE_CLOSED_LOOP_FAILED.txt"
on_failure() {
  code=$?
  {
    echo "status=FAILED"
    echo "script_version=$SCRIPT_VERSION"
    echo "returncode=$code"
    echo "output_dir=$OUT"
    echo "no_upload_performed=true"
  } > "$FAILURE_MARKER" || true
  exit "$code"
}
trap on_failure ERR

INPUT="$OUT/input.fasta"
INPUT_RECORDS="$OUT/input_records.csv"
TECHNICAL_FLAG=false
case "$MODE" in
  generate|generate_rank|full_loop)
    if ((TECHNICAL_FIXTURE == 1)); then
      printf '>technical_fixture\nACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n' > "$INPUT"
      TECHNICAL_FLAG=true
    else
      [[ -f "$SEQUENCE_FILE" && ! -L "$SEQUENCE_FILE" ]] || { echo "[AbGROLoop] sequence file must be a regular non-symlink file: $SEQUENCE_FILE" >&2; exit 3; }
      cp -- "$SEQUENCE_FILE" "$INPUT"
    fi
    ;;
  rank_existing|optimize_existing)
    [[ -f "$RECORDS_FILE" && ! -L "$RECORDS_FILE" ]] || { echo "[AbGROLoop] records file must be a regular non-symlink file: $RECORDS_FILE" >&2; exit 3; }
    cp -- "$RECORDS_FILE" "$INPUT_RECORDS"
    ;;
esac

echo "[AbGROLoop] private output: $OUT"
echo "[AbGROLoop] mode: $MODE"
case "$MODE" in
  generate|generate_rank|full_loop)
    echo "[AbGROLoop] running SelAbGen (100 reviewed raw draws)"
    mkdir -- "$OUT/selabgen"
    bash "$SEL_WRAPPER" --sequence-file "$INPUT" --samples 100 --output-dir "$OUT/selabgen" \
      > "$OUT/selabgen.log" 2>&1
    ;;
esac

echo "[AbGROLoop] running $MODE application workflow"
"$RUNTIME_PYTHON" - "$OUT" "$RUNTIME_PYTHON" "$ABR_PACKAGE_ROOT" "$ABR_MODEL" "$ABR_MANIFEST" \
  "$ACR_WRAPPER" "$ACR_CHECKPOINT_DIR" "$DATA_ROOT" "$MIRROR_ROOT" \
  "$ITERATIONS" "$OPTIMIZE_PERCENT" "$FINAL_TOP_PERCENT" "$PERSISTENT_TOP_PERCENT" "$RETENTION_RULE" "$FINAL_TOP_K" "$RANKING_BATCH_SIZE" "$MAX_INITIAL" "$TECHNICAL_FLAG" \
  "$SCRIPT_VERSION" "$MODE" "$SEL_ADAPTER" <<'PY_RUNNER'
from __future__ import annotations

import csv
from functools import lru_cache
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Mapping


out = Path(sys.argv[1]).resolve()
python = Path(sys.argv[2]).resolve()
abr_package_root = Path(sys.argv[3]).resolve()
abr_model = Path(sys.argv[4]).resolve()
abr_manifest = Path(sys.argv[5]).resolve()
acr_wrapper = Path(sys.argv[6]).resolve()
acr_checkpoint_dir = Path(sys.argv[7]).resolve()
data_root = Path(sys.argv[8]).resolve()
mirror_root = Path(sys.argv[9]).resolve()
iterations = int(sys.argv[10])
optimize_percent = int(sys.argv[11])
final_top_percent = int(sys.argv[12])
persistent_top_percent = int(sys.argv[13])
retention_rule = sys.argv[14]
final_top_k = int(sys.argv[15])
ranking_batch_size = int(sys.argv[16])
max_initial = int(sys.argv[17])
technical_fixture = sys.argv[18].lower() == "true"
script_version = sys.argv[19]
mode = sys.argv[20]
sel_adapter = Path(sys.argv[21]).resolve()

AA = set("ACDEFGHIKLMNPQRSTVWY")
object_id = "target_001"
EXPECTED_ABR_MUTATIONS_SHA256 = "f90039a0fc12f58fe4500a6785e654aa15cbe0ac2f6b63214ec80b9c5e1960f3"
EXPECTED_DERIVED_MUTATIONS_SHA256 = "d796f8f6f738ad92a94be2c4bfe2d09759df5a0729243abd1a28a64d99067ed3"

# These two sequences are the reviewed ACRRank synthetic-contract antibody
# controls.  They are used only when --technical-fixture has fewer than two
# AbNumber/IMGT-numberable SelAbGen rows; real antigen runs never use them.
TECHNICAL_CONTROL_PAIRS = (
    (
        "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCARWGQGTLVTVSS",
        "DIQMTQSPSSLSASVGDRVTITCRASQGISNYLAWYQQKPGKAPKLLIYAASTLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQYNSYPYTFGQGTKLEIK",
    ),
    (
        "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCARWGQGTLVTVSA",
        "DIQMTQSPSSLSASVGDRVTITCRASQGISNYLAWYQQKPGKAPKLLIYAASTLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQYNSPYTFGQGTKLEIK",
    ),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_abranklift_anarcii_source() -> dict[str, Any]:
    """Derive a private AbRankLift source copy that uses the installed ANARCII backend."""
    global abr_package_root

    original_root = abr_package_root
    original_mutations = original_root / "daem_ranklift" / "mutations.py"
    observed_sha256 = sha256(original_mutations)
    if observed_sha256 != EXPECTED_ABR_MUTATIONS_SHA256:
        raise RuntimeError(
            "refusing to patch an unreviewed AbRankLift mutations.py: "
            f"expected={EXPECTED_ABR_MUTATIONS_SHA256} observed={observed_sha256}"
        )

    derived_root = out / "private_runtime_patch" / "abranklift_anarcii_src"
    derived_package = derived_root / "daem_ranklift"
    derived_root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(original_root / "daem_ranklift", derived_package)
    derived_mutations = derived_package / "mutations.py"

    source = derived_mutations.read_text(encoding="utf-8")
    old = """    result: dict[str, list[bool]] = {}\n    for chain, sequence in ((\"H\", vh), (\"L\", vl)):\n        numbered = Chain(sequence, scheme=scheme)\n"""
    new = """    # AbNumber 0.4.4 defaults to legacy ANARCI 1.0 unless the\n    # installed ANARCII 2.x backend is selected explicitly.  Number the H/L\n    # pair in one batch so the ANARCII model is loaded only once per parent.\n    numbered_by_chain, numbering_errors = Chain.batch(\n        {\"H\": vh, \"L\": vl}, scheme=scheme, use_anarcii=True\n    )\n    if numbering_errors:\n        raise ValueError(f\"ANARCII numbering failed: {numbering_errors}\")\n    result: dict[str, list[bool]] = {}\n    for chain, sequence in ((\"H\", vh), (\"L\", vl)):\n        numbered = numbered_by_chain.get(chain)\n        if numbered is None:\n            raise ValueError(f\"ANARCII returned no numbered {chain} chain\")\n"""
    if source.count(old) != 1:
        raise RuntimeError("the reviewed AbRankLift AbNumber call site was not found exactly once")
    patched = source.replace(old, new, 1)
    compile(patched, str(derived_mutations), "exec")
    derived_mutations.write_text(patched, encoding="utf-8")
    derived_sha256 = sha256(derived_mutations)
    if derived_sha256 != EXPECTED_DERIVED_MUTATIONS_SHA256:
        raise RuntimeError(
            "derived AbRankLift mutations.py hash mismatch: "
            f"expected={EXPECTED_DERIVED_MUTATIONS_SHA256} observed={derived_sha256}"
        )

    abnumber_version = importlib.metadata.version("abnumber")
    anarcii_version = importlib.metadata.version("anarcii")
    if abnumber_version != "0.4.4" or anarcii_version != "2.0.5":
        raise RuntimeError(
            "reviewed antibody-numbering package versions changed: "
            f"abnumber={abnumber_version} anarcii={anarcii_version}"
        )

    abr_package_root = derived_root
    audit = {
        "schema": "abgroloop.abranklift_anarcii_private_patch.v1",
        "status": "READY_PRIVATE_DERIVED_SOURCE",
        "original_root": str(original_root),
        "derived_root": str(derived_root),
        "original_mutations_sha256": observed_sha256,
        "derived_mutations_sha256": derived_sha256,
        "abnumber_version": abnumber_version,
        "anarcii_version": anarcii_version,
        "numbering_backend": "ANARCII",
        "legacy_anarci_required": False,
        "original_source_modified": False,
        "upload_performed": False,
    }
    try:
        control_smoke: list[dict[str, int]] = []
        for control_index, (vh, vl) in enumerate(TECHNICAL_CONTROL_PAIRS, 1):
            print(
                f"[AbGROLoop] validating ANARCII control {control_index}/{len(TECHNICAL_CONTROL_PAIRS)}",
                flush=True,
            )
            masks = cached_masks_with_abnumber(vh, vl, scheme="imgt")
            if len(masks.get("H", [])) != len(vh) or not any(masks["H"]):
                raise RuntimeError(f"control {control_index} returned an invalid VH CDR mask")
            if len(masks.get("L", [])) != len(vl) or not any(masks["L"]):
                raise RuntimeError(f"control {control_index} returned an invalid VL CDR mask")
            control_smoke.append({
                "control_index": control_index,
                "vh_length": len(vh),
                "vl_length": len(vl),
                "vh_editable_positions": sum(bool(value) for value in masks["H"]),
                "vl_editable_positions": sum(bool(value) for value in masks["L"]),
            })
        audit["control_mask_smoke"] = control_smoke
    except Exception as error:
        audit["status"] = "FAILED_CONTROL_MASK_SMOKE"
        audit["error_type"] = type(error).__name__
        audit["error"] = str(error)
        (out / "abranklift_anarcii_patch.json").write_text(
            json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        raise
    (out / "abranklift_anarcii_patch.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[AbGROLoop] AbNumber backend: ANARCII {anarcii_version} "
        "(private derived AbRankLift source)",
        flush=True,
    )
    return audit


@lru_cache(maxsize=512)
def cached_masks_with_abnumber(vh: str, vl: str, scheme: str = "imgt") -> dict[str, list[bool]]:
    sys.path.insert(0, str(abr_package_root))
    from daem_ranklift.mutations import masks_with_abnumber

    return masks_with_abnumber(vh, vl, scheme=scheme)


def read_single_sequence(path: Path) -> str:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    headers = [index for index, line in enumerate(lines) if line.strip().startswith(">")]
    if len(headers) > 1:
        raise ValueError("the input must contain exactly one FASTA entry")
    if headers:
        if any(line.strip() for line in lines[: headers[0]]):
            raise ValueError("unexpected sequence content before FASTA header")
        lines = lines[headers[0] + 1 :]
    sequence = "".join("".join(line.split()) for line in lines).upper()
    if not sequence or set(sequence) - AA:
        raise ValueError("antigen input must contain only the 20 standard amino acids")
    if not 50 <= len(sequence) <= 299:
        raise ValueError(f"SelAbGen requires antigen length 50-299; observed {len(sequence)}")
    return sequence


def write_csv(path: Path, rows: list[Mapping[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def validate_sel_output(sel_dir: Path, antigen: str) -> list[dict[str, str]]:
    summary_path = sel_dir / "summary.json"
    generated_path = sel_dir / "MAGE_Pro_sequences.csv"
    if not summary_path.is_file() or not generated_path.is_file():
        raise FileNotFoundError("SelAbGen summary.json or MAGE_Pro_sequences.csv is missing")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "completed" or int(summary.get("completed_raw_draws", -1)) != 100:
        raise RuntimeError(f"SelAbGen did not complete the reviewed 100-draw contract: {summary}")
    rows = read_csv(generated_path)
    accepted: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        if set(row) < {"antigen_sequence", "VH", "VL"}:
            raise ValueError("SelAbGen output schema is missing antigen_sequence/VH/VL")
        if row["antigen_sequence"] != antigen:
            raise ValueError("SelAbGen output antigen does not match the requested input")
        vh, vl = row["VH"], row["VL"]
        if not vh or not vl or set(vh) - AA or set(vl) - AA:
            raise ValueError("SelAbGen emitted a noncanonical VH/VL row")
        if len(vh) > 510 or len(vl) > 510:
            raise ValueError("SelAbGen emitted a chain above the ACRRank 510-residue limit")
        key = (vh, vl)
        if key not in seen:
            seen.add(key)
            accepted.append({"antigen_sequence": antigen, "VH": vh, "VL": vl})
    if not accepted:
        raise RuntimeError("SelAbGen completed but emitted no unique accepted pairs")
    return accepted


def validate_existing_records(path: Path) -> list[dict[str, str]]:
    rows = read_csv(path)
    required = {"object_id", "record_id", "antigen_sequence", "VH", "VL"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(
            "records CSV requires object_id,record_id,antigen_sequence,VH,VL"
        )
    accepted: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    antigens: dict[str, str] = {}
    counts: dict[str, int] = {}
    seen_sequences: set[tuple[str, str, str]] = set()
    for row_number, row in enumerate(rows, 2):
        values = {key: row.get(key, "") for key in required}
        if any(value != value.strip() for value in values.values()):
            raise ValueError(f"records row {row_number} contains leading/trailing whitespace")
        object_value = values["object_id"]
        record_value = values["record_id"]
        antigen = values["antigen_sequence"]
        vh = values["VH"]
        vl = values["VL"]
        if not object_value or not record_value:
            raise ValueError(f"records row {row_number} has an empty object_id or record_id")
        if record_value in seen_ids:
            raise ValueError(f"duplicate record_id: {record_value}")
        if any(not sequence or set(sequence) - AA for sequence in (antigen, vh, vl)):
            raise ValueError(f"records row {row_number} contains an empty/noncanonical sequence")
        if len(antigen) > 2046 or len(vh) > 510 or len(vl) > 510:
            raise ValueError(f"records row {row_number} exceeds the ACRRank length contract")
        if object_value in antigens and antigens[object_value] != antigen:
            raise ValueError(f"object_id {object_value!r} contains different antigen sequences")
        sequence_key = (object_value, vh, vl)
        if sequence_key in seen_sequences:
            raise ValueError(f"object_id {object_value!r} contains duplicate VH/VL sequences")
        seen_ids.add(record_value)
        seen_sequences.add(sequence_key)
        antigens[object_value] = antigen
        counts[object_value] = counts.get(object_value, 0) + 1
        accepted.append({key: values[key] for key in ("object_id", "record_id", "antigen_sequence", "VH", "VL")})
    too_small = sorted(key for key, value in counts.items() if value < 2)
    if too_small:
        raise ValueError(f"ACRRank requires at least two records per object: {too_small}")
    return accepted


def prepare_numberable_rows(
    rows: list[dict[str, str]],
    antigen: str,
    *,
    allow_technical_controls: bool,
    fail_on_rejected: bool,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Validate IMGT numberability before optimization.

    Generated rows may be filtered. User-supplied optimization rows fail closed
    if any selected row is rejected, so user data are never silently discarded.
    Pinned controls are allowed only for the explicit software fixture.
    """
    valid: list[dict[str, str]] = []
    failures: list[dict[str, str]] = []
    scan_limit = len(rows) if max_initial == 0 else min(len(rows), max_initial)
    rows_to_scan = rows[:scan_limit]
    print(
        f"[AbGROLoop] validating {len(rows_to_scan)} SelAbGen candidates with AbNumber/ANARCII",
        flush=True,
    )
    for index, row in enumerate(rows_to_scan, 1):
        print(f"[AbGROLoop] numbering candidate {index}/{len(rows_to_scan)}", flush=True)
        try:
            cached_masks_with_abnumber(row["VH"], row["VL"], scheme="imgt")
        except Exception as error:
            failures.append({
                "row_index": str(index),
                "record_id": row.get("record_id", ""),
                "error_type": type(error).__name__,
                "error": str(error),
            })
        else:
            valid.append(row)

    fallback_rows: list[dict[str, str]] = []
    if allow_technical_controls and len(valid) < 2:
        existing = {(row["VH"], row["VL"]) for row in valid}
        for vh, vl in TECHNICAL_CONTROL_PAIRS:
            if len(valid) + len(fallback_rows) >= 2:
                break
            if (vh, vl) in existing:
                continue
            # Validate the controls through the same AbNumber path; never
            # fabricate a mask or infer CDRs by substring search.
            cached_masks_with_abnumber(vh, vl, scheme="imgt")
            fallback_rows.append({"antigen_sequence": antigen, "VH": vh, "VL": vl})

    prepared = valid + fallback_rows
    audit = {
        "schema": "abgroloop.optimization_numberability.v1",
        "mode": mode,
        "generated_or_supplied_rows": len(rows),
        "rows_examined": len(rows_to_scan),
        "rows_not_examined": len(rows) - len(rows_to_scan),
        "numberable_rows": len(valid),
        "technical_control_fallback_rows": len(fallback_rows),
        "fallback_used": bool(fallback_rows),
        "numbering_scheme": "imgt",
        "mask_source": "AbNumber via ANARCII 2.0.5",
        "rejected_rows": failures,
    }
    audit["user_records_must_all_pass"] = fail_on_rejected
    audit["status"] = "REJECTED_USER_RECORDS" if fail_on_rejected and failures else "PASS"
    if len(prepared) < 2:
        raise RuntimeError(
            "optimization input produced fewer than two AbNumber/IMGT-numberable rows; "
            f"generated={len(rows)} valid={len(valid)} failures={failures[:3]}"
        )
    return prepared, audit


def records_with_ids(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for index, row in enumerate(rows, 1):
        record_id = row.get("record_id") or f"sel_{index:06d}"
        if record_id in result:
            raise ValueError(f"duplicate record_id: {record_id}")
        result[record_id] = {"object_id": object_id, "record_id": record_id, **row}
    return result


def write_records(path: Path, records: Mapping[str, Mapping[str, str]]) -> None:
    write_csv(path, list(records.values()), ["object_id", "record_id", "antigen_sequence", "VH", "VL"])


def write_pairs(path: Path, pairs: list[tuple[str, str, str, str]]) -> None:
    rows = [
        {"object_id": cohort_id, "pair_id": pair_id, "left_record_id": parent_id, "right_record_id": child_id}
        for pair_id, cohort_id, parent_id, child_id in pairs
    ]
    write_csv(path, rows, ["object_id", "pair_id", "left_record_id", "right_record_id"])


def run_acr(records: Mapping[str, Mapping[str, str]], pairs: list[tuple[str, str, str, str]] | None,
            destination: Path, feature_cache: Path, label: str) -> tuple[dict[str, int], dict[str, dict[str, str]], dict[str, Any]]:
    if len(records) < 2:
        raise ValueError("ACRRank requires at least two records in the same object")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"ACRRank output already exists: {destination}")
    records_path = destination.parent / f"{label}_records.csv"
    write_records(records_path, records)
    pairs_path: Path | None = None
    if pairs is not None:
        if not pairs:
            raise ValueError("explicit ACRRank pair input cannot be empty")
        pairs_path = destination.parent / f"{label}_pairs.csv"
        write_pairs(pairs_path, pairs)
    validate_log = destination.parent / f"{label}_validate.log"
    validate_cmd = ["bash", str(acr_wrapper), "--records", str(records_path), "--validate-only"]
    if pairs_path is not None:
        validate_cmd.extend(["--pairs", str(pairs_path)])
    env = os.environ.copy()
    env["STAGE32_PYTHON"] = str(python)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = ""
    env.pop("PYTHONHOME", None)
    env["BASH_ENV"] = "/dev/null"
    env["ENV"] = "/dev/null"
    with validate_log.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(validate_cmd, cwd=acr_wrapper.parent, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if completed.returncode != 0:
        raise RuntimeError(f"ACRRank validate-only failed; see {validate_log}")
    feature_cache.mkdir(parents=True, exist_ok=True)
    run_log = destination.parent / f"{label}.log"
    command = [
        "bash", str(acr_wrapper), "--records", str(records_path), "--output-dir", str(destination),
        "--data-root", str(data_root), "--checkpoint-dir", str(acr_checkpoint_dir),
        "--feature-cache", str(feature_cache),
        "--antigen-model", os.environ["ABGROLOOP_ACR_ANTIGEN_MODEL"],
        "--heavy-model", os.environ["ABGROLOOP_ACR_HEAVY_MODEL"],
        "--light-model", os.environ["ABGROLOOP_ACR_LIGHT_MODEL"], "--batch-size", str(ranking_batch_size),
    ]
    if pairs_path is not None:
        command.extend(["--pairs", str(pairs_path)])
    else:
        command.extend(["--pair-mode", "all"])
    with run_log.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(command, cwd=acr_wrapper.parent, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if completed.returncode != 0:
        raise RuntimeError(f"ACRRank weighted inference failed; see {run_log}")
    manifest_path = destination / "prediction_manifest.json"
    rankings_path = destination / "rankings.csv"
    if not manifest_path.is_file() or not rankings_path.is_file():
        raise FileNotFoundError(f"ACRRank output is incomplete: {destination}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError(f"ACRRank prediction manifest is not complete: {manifest}")
    ranking_rows = read_csv(rankings_path)
    ranks: dict[str, int] = {}
    ranking_meta: dict[str, dict[str, str]] = {}
    for row in ranking_rows:
        ranks[row["record_id"]] = int(row["rank"])
        ranking_meta[row["record_id"]] = row
    if set(ranks) != set(records):
        raise RuntimeError("ACRRank rankings do not cover exactly the input records")
    pair_rows: dict[str, dict[str, str]] = {}
    pair_path = destination / "pair_predictions.csv"
    if pairs is not None:
        if not pair_path.is_file():
            raise FileNotFoundError("ACRRank pair_predictions.csv is missing for explicit pairs")
        for row in read_csv(pair_path):
            pair_rows[row["pair_id"]] = row
    return ranks, pair_rows, manifest


def load_ranklift_scorer():
    sys.path.insert(0, str(abr_package_root))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from daem_ranklift.external_deployment import _policy_top_mutations
    from daem_ranklift.external_deployment import _mutation_policy
    from daem_ranklift.external_validation import FrozenExportScorer
    from daem_ranklift.mutations import SequenceState, apply_action
    scorer = FrozenExportScorer(
        abr_model, abr_manifest, expected_budget=64, expected_rounds=2, device="cuda"
    )
    return scorer, _policy_top_mutations, _mutation_policy(scorer.manifest), SequenceState, apply_action, cached_masks_with_abnumber


def propose_children(parent: Mapping[str, str], scorer: Any, policy_top_mutations: Any,
                     mutation_policy: Any, SequenceState: Any, apply_action: Any,
                     masks_with_abnumber: Any, round_label: str, exclude_state: Any = None) -> tuple[list[dict[str, str]], dict[str, Any]]:
    state = SequenceState(parent["VH"], parent["VL"])
    # A generated antibody can occasionally be unnumberable under the locked
    # IMGT/AbNumber contract.  Record that parent-level outcome and continue
    # with other parents.  Errors after this point (checkpoint scoring,
    # complete-action-space verification, or mutation application) are model
    # contract failures and must propagate to the top-level failure marker.
    try:
        masks = masks_with_abnumber(state.vh, state.vl, "imgt")
    except (RuntimeError, ValueError, ImportError) as error:
        return [], {
            "parent_id": parent["record_id"],
            "round": round_label,
            "status": "abnumber_failed",
            "error_type": type(error).__name__,
            "error": str(error),
        }
    actions, audit = policy_top_mutations(
        scorer, parent, state, masks, mutation_policy, scorer.candidate_budget,
        exclude_state=exclude_state,
    )
    children: list[dict[str, str]] = []
    for index, action in enumerate(actions, 1):
        child_state = apply_action(state, action, masks, mutation_policy)
        child_id = f"{parent['record_id']}__{round_label}__a{index:03d}"
        children.append({
            "object_id": parent["object_id"], "record_id": child_id,
            "antigen_sequence": parent["antigen_sequence"],
            "VH": child_state.vh, "VL": child_state.vl,
            "parent_id": parent["record_id"],
            "action_chain": action.chain, "action_position": str(action.position),
            "action_target_aa": action.target_aa,
        })
    return children, {"parent_id": parent["record_id"], "round": round_label, **audit}


def choose_improving_children(current: dict[str, dict[str, str]], children: list[dict[str, str]],
                              ranks: dict[str, int], pairs: dict[str, dict[str, str]],
                              pair_ids: dict[str, str]) -> tuple[dict[str, dict[str, str]], list[dict[str, Any]]]:
    by_parent: dict[str, list[dict[str, str]]] = {}
    for child in children:
        by_parent.setdefault(child["parent_id"], []).append(child)
    updated = dict(current)
    decisions: list[dict[str, Any]] = []
    for parent_id, candidates in by_parent.items():
        parent_rank = ranks[parent_id]
        eligible: list[dict[str, str]] = []
        for child in candidates:
            pair_row = pairs.get(pair_ids[child["record_id"]], {})
            child_rank = ranks.get(child["record_id"])
            if child_rank is None:
                continue
            if pair_row.get("prediction") == "right_stronger" and child_rank < parent_rank:
                eligible.append(child)
        if eligible:
            winner = min(eligible, key=lambda row: (ranks[row["record_id"]], row["record_id"]))
            updated.pop(parent_id, None)
            updated[winner["record_id"]] = {
                key: winner[key] for key in ("object_id", "record_id", "antigen_sequence", "VH", "VL")
            }
            decisions.append({
                "parent_id": parent_id, "selected_child_id": winner["record_id"],
                "parent_rank": parent_rank, "child_rank": ranks[winner["record_id"]],
                "strict_improvement": True,
                "action": {key: winner[key] for key in ("action_chain", "action_position", "action_target_aa")},
            })
        else:
            decisions.append({"parent_id": parent_id, "selected_child_id": None,
                              "parent_rank": parent_rank, "strict_improvement": False,
                              "reason": "no ACRRank right_stronger child with positive rank lift"})
    return updated, decisions


def select_bottom(records: Mapping[str, Mapping[str, str]], ranks: dict[str, int], percent: int) -> list[str]:
    if percent <= 0:
        return []
    count = max(1, math.ceil(len(records) * percent / 100))
    return [record_id for record_id, _ in sorted(records.items(), key=lambda item: (-ranks[item[0]], item[0]))[:count]]


def selection_count(total: int, percent: int) -> int:
    if total <= 0:
        return 0
    return max(1, min(total, math.ceil(total * percent / 100)))


def select_final(records: Mapping[str, Mapping[str, str]], ranks: dict[str, int],
                 rank_history: Mapping[str, list[tuple[int, int]]],
                 expected_history_length: int) -> tuple[list[dict[str, str]], dict[str, Any]]:
    ordered = sorted(records.items(), key=lambda item: (ranks[item[0]], item[0]))
    final_limit = selection_count(len(records), final_top_percent)
    final_ids = {record_id for record_id, _ in ordered[:final_limit]}
    persistent_ids: set[str] = set()
    persistent_limit_by_round: list[int] = []
    for record_id, _row in ordered:
        history = rank_history.get(record_id, [])
        if len(history) != expected_history_length:
            continue
        limits = [selection_count(count, persistent_top_percent) for _rank, count in history]
        if all(rank <= limit for (rank, _count), limit in zip(history, limits)):
            persistent_ids.add(record_id)
            if not persistent_limit_by_round:
                persistent_limit_by_round = limits
    if retention_rule == "final_round":
        selected_ids = set(final_ids)
    elif retention_rule == "persistent":
        selected_ids = set(persistent_ids)
    elif retention_rule == "both":
        selected_ids = final_ids & persistent_ids
    elif retention_rule == "either":
        selected_ids = final_ids | persistent_ids
    else:
        raise ValueError(f"unknown retention rule: {retention_rule}")
    if final_top_k > 0:
        selected_ordered = [record_id for record_id, _ in ordered if record_id in selected_ids]
        selected_ids = set(selected_ordered[:final_top_k])
    rows = [dict(records[record_id]) for record_id, _ in ordered if record_id in selected_ids]
    audit = {
        "retention_rule": retention_rule,
        "final_top_percent": final_top_percent,
        "persistent_top_percent": persistent_top_percent,
        "final_top_k": final_top_k,
        "final_round_candidate_count": len(final_ids),
        "persistent_candidate_count": len(persistent_ids),
        "selected_candidate_count": len(rows),
        "final_round_ids": sorted(final_ids),
        "persistent_ids": sorted(persistent_ids),
        "selected_ids": [row["record_id"] for row in rows],
        "persistent_thresholds_last_round": persistent_limit_by_round,
    }
    return rows, audit


def main() -> None:
    uses_generation = mode in {"generate", "generate_rank", "full_loop"}
    uses_optimization = mode in {"full_loop", "optimize_existing"}
    generated_unique_count = 0
    numberability_audit: dict[str, Any] | None = None
    abranklift_anarcii_patch: dict[str, Any] | None = None

    if uses_generation:
        antigen = read_single_sequence(out / "input.fasta")
        initial_rows = validate_sel_output(out / "selabgen", antigen)
        generated_unique_count = len(initial_rows)
    else:
        initial_rows = validate_existing_records(out / "input_records.csv")
        object_ids = {row["object_id"] for row in initial_rows}
        if mode == "optimize_existing" and len(object_ids) != 1:
            raise ValueError(
                "optimize_existing currently requires exactly one object_id; "
                "use one run per antigen/comparison group"
            )
        antigen = initial_rows[0]["antigen_sequence"]

    if uses_optimization:
        abranklift_anarcii_patch = prepare_abranklift_anarcii_source()
        initial_rows, numberability_audit = prepare_numberable_rows(
            initial_rows,
            antigen,
            allow_technical_controls=(mode == "full_loop" and technical_fixture),
            fail_on_rejected=(mode == "optimize_existing"),
        )
        (out / "numberability_audit.json").write_text(
            json.dumps(numberability_audit, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if technical_fixture:
            (out / "technical_fixture_audit.json").write_text(
                json.dumps(numberability_audit, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        if numberability_audit.get("fallback_used"):
            print("[AbGROLoop] technical fixture added pinned AbNumber-valid control antibodies", flush=True)
        if numberability_audit.get("status") == "REJECTED_USER_RECORDS":
            raise RuntimeError(
                "user-supplied optimization records failed AbNumber/ANARCII; "
                "see numberability_audit.json"
            )

    if uses_generation and max_initial:
        initial_rows = initial_rows[:max_initial]
    if len(initial_rows) < 2 and mode != "generate":
        raise RuntimeError("at least two candidates are required for ranking or optimization")
    current = records_with_ids(initial_rows)
    write_records(out / "initial_records.csv", current)

    invocation = {
        "mode": mode,
        "iterations": iterations,
        "optimize_percent": optimize_percent,
        "final_top_percent": final_top_percent,
        "persistent_top_percent": persistent_top_percent,
        "retention_rule": retention_rule,
        "final_top_k": final_top_k,
        "max_initial_candidates": max_initial,
        "ranking_batch_size": ranking_batch_size,
        "technical_fixture": technical_fixture,
        "selabgen_raw_draws": 100 if uses_generation else None,
    }

    if mode == "generate":
        shutil.copy2(out / "initial_records.csv", out / "candidates.csv")
        summary = {
            "schema": "abgroloop.private_run.v2",
            "script_version": script_version,
            "mode": mode,
            "status": "PASS_PRIVATE_GENERATION",
            "invocation": invocation,
            "selabgen": {
                "weighted_inference": True,
                "raw_draws": 100,
                "generated_unique_candidates": generated_unique_count,
                "returned_candidates": len(current),
                "adapter_sha256": sha256(sel_adapter),
            },
            "model_load_performed": True,
            "inference_performed": True,
            "training_performed": False,
            "network_install_performed": False,
            "upload_performed": False,
            "visibility": "private",
            "public_release_allowed": False,
        }
        (out / "run_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (out / "PRIVATE_MODE_COMPLETE.txt").write_text(
            "status=PASS_PRIVATE_GENERATION\nmode=generate\nupload_performed=false\n",
            encoding="utf-8",
        )
        print(f"[AbGROLoop] PASS: generated {len(current)} candidates", flush=True)
        print(f"[AbGROLoop] final report: {out / 'run_summary.json'}", flush=True)
        return

    feature_cache = out / "acrrank_feature_cache"
    ranks, _, initial_manifest = run_acr(current, None, out / "acrrank_initial", feature_cache, "initial")
    (out / "initial_ranking.json").write_text(json.dumps({"ranks": ranks, "manifest": initial_manifest}, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(out / "acrrank_initial" / "rankings.csv", out / "rankings.csv")

    if mode in {"generate_rank", "rank_existing"}:
        summary = {
            "schema": "abgroloop.private_run.v2",
            "script_version": script_version,
            "mode": mode,
            "status": "PASS_PRIVATE_RANKING",
            "invocation": invocation,
            "candidate_count": len(current),
            "object_count": len({row["object_id"] for row in current.values()}),
            "selabgen": None if mode == "rank_existing" else {
                "weighted_inference": True,
                "raw_draws": 100,
                "generated_unique_candidates": generated_unique_count,
                "used_candidates": len(current),
                "adapter_sha256": sha256(sel_adapter),
            },
            "acrrank": {
                "weighted_inference": True,
                "same_antigen_group_only": True,
                "checkpoint_sha256": sha256(acr_checkpoint_dir / "final_residue_rank31.pt"),
                "rank_one_semantics": "predicted strongest within each object; not measured affinity",
            },
            "model_load_performed": True,
            "inference_performed": True,
            "training_performed": False,
            "network_install_performed": False,
            "upload_performed": False,
            "visibility": "private",
            "public_release_allowed": False,
        }
        (out / "run_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (out / "PRIVATE_MODE_COMPLETE.txt").write_text(
            f"status=PASS_PRIVATE_RANKING\nmode={mode}\nupload_performed=false\n",
            encoding="utf-8",
        )
        print(f"[AbGROLoop] PASS: {mode} completed", flush=True)
        print(f"[AbGROLoop] final report: {out / 'run_summary.json'}", flush=True)
        return

    # History contains only the initial ranking and each completed outer-loop
    # rerank.  Each entry stores (rank, candidate_count), so a persistent
    # percentile remains well-defined when the retained set changes size.
    rank_history: dict[str, list[tuple[int, int]]] = {
        record_id: [(rank, len(current))] for record_id, rank in ranks.items()
    }

    print("[AbGROLoop] loading and verifying AbRankLift checkpoint", flush=True)
    scorer, policy_top_mutations, mutation_policy, SequenceState, apply_action, masks_with_abnumber = load_ranklift_scorer()
    lineage: list[dict[str, Any]] = []
    round_audits: list[dict[str, Any]] = []
    policy_inference_calls = 0

    for outer in range(1, iterations + 1):
        # Accepted children inherit their parent's history for this outer
        # cycle; the final outer rerank appends the child's new rank below.
        history_sources: dict[str, list[tuple[int, int]]] = {
            record_id: list(rank_history.get(record_id, []))
            for record_id in current
        }
        selected_parent_ids = select_bottom(current, ranks, optimize_percent)
        if not selected_parent_ids:
            round_audits.append({"outer_iteration": outer, "status": "no_parents_selected", "current_count": len(current)})
            rank_history = {
                record_id: history_sources[record_id] + [(ranks[record_id], len(current))]
                for record_id in current
            }
            continue
        outer_parent_ids = list(selected_parent_ids)
        inner1_origin_by_child: dict[str, Any] = {}
        for inner in (1, 2):
            if not outer_parent_ids:
                break
            label = f"outer{outer:03d}_inner{inner:02d}"
            children: list[dict[str, str]] = []
            evaluation_records: dict[str, dict[str, str]] = {}
            pairs_list: list[tuple[str, str, str, str]] = []
            pair_ids: dict[str, str] = {}
            proposals: list[dict[str, Any]] = []
            for parent_id in outer_parent_ids:
                parent = current[parent_id]
                exclude = inner1_origin_by_child.get(parent_id) if inner == 2 else None
                proposed, audit = propose_children(parent, scorer, policy_top_mutations, mutation_policy, SequenceState, apply_action, masks_with_abnumber, label, exclude)
                if audit.get("status") != "abnumber_failed":
                    policy_inference_calls += 1
                proposals.append(audit)
                if not proposed:
                    continue
                # Each parent gets a separate ACRRank comparison cohort. This
                # prevents candidates from different parents from changing the
                # denominator of one another's strict rank-lift decision.
                cohort_id = f"cohort_{parent_id}"
                evaluation_parent = {key: parent[key] for key in ("object_id", "record_id", "antigen_sequence", "VH", "VL")}
                evaluation_parent["object_id"] = cohort_id
                evaluation_records[parent_id] = evaluation_parent
                for child in proposed:
                    children.append(child)
                    evaluation_child = {key: child[key] for key in ("object_id", "record_id", "antigen_sequence", "VH", "VL")}
                    evaluation_child["object_id"] = cohort_id
                    evaluation_records[child["record_id"]] = evaluation_child
            if not children:
                round_audits.append({"outer_iteration": outer, "inner_round": inner, "status": "no_legal_children", "proposals": proposals})
                break
            # Keep a single row for duplicate sequences; never silently modify a sequence.
            # ACRRank rejects duplicate antibody pairs within an object.  Seed
            # the set with the currently retained candidates as well as new
            # children so a mutation that duplicates another retained row is
            # never sent to the comparator.
            seen: set[tuple[str, str]] = {
                (row["VH"], row["VL"]) for row in current.values()
            }
            unique_children: list[dict[str, str]] = []
            for child in children:
                key = (child["VH"], child["VL"])
                if key not in seen and child["record_id"] not in current:
                    seen.add(key); unique_children.append(child)
            if not unique_children:
                round_audits.append({"outer_iteration": outer, "inner_round": inner, "status": "duplicate_children_only", "proposals": proposals})
                break
            evaluation_records = {
                record_id: row for record_id, row in evaluation_records.items()
                if record_id in {parent_id for parent_id in outer_parent_ids}
                or record_id in {child["record_id"] for child in unique_children}
            }
            for index, child in enumerate(unique_children, 1):
                pair_id = f"{label}__pair{index:06d}"
                cohort_id = evaluation_records[child["parent_id"]]["object_id"]
                pairs_list.append((pair_id, cohort_id, child["parent_id"], child["record_id"]))
                pair_ids[child["record_id"]] = pair_id
            new_ranks, pair_rows, manifest = run_acr(evaluation_records, pairs_list, out / f"acrrank_{label}", feature_cache, label)
            current, decisions = choose_improving_children(current, unique_children, new_ranks, pair_rows, pair_ids)
            accepted = {item["parent_id"]: item["selected_child_id"] for item in decisions if item.get("strict_improvement")}
            for parent_id, child_id in accepted.items():
                history_sources[child_id] = list(history_sources.get(parent_id, []))
            if inner == 1:
                for item in decisions:
                    child_id = item.get("selected_child_id")
                    if child_id:
                        parent_id = item["parent_id"]
                        inner1_origin_by_child[child_id] = SequenceState(
                            evaluation_records[parent_id]["VH"], evaluation_records[parent_id]["VL"]
                        )
            for item in decisions:
                item.update({"outer_iteration": outer, "inner_round": inner})
                lineage.append(item)
            round_audits.append({"outer_iteration": outer, "inner_round": inner, "status": "complete", "parent_count": len(outer_parent_ids), "proposal_count": len(unique_children), "accepted_count": len(accepted), "acr_manifest": manifest, "proposals": proposals})
            if not accepted:
                break
            # Only accepted parents continue to the second inner round.
            outer_parent_ids = [child_id for child_id in accepted.values() if child_id in current]
            # Re-rank the retained set before the next inner round; ranks are always
            # computed within the exact current candidate group.
            ranks, _, rerank_manifest = run_acr(current, None, out / f"acrrank_{label}_retained", feature_cache, f"{label}_retained")
            round_audits[-1]["retained_rerank_manifest"] = rerank_manifest
        ranks, _, final_iter_manifest = run_acr(current, None, out / f"acrrank_outer{outer:03d}_final", feature_cache, f"outer{outer:03d}_final")
        round_audits.append({"outer_iteration": outer, "status": "retained_set_ranked", "current_count": len(current), "acr_manifest": final_iter_manifest})
        rank_history = {
            record_id: history_sources.get(record_id, []) + [(ranks[record_id], len(current))]
            for record_id in current
        }

    if policy_inference_calls == 0:
        (out / "round_audits.json").write_text(
            json.dumps({
                "policy_inference_calls": policy_inference_calls,
                "round_audits": round_audits,
            }, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        raise RuntimeError(
            "AbRankLift was loaded but no parent reached legal policy inference; "
            "inspect round_audits for AbNumber/policy errors"
        )

    final_rows, retention_audit = select_final(current, ranks, rank_history, iterations + 1)
    retention_audit["selection_status"] = (
        "SELECTED" if final_rows else "NO_CANDIDATES_MEET_RETENTION"
    )
    write_records(out / "final_candidates.csv", {row["record_id"]: row for row in final_rows})
    final_ranking_rows = []
    final_candidate_count = len(current)
    for row in final_rows:
        final_ranking_rows.append({
            **row,
            "rank": str(ranks[row["record_id"]]),
            "candidate_count": str(final_candidate_count),
        })
    write_csv(
        out / "final_ranking.csv",
        final_ranking_rows,
        ["object_id", "record_id", "rank", "candidate_count", "antigen_sequence", "VH", "VL"],
    )
    (out / "retention_audit.json").write_text(
        json.dumps(retention_audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "lineage.json").write_text(json.dumps(lineage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "schema": "abgroloop.private_run.v2",
        "script_version": script_version,
        "mode": mode,
        "status": (
            "PASS_PRIVATE_THREE_MODEL_EXECUTION"
            if mode == "full_loop"
            else "PASS_PRIVATE_OPTIMIZATION"
        ),
        "selection_status": retention_audit["selection_status"],
        "invocation": invocation,
        "technical_fixture": technical_fixture,
        "input": {
            "kind": "sequence" if uses_generation else "records",
            "sha256": sha256(out / ("input.fasta" if uses_generation else "input_records.csv")),
            "antigen_length": len(antigen),
        },
        "selabgen": None if not uses_generation else {
            "weighted_inference": True,
            "raw_draws": 100,
            "generated_unique_candidates": generated_unique_count,
            "used_candidates": len(initial_rows),
            "adapter_sha256": sha256(sel_adapter),
        },
        "numberability_audit": numberability_audit,
        "acrrank": {
            "weighted_inference": True,
            "same_antigen_group_only": True,
            "checkpoint_sha256": sha256(acr_checkpoint_dir / "final_residue_rank31.pt"),
            "rank_one_semantics": "predicted strongest within this object; not measured affinity",
        },
        "abranklift": {"weighted_inference": True, "policy_inference_calls": policy_inference_calls, "checkpoint": str(abr_model), "checkpoint_sha256": sha256(abr_model), "candidate_budget": int(scorer.candidate_budget), "inner_rounds": int(scorer.rounds), "actions_per_round": 1, "mask_source": "AbNumber IMGT via ANARCII 2.0.5", "numbering_backend_patch": abranklift_anarcii_patch, "strict_acrrank_improvement_required": True},
        "outer_iterations": iterations,
        "optimize_bottom_percent": optimize_percent,
        "final_selection": {**retention_audit, "ranking_csv": str(out / "final_ranking.csv")},
        "ranking_batch_size": ranking_batch_size,
        "current_candidates_after_loop": len(current),
        "lineage_decisions": len(lineage),
        "round_audits": round_audits,
        "model_load_performed": True,
        "inference_performed": True,
        "training_performed": False,
        "network_install_performed": False,
        "upload_performed": False,
        "visibility": "private",
        "public_release_allowed": False,
        "deployment_ready": False,
        "deployment_note": "Private weighted execution passed; license review and immutable repository promotion remain separate release gates.",
    }
    (out / "private_closed_loop_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    completion_status = (
        "PASS_PRIVATE_THREE_MODEL_EXECUTION"
        if mode == "full_loop"
        else "PASS_PRIVATE_OPTIMIZATION"
    )
    marker_text = (
        f"status={completion_status}\n"
        f"script_version={script_version}\n"
        f"mode={mode}\n"
        f"selabgen_weighted_inference={'true' if uses_generation else 'not_used'}\n"
        "acrrank_weighted_inference=true\n"
        "abranklift_weighted_inference=true\n"
        f"outer_iterations={iterations}\n"
        f"final_candidates={len(final_rows)}\n"
        f"selection_status={retention_audit['selection_status']}\n"
        "final_ranking_csv=final_ranking.csv\n"
        "retention_audit_json=retention_audit.json\n"
        "upload_performed=false\n"
        "public_release_allowed=false\n"
    )
    (out / "PRIVATE_MODE_COMPLETE.txt").write_text(marker_text, encoding="utf-8")
    if mode == "full_loop":
        (out / "PRIVATE_CLOSED_LOOP_COMPLETE.txt").write_text(marker_text, encoding="utf-8")
    print(f"[AbGROLoop] PASS: {mode} completed privately", flush=True)
    print(f"[AbGROLoop] final report: {out / 'private_closed_loop_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
PY_RUNNER

trap - ERR
echo "[AbGROLoop] private $MODE workflow completed"
echo "[AbGROLoop] output: $OUT"
