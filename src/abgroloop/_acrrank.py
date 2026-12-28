"""Public ACRRank inference contract for AbGROLoop."""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping

from ._acrrank_encoders import CANONICAL, prepare_feature_store
from ._acrrank_model import load_released_network, score_feature_store, sha256_file


CHAINS = ("antigen", "VH", "VL")
RESIDUE_CAPS = {"antigen": 2046, "VH": 510, "VL": 510}
COLUMN_ALIASES = {
    "object_id": ("object_id",),
    "record_id": ("record_id",),
    "antigen": ("antigen_sequence", "antigen"),
    "VH": ("VH", "vh", "heavy_sequence"),
    "VL": ("VL", "vl", "light_sequence"),
}
PAIR_ALIASES = {
    "object_id": ("object_id",),
    "pair_id": ("pair_id",),
    "left": ("left_record_id",),
    "right": ("right_record_id",),
}


def _json_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def _resolve_columns(
    fieldnames: Iterable[str] | None,
    aliases: Mapping[str, Iterable[str]],
    required: set[str],
) -> dict[str, str | None]:
    if not fieldnames:
        raise ValueError("CSV has no header")
    observed = set(fieldnames)
    result: dict[str, str | None] = {}
    for key, names in aliases.items():
        matches = [name for name in names if name in observed]
        if len(matches) > 1:
            raise ValueError(f"multiple columns represent {key}: {matches}")
        if not matches and key in required:
            raise ValueError(f"missing required column {key}")
        result[key] = matches[0] if matches else None
    return result


def strict_sequence(value: str, chain: str, row_number: int) -> str:
    if value != value.strip():
        raise ValueError(
            f"row {row_number} {chain} has leading/trailing whitespace; inputs are not normalized"
        )
    if not value:
        raise ValueError(f"row {row_number} {chain} is empty")
    try:
        value.encode("ascii")
    except UnicodeEncodeError as error:
        raise ValueError(f"row {row_number} {chain} is not ASCII") from error
    invalid = sorted(set(value) - CANONICAL)
    if invalid:
        raise ValueError(
            f"row {row_number} {chain} contains noncanonical characters: {invalid}"
        )
    if len(value) > RESIDUE_CAPS[chain]:
        raise ValueError(
            f"row {row_number} {chain} has {len(value)} residues; maximum is {RESIDUE_CAPS[chain]}"
        )
    return value


def _generated_record_id(object_id: str, sequences: Mapping[str, str]) -> str:
    identity = {
        "object_id": object_id,
        **{
            chain: hashlib.sha256(sequences[chain].encode("ascii")).hexdigest()
            for chain in CHAINS
        },
    }
    return "record_" + _json_digest(identity)[:24]


def read_records(path: str | Path) -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    object_order: list[str] = []
    seen_objects: set[str] = set()
    seen_ids: set[str] = set()
    seen_interactions: set[tuple[str, ...]] = set()
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = _resolve_columns(
            reader.fieldnames,
            COLUMN_ALIASES,
            {"object_id", "antigen", "VH", "VL"},
        )
        for row_number, row in enumerate(reader, start=2):
            object_id = (row.get(columns["object_id"] or "", "") or "").strip()
            if not object_id:
                raise ValueError(f"row {row_number} object_id is empty")
            sequences = {
                chain: strict_sequence(
                    row.get(columns[chain] or "", "") or "", chain, row_number
                )
                for chain in CHAINS
            }
            record_column = columns["record_id"]
            supplied = (
                (row.get(record_column, "") or "").strip() if record_column else ""
            )
            record_id = supplied or _generated_record_id(object_id, sequences)
            if record_id in seen_ids:
                raise ValueError(f"duplicate record_id: {record_id}")
            identity = (object_id, *(sequences[chain] for chain in CHAINS))
            if identity in seen_interactions:
                raise ValueError(
                    f"row {row_number} duplicates an interaction in object {object_id}"
                )
            seen_ids.add(record_id)
            seen_interactions.add(identity)
            if object_id not in seen_objects:
                seen_objects.add(object_id)
                object_order.append(object_id)
            records.append(
                {
                    "object_id": object_id,
                    "record_id": record_id,
                    **sequences,
                    "input_index": len(records),
                }
            )
    if not records:
        raise ValueError("input contains no records")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["object_id"]].append(record)
    for object_id in object_order:
        rows = grouped[object_id]
        if len(rows) < 2:
            raise ValueError(f"object {object_id!r} needs at least two records")
        if len({row["antigen"] for row in rows}) != 1:
            raise ValueError(
                f"object {object_id!r} has multiple antigens; split it into separate objects"
            )
    return records, object_order


def read_pairs(path: str | Path, records: list[Mapping[str, Any]]) -> list[dict[str, str]]:
    by_id = {str(record["record_id"]): record for record in records}
    result: list[dict[str, str]] = []
    seen: set[str] = set()
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = _resolve_columns(reader.fieldnames, PAIR_ALIASES, {"left", "right"})
        for row_number, row in enumerate(reader, start=2):
            left = (row.get(columns["left"] or "", "") or "").strip()
            right = (row.get(columns["right"] or "", "") or "").strip()
            if left not in by_id or right not in by_id:
                raise ValueError(f"pair row {row_number} references an unknown record")
            if left == right:
                raise ValueError(f"pair row {row_number} compares a record with itself")
            object_id = str(by_id[left]["object_id"])
            if str(by_id[right]["object_id"]) != object_id:
                raise ValueError(f"pair row {row_number} crosses objects")
            supplied_object = (
                (row.get(columns["object_id"] or "", "") or "").strip()
                if columns["object_id"]
                else ""
            )
            if supplied_object and supplied_object != object_id:
                raise ValueError(f"pair row {row_number} object_id disagrees")
            supplied_pair = (
                (row.get(columns["pair_id"] or "", "") or "").strip()
                if columns["pair_id"]
                else ""
            )
            pair_id = supplied_pair or f"pair_{len(result) + 1:08d}"
            if pair_id in seen:
                raise ValueError(f"duplicate pair_id: {pair_id}")
            seen.add(pair_id)
            result.append(
                {
                    "object_id": object_id,
                    "pair_id": pair_id,
                    "left": left,
                    "right": right,
                }
            )
    if not result:
        raise ValueError("pair input contains no comparisons")
    return result


def all_pairs(
    records: list[Mapping[str, Any]], object_order: list[str]
) -> list[dict[str, str]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for record in records:
        grouped[str(record["object_id"])].append(str(record["record_id"]))
    result = []
    for object_id in object_order:
        for left, right in itertools.combinations(grouped[object_id], 2):
            result.append(
                {
                    "object_id": object_id,
                    "pair_id": f"pair_{len(result) + 1:08d}",
                    "left": left,
                    "right": right,
                }
            )
    return result


def prediction_rows(
    records: list[Mapping[str, Any]],
    object_order: list[str],
    pairs: list[Mapping[str, str]] | None,
    scores,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Expose ranks and directions while keeping uncalibrated utilities internal."""
    by_object: dict[str, list[tuple[Mapping[str, Any], float]]] = defaultdict(list)
    for record, score in zip(records, scores):
        by_object[str(record["object_id"])].append((record, float(score)))
    rankings = []
    for object_id in object_order:
        ordered = sorted(
            by_object[object_id],
            key=lambda item: (-item[1], str(item[0]["record_id"])),
        )
        previous_score = None
        previous_rank = None
        for position, (record, score) in enumerate(ordered, start=1):
            rank = (
                previous_rank
                if previous_score is not None and score == previous_score
                else position
            )
            rankings.append(
                {
                    "object_id": object_id,
                    "record_id": str(record["record_id"]),
                    "rank": rank,
                    "candidate_count": len(ordered),
                }
            )
            previous_score, previous_rank = score, rank

    pair_rows = []
    score_by_id = {
        str(record["record_id"]): float(score) for record, score in zip(records, scores)
    }
    for pair in pairs or ():
        difference = score_by_id[pair["left"]] - score_by_id[pair["right"]]
        if difference > 0:
            direction, stronger = "left_stronger", pair["left"]
        elif difference < 0:
            direction, stronger = "right_stronger", pair["right"]
        else:
            direction, stronger = "tie", ""
        pair_rows.append(
            {
                "object_id": pair["object_id"],
                "pair_id": pair["pair_id"],
                "left_record_id": pair["left"],
                "right_record_id": pair["right"],
                "prediction": direction,
                "predicted_stronger_record_id": stronger,
            }
        )
    return rankings, pair_rows


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]], fields: Iterable[str]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_acrrank(
    records_file: str | Path,
    output_dir: str | Path,
    resources: Mapping[str, Any],
    *,
    pairs_file: str | Path | None = None,
    pair_mode: str = "none",
    batch_size: int = 8,
) -> dict[str, Any]:
    """Run locked weighted inference and write a publication-safe result."""
    if pair_mode not in {"none", "all"}:
        raise ValueError("pair_mode must be 'none' or 'all'")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    records_path = Path(records_file).expanduser().resolve(strict=True)
    records, object_order = read_records(records_path)
    if pairs_file is not None:
        pairs_path = Path(pairs_file).expanduser().resolve(strict=True)
        pairs = read_pairs(pairs_path, records)
    elif pair_mode == "all":
        pairs_path = None
        pairs = all_pairs(records, object_order)
    else:
        pairs_path = None
        pairs = None

    weight = resources.get("weight")
    base_models = resources.get("base_models")
    if not isinstance(weight, Mapping) or not isinstance(base_models, Mapping):
        raise ValueError("ACRRank resources require weight and base_models locks")
    cache_root = resources.get(
        "feature_cache", Path.home() / ".cache" / "abgroloop" / "acrrank" / "features"
    )

    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("ACRRank requires a CUDA BF16 device")
    device = torch.device("cuda")
    store, feature_report = prepare_feature_store(
        records, base_models, cache_root
    )
    model, model_report = load_released_network(
        weight.get("path", ""), weight.get("sha256", ""), device
    )
    scores = score_feature_store(model, store, len(records), device, batch_size)
    rankings, pair_rows = prediction_rows(records, object_order, pairs, scores)

    destination = Path(output_dir).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"ACRRank output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=".abgroloop-acrrank-", dir=destination.parent)
    )
    try:
        _write_csv(
            staging / "rankings.csv",
            rankings,
            ("object_id", "record_id", "rank", "candidate_count"),
        )
        outputs = {"rankings.csv": sha256_file(staging / "rankings.csv")}
        if pairs is not None:
            _write_csv(
                staging / "pair_predictions.csv",
                pair_rows,
                (
                    "object_id",
                    "pair_id",
                    "left_record_id",
                    "right_record_id",
                    "prediction",
                    "predicted_stronger_record_id",
                ),
            )
            outputs["pair_predictions.csv"] = sha256_file(
                staging / "pair_predictions.csv"
            )
        result = {
            "schema": "abgroloop.acrrank.inference.v1",
            "status": "complete",
            "counts": {
                "objects": len(object_order),
                "records": len(records),
                "pairs": None if pairs is None else len(pairs),
            },
            "input_sha256": sha256_file(records_path),
            "pairs_sha256": sha256_file(pairs_path) if pairs_path else None,
            "model": model_report,
            "base_models": feature_report,
            "semantics": {
                "rank": "1 is predicted strongest within the same antigen-specific object",
                "cross_object_comparison": False,
                "internal_scalar_exported": False,
            },
            "outputs": outputs,
        }
        (staging / "inference.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(staging, destination)
        return result
    except BaseException:
        import shutil

        shutil.rmtree(staging, ignore_errors=True)
        raise
