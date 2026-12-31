"""Publication-profile AbGROLoop three-component closed loop."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
from typing import Any, Callable, Iterable, Mapping

from ._abranklift import (
    FrozenPolicyScorer,
    SequenceState,
    apply_action,
    masks_with_anarcii,
    top_policy_mutations,
)
from ._acrrank import run_acrrank
from ._selabgen import SelAbGenResources, run_selabgen
from ._selabgen_parse import normalize_antigen


@dataclass(frozen=True)
class PublicationProfile:
    iterations: int = 1
    optimize_percent: int = 50
    final_top_percent: int = 100
    persistent_top_percent: int = 100
    retention_rule: str = "all_survivors"
    final_top_k: int = 0
    max_initial_candidates: int = 0
    ranking_batch_size: int = 8
    selabgen_raw_draws: int = 1000
    abranklift_candidate_budget: int = 64
    abranklift_inner_rounds: int = 2
    abranklift_actions_per_round: int = 1


PUBLISHED_PROFILE = PublicationProfile()


def require_publication_profile(profile: PublicationProfile) -> None:
    if profile != PUBLISHED_PROFILE:
        changed = {
            key: value
            for key, value in asdict(profile).items()
            if value != asdict(PUBLISHED_PROFILE)[key]
        }
        raise ValueError(f"unsupported publication-profile changes: {changed}")


def validate_runtime_profile(profile: PublicationProfile) -> None:
    """Accept reviewed runtime controls while preserving trained weight contracts."""
    for name in ("iterations", "ranking_batch_size"):
        value = getattr(profile, name)
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("optimize_percent", "final_top_percent", "persistent_top_percent"):
        value = getattr(profile, name)
        if type(value) is not int or not 1 <= value <= 100:
            raise ValueError(f"{name} must be an integer from 1 to 100")
    if profile.retention_rule not in {"final_round", "persistent", "both", "either", "all_survivors"}:
        raise ValueError("retention_rule must be final_round, persistent, both, either, or all_survivors")
    if type(profile.final_top_k) is not int or profile.final_top_k < 0:
        raise ValueError("final_top_k must be a non-negative integer")
    if (
        type(profile.max_initial_candidates) is not int
        or profile.max_initial_candidates < 0
        or profile.max_initial_candidates == 1
    ):
        raise ValueError("max_initial_candidates must be zero or at least two")
    if type(profile.selabgen_raw_draws) is not int or profile.selabgen_raw_draws < 1:
        raise ValueError("selabgen_raw_draws must be a positive integer")
    for name in (
        "abranklift_candidate_budget",
        "abranklift_inner_rounds",
        "abranklift_actions_per_round",
    ):
        if getattr(profile, name) != getattr(PUBLISHED_PROFILE, name):
            raise ValueError(f"{name} is fixed by the released model contract")


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]], fields: Iterable[str]) -> None:
    temporary = path.with_name(path.name + ".part")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selection_count(total: int, percent: int) -> int:
    if total <= 0:
        return 0
    return max(1, min(total, math.ceil(total * percent / 100)))


def select_bottom(record_ids: Iterable[str], ranks: Mapping[str, int], percent: int) -> list[str]:
    identifiers = list(record_ids)
    count = selection_count(len(identifiers), percent)
    return sorted(identifiers, key=lambda identifier: (-ranks[identifier], identifier))[:count]


def select_retained(
    records: Mapping[str, Mapping[str, str]],
    ranks: Mapping[str, int],
    rank_history: Mapping[str, list[tuple[int, int]]],
    *,
    expected_history_length: int,
    final_top_percent: int = 50,
    persistent_top_percent: int = 50,
    retention_rule: str = "final_round",
    final_top_k: int = 0,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    if retention_rule not in {"final_round", "persistent", "both", "either", "all_survivors"}:
        raise ValueError(f"unknown retention rule: {retention_rule}")
    if type(final_top_k) is not int or final_top_k < 0:
        raise ValueError("final_top_k must be a non-negative integer")
    ordered = sorted(records, key=lambda identifier: (ranks[identifier], identifier))
    final_ids = set(ordered[: selection_count(len(ordered), final_top_percent)])
    persistent_ids: set[str] = set()
    for identifier in ordered:
        history = rank_history.get(identifier, [])
        if len(history) != expected_history_length:
            continue
        if all(
            rank <= selection_count(candidate_count, persistent_top_percent)
            for rank, candidate_count in history
        ):
            persistent_ids.add(identifier)
    if retention_rule == "all_survivors":
        selected_ids = set(ordered)
    else:
        selected_ids = {
            "final_round": final_ids,
            "persistent": persistent_ids,
            "both": final_ids & persistent_ids,
            "either": final_ids | persistent_ids,
        }[retention_rule]
    selected = [dict(records[identifier]) for identifier in ordered if identifier in selected_ids]
    if final_top_k and retention_rule != "all_survivors":
        selected = selected[:final_top_k]
    return selected, {
        "retention_rule": retention_rule,
        "final_top_percent": final_top_percent,
        "persistent_top_percent": persistent_top_percent,
        "final_top_k": final_top_k,
        "final_round_ids": sorted(final_ids),
        "persistent_ids": sorted(persistent_ids),
        "selected_ids": [row["record_id"] for row in selected],
        "selected_candidate_count": len(selected),
        "selection_basis": (
            "all_current_survivors" if retention_rule == "all_survivors" else "configured_retention_rule"
        ),
    }


def _candidate_records(
    path: Path,
    antigen: str,
    maximum: int,
    masker: Callable[[str, str], Mapping[str, list[bool]]] = masks_with_anarcii,
) -> tuple[dict[str, dict[str, str]], dict[str, Any]]:
    rows = _read_csv(path)
    accepted: dict[str, dict[str, str]] = {}
    rejected: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for index, row in enumerate(rows, start=1):
        if row.get("antigen_sequence") != antigen:
            raise ValueError("SelAbGen candidate antigen differs from the requested antigen")
        vh, vl = row.get("VH", ""), row.get("VL", "")
        if (vh, vl) in seen:
            continue
        seen.add((vh, vl))
        identifier = f"candidate_{index:06d}"
        try:
            masker(vh, vl)
        except Exception as error:
            rejected.append({"record_id": identifier, "reason": type(error).__name__})
            continue
        accepted[identifier] = {
            "object_id": "target_" + hashlib.sha256(antigen.encode("ascii")).hexdigest()[:16],
            "record_id": identifier,
            "antigen_sequence": antigen,
            "VH": vh,
            "VL": vl,
        }
        if maximum > 0 and len(accepted) >= maximum:
            break
    if len(accepted) < 2:
        raise RuntimeError("fewer than two unique ANARCII-numberable SelAbGen candidates remain")
    return accepted, {
        "input_candidates": len(rows),
        "accepted_candidates": len(accepted),
        "rejected": rejected,
        "technical_fixture_used": False,
    }


def _write_records(path: Path, records: Mapping[str, Mapping[str, str]]) -> None:
    fields = ("object_id", "record_id", "antigen_sequence", "VH", "VL")
    _write_csv(
        path,
        ({field: row[field] for field in fields} for row in records.values()),
        fields,
    )


def _read_ranks(output: Path) -> dict[str, int]:
    rows = _read_csv(output / "rankings.csv")
    result = {row["record_id"]: int(row["rank"]) for row in rows}
    if len(result) != len(rows):
        raise RuntimeError("ACRRank returned duplicate record identifiers")
    return result


def _run_rank(
    records: Mapping[str, Mapping[str, str]],
    output: Path,
    resources: Mapping[str, Any],
    batch_size: int,
    *,
    pairs: list[dict[str, str]] | None = None,
    runner: Callable[..., dict[str, Any]] = run_acrrank,
) -> tuple[dict[str, int], list[dict[str, str]], dict[str, Any]]:
    input_path = output.parent / f"{output.name}_records.csv"
    _write_records(input_path, records)
    pair_path = None
    if pairs is not None:
        pair_path = output.parent / f"{output.name}_pairs.csv"
        _write_csv(
            pair_path,
            pairs,
            ("object_id", "pair_id", "left_record_id", "right_record_id"),
        )
    report = runner(
        input_path,
        output,
        resources,
        pairs_file=pair_path,
        batch_size=batch_size,
    )
    pair_rows = _read_csv(output / "pair_predictions.csv") if pairs is not None else []
    return _read_ranks(output), pair_rows, report


def run_full_loop(
    antigen_sequence: str,
    output_dir: str | Path,
    *,
    selabgen_resources: SelAbGenResources,
    acrrank_resources: Mapping[str, Any],
    abranklift_weight: str | Path,
    abranklift_sha256: str,
    profile: PublicationProfile = PUBLISHED_PROFILE,
    selabgen_runner: Callable[..., Path] = run_selabgen,
    acrrank_runner: Callable[..., dict[str, Any]] | None = None,
    policy_scorer_factory: Callable[..., Any] = FrozenPolicyScorer,
    masker: Callable[[str, str], Mapping[str, list[bool]]] = masks_with_anarcii,
) -> dict[str, Any]:
    """Run SelAbGen -> ACRRank -> AbRankLift/ACRRank with reviewed controls."""

    validate_runtime_profile(profile)
    antigen = normalize_antigen(antigen_sequence)
    destination = Path(output_dir).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"output directory already exists: {destination}")
    destination.mkdir(parents=True)
    rank_runner = acrrank_runner or run_acrrank
    try:
        candidates_path = selabgen_runner(
            antigen,
            destination / "selabgen",
            selabgen_resources,
            raw_draws=profile.selabgen_raw_draws,
        )
        current, numberability = _candidate_records(
            Path(candidates_path), antigen, profile.max_initial_candidates, masker
        )
        _atomic_json(destination / "numberability.json", numberability)
        _write_records(destination / "initial_candidates.csv", current)

        ranks, _, initial_report = _run_rank(
            current,
            destination / "acrrank_initial",
            acrrank_resources,
            profile.ranking_batch_size,
            runner=rank_runner,
        )
        rank_history: dict[str, list[tuple[int, int]]] = {
            identifier: [(rank, len(current))] for identifier, rank in ranks.items()
        }
        scorer = policy_scorer_factory(
            abranklift_weight,
            expected_sha256=abranklift_sha256,
            device="auto",
        )
        if (
            scorer.candidate_budget != profile.abranklift_candidate_budget
            or scorer.rounds != profile.abranklift_inner_rounds
            or scorer.actions_per_round != profile.abranklift_actions_per_round
        ):
            raise ValueError("AbRankLift weight contract differs from the publication profile")

        lineage: list[dict[str, Any]] = []
        round_reports: list[dict[str, Any]] = []
        policy_calls = 0
        for outer in range(1, profile.iterations + 1):
            history_sources = {
                identifier: list(rank_history.get(identifier, [])) for identifier in current
            }
            parent_ids = select_bottom(current, ranks, profile.optimize_percent)
            origin_by_child: dict[str, SequenceState] = {}
            for inner in range(1, profile.abranklift_inner_rounds + 1):
                if not parent_ids:
                    break
                label = f"outer{outer:03d}_inner{inner:02d}"
                evaluation: dict[str, dict[str, str]] = {}
                pairs: list[dict[str, str]] = []
                child_rows: dict[str, dict[str, str]] = {}
                proposed_count = 0
                seen = {(row["VH"], row["VL"]) for row in current.values()}
                for parent_id in parent_ids:
                    parent = current[parent_id]
                    state = SequenceState(parent["VH"], parent["VL"])
                    masks = masker(state.vh, state.vl)
                    actions, audit = top_policy_mutations(
                        scorer,
                        parent,
                        state,
                        masks,
                        scorer.mutation_policy,
                        profile.abranklift_candidate_budget,
                        exclude_state=origin_by_child.get(parent_id) if inner == 2 else None,
                    )
                    policy_calls += 1
                    proposed_count += len(actions)
                    cohort = f"cohort_{hashlib.sha256(parent_id.encode()).hexdigest()[:16]}"
                    evaluation[parent_id] = {**parent, "object_id": cohort}
                    for action_index, action in enumerate(actions, start=1):
                        child_state = apply_action(state, action, masks, scorer.mutation_policy)
                        if (child_state.vh, child_state.vl) in seen:
                            continue
                        seen.add((child_state.vh, child_state.vl))
                        child_id = f"{parent_id}_{label}_mutation{action_index:03d}"
                        child = {
                            "object_id": cohort,
                            "record_id": child_id,
                            "antigen_sequence": parent["antigen_sequence"],
                            "VH": child_state.vh,
                            "VL": child_state.vl,
                            "parent_id": parent_id,
                            "action_chain": str(action.chain),
                            "action_position": str(action.position),
                            "action_target_aa": str(action.target_aa),
                        }
                        child_rows[child_id] = child
                        evaluation[child_id] = child
                        pairs.append(
                            {
                                "object_id": cohort,
                                "pair_id": f"{label}_pair{len(pairs) + 1:06d}",
                                "left_record_id": parent_id,
                                "right_record_id": child_id,
                            }
                        )
                    round_reports.append({"label": label, "parent_id": parent_id, "policy": audit})
                if not pairs:
                    round_reports.append({"label": label, "status": "no_unique_legal_children"})
                    break
                comparison_ranks, pair_rows, acr_report = _run_rank(
                    evaluation,
                    destination / f"acrrank_{label}",
                    acrrank_resources,
                    profile.ranking_batch_size,
                    pairs=pairs,
                    runner=rank_runner,
                )
                predictions = {row["pair_id"]: row for row in pair_rows}
                accepted: dict[str, str] = {}
                for parent_id in parent_ids:
                    eligible = []
                    for pair in pairs:
                        if pair["left_record_id"] != parent_id:
                            continue
                        prediction = predictions[pair["pair_id"]]
                        child_id = pair["right_record_id"]
                        if (
                            prediction["prediction"] == "right_stronger"
                            and comparison_ranks[child_id] < comparison_ranks[parent_id]
                        ):
                            eligible.append(child_id)
                    if eligible:
                        winner = min(eligible, key=lambda identifier: (comparison_ranks[identifier], identifier))
                        parent = current.pop(parent_id)
                        child = child_rows[winner]
                        current[winner] = {
                            key: child[key]
                            for key in ("object_id", "record_id", "antigen_sequence", "VH", "VL")
                        }
                        current[winner]["object_id"] = parent["object_id"]
                        history_sources[winner] = list(history_sources.get(parent_id, []))
                        accepted[parent_id] = winner
                        if inner == 1:
                            origin_by_child[winner] = SequenceState(parent["VH"], parent["VL"])
                        lineage.append(
                            {
                                "outer_iteration": outer,
                                "inner_round": inner,
                                "parent_id": parent_id,
                                "selected_child_id": winner,
                                "strict_acrrank_improvement": True,
                                "action": {
                                    "chain": child["action_chain"],
                                    "position": int(child["action_position"]),
                                    "target_aa": child["action_target_aa"],
                                },
                            }
                        )
                round_reports.append(
                    {
                        "label": label,
                        "status": "complete",
                        "proposed": proposed_count,
                        "accepted": len(accepted),
                        "acrrank": acr_report,
                    }
                )
                if not accepted:
                    break
                parent_ids = list(accepted.values())
                ranks, _, _ = _run_rank(
                    current,
                    destination / f"acrrank_{label}_retained",
                    acrrank_resources,
                    profile.ranking_batch_size,
                    runner=rank_runner,
                )
            ranks, _, final_report = _run_rank(
                current,
                destination / f"acrrank_outer{outer:03d}_final",
                acrrank_resources,
                profile.ranking_batch_size,
                runner=rank_runner,
            )
            rank_history = {
                identifier: history_sources.get(identifier, []) + [(ranks[identifier], len(current))]
                for identifier in current
            }
        if policy_calls == 0:
            raise RuntimeError("no parent reached AbRankLift policy inference")
        selected, retention = select_retained(
            current,
            ranks,
            rank_history,
            expected_history_length=profile.iterations + 1,
            final_top_percent=profile.final_top_percent,
            persistent_top_percent=profile.persistent_top_percent,
            retention_rule=profile.retention_rule,
            final_top_k=profile.final_top_k,
        )
        _write_csv(
            destination / "AbGROLoop_candidates.csv",
            selected,
            ("object_id", "record_id", "antigen_sequence", "VH", "VL"),
        )
        ranked_rows = []
        final_candidate_count = len(current)
        for row in selected:
            ranked_rows.append(
                {
                    **row,
                    "rank": ranks[row["record_id"]],
                    "candidate_count": final_candidate_count,
                }
            )
        _write_csv(
            destination / "AbGROLoop_ranking.csv",
            ranked_rows,
            (
                "object_id",
                "record_id",
                "rank",
                "candidate_count",
                "antigen_sequence",
                "VH",
                "VL",
            ),
        )
        _atomic_json(destination / "lineage.json", lineage)
        _atomic_json(destination / "rounds.json", round_reports)
        summary = {
            "schema": "abgroloop.closed-loop.v1",
            "status": "PASS",
            "profile": asdict(profile),
            "profile_mode": "publication" if profile == PUBLISHED_PROFILE else "custom",
            "components": {
                "selabgen": {
                    "weighted_inference": True,
                    "raw_draws": profile.selabgen_raw_draws,
                },
                "acrrank": {"weighted_inference": True, "same_antigen_group_only": True},
                "abranklift": {"weighted_inference": True, "policy_calls": policy_calls},
            },
            "initial_candidate_count": len(_read_csv(destination / "initial_candidates.csv")),
            "retained_candidate_count": len(selected),
            "retention": retention,
            "semantics": {
                "rank_one": "predicted strongest within the same antigen-specific group",
                "affinity_measured": False,
                "clinical_evidence": False,
            },
            "component_reports": {"initial_acrrank": initial_report, "final_acrrank": final_report},
            "outputs": {
                "candidates": "AbGROLoop_candidates.csv",
                "candidates_sha256": _sha256(destination / "AbGROLoop_candidates.csv"),
                "ranking": "AbGROLoop_ranking.csv",
                "ranking_sha256": _sha256(destination / "AbGROLoop_ranking.csv"),
            },
        }
        _atomic_json(destination / "AbGROLoop_summary.json", summary)
        return summary
    except BaseException:
        _atomic_json(destination / "AbGROLoop_failure.json", {"status": "FAILED"})
        raise
