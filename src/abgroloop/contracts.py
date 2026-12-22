from __future__ import annotations

from math import ceil
from typing import Any, Mapping

from .errors import ConfigError

MODES = ("generate", "generate_rank", "full_loop", "rank_existing", "optimize_existing")
RETENTION_RULES = ("final_round", "persistent", "both", "either")

def _pos(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ConfigError(f"{name} must be a positive integer")
    return value

def _frac(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < float(value) <= 1:
        raise ConfigError(f"{name} must be in (0,1]")
    return float(value)

def validate_config(config: Mapping[str, Any]) -> dict[str, Any]:
    mode = config.get("mode")
    if mode not in MODES:
        raise ConfigError(f"mode must be one of {MODES}")
    generation = config.get("generation", {})
    ranking = config.get("ranking", {})
    optimization = config.get("optimization", {})
    security = config.get("security", {})
    raw = _pos(generation.get("raw_draws"), "generation.raw_draws")
    block = _pos(generation.get("block_size"), "generation.block_size")
    if raw % block:
        raise ConfigError("raw_draws must be divisible by block_size")
    if raw != 100 and not generation.get("allow_noncanonical_count", False):
        raise ConfigError("the frozen SelAbGen runner currently accepts raw_draws=100 only")
    if ranking.get("pair_mode", "none") not in ("none", "all"):
        raise ConfigError("ranking.pair_mode must be none or all")
    outer = _pos(optimization.get("outer_iterations"), "optimization.outer_iterations")
    low = _frac(optimization.get("optimize_fraction"), "optimization.optimize_fraction")
    final = _frac(optimization.get("final_top_fraction"), "optimization.final_top_fraction")
    persistent = _frac(optimization.get("persistent_top_fraction"), "optimization.persistent_top_fraction")
    rule = optimization.get("retention_rule")
    if rule not in RETENTION_RULES:
        raise ConfigError(f"optimization.retention_rule must be one of {RETENTION_RULES}")
    if _pos(optimization.get("candidate_budget"), "optimization.candidate_budget") != 64:
        raise ConfigError("candidate_budget is frozen at 64")
    if _pos(optimization.get("inner_rounds"), "optimization.inner_rounds") != 2:
        raise ConfigError("inner_rounds is frozen at 2")
    if _pos(optimization.get("actions_per_round"), "optimization.actions_per_round") != 1:
        raise ConfigError("actions_per_round is frozen at 1")
    if optimization.get("cdr_scheme") != "imgt":
        raise ConfigError("cdr_scheme must remain imgt")
    for name in ("allow_indels", "allow_new_cysteine", "allow_nglyco", "allow_noncanonical", "stop_if_no_strict_improvement"):
        if type(optimization.get(name)) is not bool:
            raise ConfigError(f"optimization.{name} must be boolean")
    if security.get("verify_model_sha256") is not True or security.get("weights_only") is not True or security.get("private_only") is not True:
        raise ConfigError("SHA verification, weights_only loading, and private_only are mandatory")
    return {"mode": mode, "raw_draws": raw, "block_size": block, "outer_iterations": outer, "optimize_fraction": low, "final_top_fraction": final, "persistent_top_fraction": persistent, "retention_rule": rule, "candidate_budget": 64, "inner_rounds": 2, "actions_per_round": 1}

def selection_count(count: int, fraction: float) -> int:
    return 0 if count < 1 else max(1, min(count, ceil(count * float(fraction))))

def select_low_rank_ids(rows: list[Mapping[str, Any]], fraction: float) -> list[str]:
    ordered = sorted(rows, key=lambda row: (int(row["rank"]), str(row["record_id"])))
    return [str(row["record_id"]) for row in ordered[-selection_count(len(ordered), fraction):]]

def retained_ids(history: list[Mapping[str, int]], final_fraction: float, persistent_fraction: float, rule: str) -> set[str]:
    if not history:
        return set()
    final = history[-1]
    final_limit = selection_count(len(final), final_fraction)
    final_ids = {key for key, rank in final.items() if rank <= final_limit}
    common = set(final)
    for round_ranks in history:
        common &= set(round_ranks)
    persistent_ids = {key for key in common if all(round_ranks[key] <= selection_count(len(round_ranks), persistent_fraction) for round_ranks in history)}
    if rule == "final_round": return final_ids
    if rule == "persistent": return persistent_ids
    if rule == "both": return final_ids & persistent_ids
    if rule == "either": return final_ids | persistent_ids
    raise ConfigError(f"unknown retention rule: {rule}")
