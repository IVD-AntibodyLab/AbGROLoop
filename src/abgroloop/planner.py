from __future__ import annotations
from typing import Any, Mapping
from .contracts import validate_config

def build_plan(config: Mapping[str, Any]) -> dict[str, Any]:
    normalized = validate_config(config)
    mode = normalized["mode"]
    if mode == "generate": stages = ["validate_input", "selabgen_generate", "write_lineage"]
    elif mode == "generate_rank": stages = ["validate_input", "selabgen_generate", "acrrank_rank_same_object", "write_lineage"]
    elif mode == "rank_existing": stages = ["validate_records", "acrrank_rank_same_object", "write_lineage"]
    else: stages = ["validate_input", "acrrank_rank_parent_cohort", "abranklift_propose_legal_mutants", "acrrank_rank_parent_plus_mutants", "outer_loop_selection", "write_lineage"]
    return {"schema": "abgroloop.run_plan.v1", "mode": mode, "status": "READY_FOR_GENERATION_OR_RANKING_REVIEW" if mode in ("generate", "generate_rank", "rank_existing") else "BLOCKED_PENDING_ABRANKLIFT_GATES", "stages": stages, "normalized": normalized, "gates": {"private_visibility": "pass", "model_sha256_before_load": "required", "same_antigen_grouping": "required_for_acrrank", "abranklift_deployment_ready": "BLOCKED: manifest declares deployment_ready=false", "acr_comparator_equivalence": "BLOCKED: independent equivalence test pending"}}
