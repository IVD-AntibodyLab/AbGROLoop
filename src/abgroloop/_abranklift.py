"""Public AbRankLift inference primitives.

The module exposes the reviewed legal mutation space, ANARCII-derived IMGT
masks, a strict published-weight loader, and deterministic top-policy proposal
selection.  Comparator acceptance remains the responsibility of the outer
AbGROLoop pipeline; policy scores are never presented as affinity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from ._abranklift_model import AA, AA_TO_ID, NETWORK_SCHEMA, RankLiftNetwork, collate_interactions


WEIGHT_SCHEMA = "abgroloop.abranklift.weights.v1"
COMPONENT_NAME = "AbRankLift"
CANDIDATE_BUDGET = 64
ROUNDS = 2
ACTIONS_PER_ROUND = 1
CUBLAS_WORKSPACE_CONFIG = ":4096:8"
STOP = "STOP"
EXPECTED_MUTATION_POLICY = {
    "allowed_regions": ["HCDR1", "HCDR2", "HCDR3", "LCDR1", "LCDR2", "LCDR3"],
    "numbering_scheme": "imgt",
    "numbering_backend": "ANARCII",
    "allow_indels": False,
    "forbid_cysteine_creation": True,
    "forbid_nglyco_motif_creation": True,
    "forbid_noncanonical_residues": True,
    "max_actions_per_round": ACTIONS_PER_ROUND,
}


def _canonical(value: Any) -> Any:
    if is_dataclass(value):
        value = asdict(value)
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite numbers are forbidden in stable identities")
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"unsupported stable-identity value: {type(value).__name__}")


def stable_hash(value: Any) -> str:
    payload = json.dumps(
        _canonical(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True, order=True)
class MutationAction:
    chain: str
    position: int
    target_aa: str

    def __post_init__(self) -> None:
        if self.chain == STOP:
            if self.position != -1 or self.target_aa != STOP:
                raise ValueError("STOP must be represented as (STOP, -1, STOP)")
            return
        if self.chain not in {"H", "L"}:
            raise ValueError("chain must be H, L, or STOP")
        if self.position < 0:
            raise ValueError("mutation position must be non-negative")
        if self.target_aa not in AA:
            raise ValueError("target amino acid must be canonical")

    @property
    def is_stop(self) -> bool:
        return self.chain == STOP

    @classmethod
    def stop(cls) -> "MutationAction":
        return cls(STOP, -1, STOP)

    def as_dict(self) -> dict[str, str | int]:
        return {"chain": self.chain, "position": self.position, "target_aa": self.target_aa}

    @property
    def key(self) -> tuple[str, int, str]:
        return self.chain, int(self.position), self.target_aa


@dataclass(frozen=True)
class MutationPolicy:
    forbid_cysteine_creation: bool = True
    forbid_nglyco_motif_creation: bool = True
    forbid_noncanonical_residues: bool = True


@dataclass(frozen=True)
class SequenceState:
    vh: str
    vl: str

    def __post_init__(self) -> None:
        if not self.vh or not self.vl:
            raise ValueError("VH and VL must both be non-empty")
        if self.vh != self.vh.upper() or self.vl != self.vl.upper() or set(self.vh + self.vl) - set(AA):
            raise ValueError("VH/VL must contain uppercase canonical residues only")

    @property
    def sequence_id(self) -> str:
        return stable_hash([self.vh, self.vl])


def _nglyco_sites(sequence: str) -> set[int]:
    return {
        index
        for index in range(max(0, len(sequence) - 2))
        if sequence[index] == "N" and sequence[index + 1] != "P" and sequence[index + 2] in {"S", "T"}
    }


def apply_action(
    state: SequenceState,
    action: MutationAction,
    masks: Mapping[str, Sequence[bool]],
    policy: MutationPolicy = MutationPolicy(),
) -> SequenceState:
    if action.is_stop:
        return state
    sequence = state.vh if action.chain == "H" else state.vl
    mask = masks.get(action.chain)
    if mask is None or len(mask) != len(sequence):
        raise ValueError(f"missing or wrong-length editable mask for chain {action.chain}")
    if action.position >= len(sequence):
        raise ValueError("mutation position is outside the chain")
    if not bool(mask[action.position]):
        raise ValueError("mutation position is outside the permitted CDR mask")
    if sequence[action.position] == action.target_aa:
        raise ValueError("a substitution must change the residue")
    if policy.forbid_cysteine_creation and action.target_aa == "C" and sequence[action.position] != "C":
        raise ValueError("new cysteine creation is forbidden")
    changed = sequence[: action.position] + action.target_aa + sequence[action.position + 1 :]
    if policy.forbid_nglyco_motif_creation and (_nglyco_sites(changed) - _nglyco_sites(sequence)):
        raise ValueError("new N-linked glycosylation motif creation is forbidden")
    return SequenceState(changed, state.vl) if action.chain == "H" else SequenceState(state.vh, changed)


def legal_actions(
    state: SequenceState,
    masks: Mapping[str, Sequence[bool]],
    policy: MutationPolicy = MutationPolicy(),
    *,
    include_stop: bool = True,
) -> list[MutationAction]:
    actions: list[MutationAction] = []
    for chain, sequence in (("H", state.vh), ("L", state.vl)):
        mask = masks.get(chain)
        if mask is None or len(mask) != len(sequence):
            raise ValueError(f"missing or wrong-length editable mask for chain {chain}")
        for position, editable in enumerate(mask):
            if not editable:
                continue
            for target in AA:
                if target == sequence[position]:
                    continue
                action = MutationAction(chain, position, target)
                try:
                    apply_action(state, action, masks, policy)
                except ValueError:
                    continue
                actions.append(action)
    if include_stop:
        actions.append(MutationAction.stop())
    return actions


def infer_action(parent: SequenceState, child: SequenceState) -> MutationAction:
    if len(parent.vh) != len(child.vh) or len(parent.vl) != len(child.vl):
        raise ValueError("AbRankLift permits substitutions only, not indels")
    changes = [
        MutationAction(chain, index, new)
        for chain, before, after in (("H", parent.vh, child.vh), ("L", parent.vl, child.vl))
        for index, (old, new) in enumerate(zip(before, after))
        if old != new
    ]
    if not changes:
        return MutationAction.stop()
    if len(changes) != 1:
        raise ValueError("one round must contain exactly one substitution")
    return changes[0]


def mutation_policy_from_metadata(metadata: Mapping[str, Any]) -> MutationPolicy:
    raw = metadata.get("mutation_policy", {})
    if not isinstance(raw, Mapping):
        raise ValueError("published mutation policy is malformed")
    if dict(raw) != EXPECTED_MUTATION_POLICY:
        raise ValueError("published mutation policy differs from the released contract")
    fields = (
        "forbid_cysteine_creation",
        "forbid_nglyco_motif_creation",
        "forbid_noncanonical_residues",
    )
    return MutationPolicy(**{field: bool(raw.get(field, True)) for field in fields})


def masks_with_anarcii(vh: str, vl: str, scheme: str = "imgt") -> dict[str, list[bool]]:
    """Create exact IMGT CDR masks with the pinned ANARCII backend."""

    if importlib.metadata.version("abnumber") != "0.4.4" or importlib.metadata.version("anarcii") != "2.0.5":
        raise RuntimeError("AbRankLift requires abnumber==0.4.4 and anarcii==2.0.5")
    try:
        from abnumber import Chain
    except ImportError as error:  # pragma: no cover - version lookup normally fails first.
        raise RuntimeError("AbNumber and ANARCII are required for AbRankLift") from error
    numbered_by_chain, numbering_errors = Chain.batch(
        {"H": vh, "L": vl}, scheme=scheme, use_anarcii=True
    )
    if numbering_errors:
        raise ValueError(f"ANARCII numbering failed: {numbering_errors}")
    result: dict[str, list[bool]] = {}
    for chain, sequence in (("H", vh), ("L", vl)):
        numbered = numbered_by_chain.get(chain)
        if numbered is None:
            raise ValueError(f"ANARCII returned no numbered {chain} chain")
        if chain == "H" and not bool(numbered.is_heavy_chain()):
            raise ValueError("ANARCII did not classify VH as a heavy chain")
        if chain == "L" and not bool(numbered.is_light_chain()):
            raise ValueError("ANARCII did not classify VL as a light chain")
        numbered_rows = list(numbered)
        numbered_sequence = "".join(str(residue) for _position, residue in numbered_rows)
        if not numbered_sequence or not sequence.startswith(numbered_sequence):
            raise ValueError(f"ANARCII numbered residues do not map to the {chain} chain prefix")
        tail = sequence[len(numbered_sequence) :]
        reported_tail = str(getattr(numbered, "tail", "") or "")
        if reported_tail and tail != reported_tail:
            raise ValueError(f"ANARCII {chain} tail does not reproduce the input chain")
        variable_mask = [bool(position.is_in_cdr()) for position, _residue in numbered_rows]
        regions = {
            str(position.get_region())
            for position, _residue in numbered_rows
            if position.is_in_cdr()
        }
        if regions != {"CDR1", "CDR2", "CDR3"}:
            raise ValueError(f"ANARCII {chain} chain lacks complete CDR1/CDR2/CDR3 annotation")
        mask = variable_mask + [False] * len(tail)
        if len(mask) != len(sequence) or not any(mask):
            raise ValueError(f"ANARCII returned an invalid {chain} edit mask")
        result[chain] = mask
    return result


def top_policy_mutations(
    scorer: Any,
    parent: Mapping[str, Any],
    state: SequenceState,
    masks: Mapping[str, Sequence[bool]],
    mutation_policy: MutationPolicy,
    budget: int = CANDIDATE_BUDGET,
    *,
    exclude_state: SequenceState | None = None,
) -> tuple[list[MutationAction], dict[str, Any]]:
    """Score the complete legal space, then select the deterministic top budget."""

    if int(budget) != CANDIDATE_BUDGET:
        raise ValueError(f"published AbRankLift requires candidate budget {CANDIDATE_BUDGET}")
    mutations = legal_actions(state, masks, mutation_policy, include_stop=False)
    if exclude_state is not None:
        mutations = [
            action
            for action in mutations
            if apply_action(state, action, masks, mutation_policy) != exclude_state
        ]
    stop = MutationAction.stop()
    scores = scorer(parent, state, masks, mutations + [stop])
    expected = {action.key for action in mutations + [stop]}
    if set(scores) != expected:
        raise ValueError("published policy did not score the complete legal action space")
    if any(not math.isfinite(float(scores[key])) for key in expected):
        raise ValueError("published policy produced a non-finite action score")
    ordered = sorted(mutations, key=lambda action: (-float(scores[action.key]), action.key))
    selected = ordered[: min(CANDIDATE_BUDGET, len(ordered))]
    return selected, {
        "complete_legal_mutations": len(mutations),
        "effective_budget": len(selected),
        "stop_policy_logp": float(scores[stop.key]),
        "selected_policy_logp": {
            stable_hash(action.as_dict()): float(scores[action.key]) for action in selected
        },
    }


class FrozenPolicyScorer:
    """Strict loader and action scorer for the published AbRankLift weight file."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        expected_sha256: str,
        device: str = "auto",
    ) -> None:
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("PyTorch is required for AbRankLift inference") from error
        self.torch = torch
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        observed = file_sha256(path)
        if observed.lower() != str(expected_sha256).lower():
            raise ValueError(f"AbRankLift weight SHA-256 mismatch: expected {expected_sha256}, observed {observed}")
        requested = "cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device
        self.device = torch.device(requested)
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("requested CUDA device is unavailable")
            if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != CUBLAS_WORKSPACE_CONFIG:
                raise RuntimeError(f"set CUBLAS_WORKSPACE_CONFIG={CUBLAS_WORKSPACE_CONFIG} before CUDA initialization")
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if not isinstance(payload, Mapping):
                raise ValueError("weight payload must be a mapping")
            if payload.get("schema") != WEIGHT_SCHEMA or payload.get("component") != COMPONENT_NAME:
                raise ValueError("weight schema/component is incompatible")
            expected_fields = {
                "schema",
                "component",
                "network_schema",
                "network_config",
                "mutation_policy",
                "candidate_budget",
                "rounds",
                "actions_per_round",
                "state_dict",
            }
            if set(payload) != expected_fields:
                raise ValueError("weight container has unexpected metadata fields")
            if payload.get("network_schema") != NETWORK_SCHEMA:
                raise ValueError("weight network schema is incompatible")
            if int(payload.get("candidate_budget", -1)) != CANDIDATE_BUDGET:
                raise ValueError("weight candidate budget is incompatible")
            if int(payload.get("rounds", -1)) != ROUNDS or int(payload.get("actions_per_round", -1)) != ACTIONS_PER_ROUND:
                raise ValueError("weight round/action contract is incompatible")
            if not isinstance(payload.get("network_config"), Mapping) or not isinstance(payload.get("state_dict"), Mapping):
                raise ValueError("weight network metadata/state_dict is missing")
            self.network = RankLiftNetwork(payload["network_config"])
            self.network.load_state_dict(payload["state_dict"], strict=True)
        except Exception as error:
            raise ValueError(f"AbRankLift weight reconstruction failed: {error}") from error
        self.network = self.network.float().to(self.device).eval()
        if any(parameter.dtype != torch.float32 for parameter in self.network.parameters()):
            raise ValueError("AbRankLift inference requires float32 parameters")
        self.metadata = {key: value for key, value in payload.items() if key != "state_dict"}
        self.candidate_budget = CANDIDATE_BUDGET
        self.rounds = ROUNDS
        self.actions_per_round = ACTIONS_PER_ROUND
        self.mutation_policy = mutation_policy_from_metadata(self.metadata)

    def __call__(
        self,
        parent_row: Mapping[str, Any],
        state: SequenceState,
        masks: Mapping[str, Sequence[bool]],
        actions: Sequence[MutationAction],
    ) -> dict[tuple[str, int, str], float]:
        if not actions:
            return {}
        record = {
            "antigen_sequence": parent_row["antigen_sequence"],
            "vh": state.vh,
            "vl": state.vl,
            "edit_mask_vh": list(masks["H"]),
            "edit_mask_vl": list(masks["L"]),
        }
        batch = collate_interactions(
            [record],
            max_antigen_length=int(self.network.config["max_antigen_length"]),
            max_chain_length=int(self.network.config["max_chain_length"]),
            device=self.device,
        )
        with self.torch.no_grad(), self.torch.autocast(device_type=self.device.type, enabled=False):
            encoded = self.network(batch)
            location_logp = self.torch.log_softmax(encoded["location_logits"][0], dim=-1)
            residue_logp = self.torch.log_softmax(encoded["residue_logits"][0], dim=-1)
        heavy_width = int(encoded["vh_width"])
        stop_index = int(encoded["location_logits"].shape[1] - 1)
        scores: dict[tuple[str, int, str], float] = {}
        for action in actions:
            if action.is_stop:
                score = float(location_logp[stop_index].cpu())
            else:
                location = int(action.position) + (heavy_width if action.chain == "L" else 0)
                score = float((location_logp[location] + residue_logp[location, AA_TO_ID[action.target_aa]]).cpu())
            if not math.isfinite(score):
                raise ValueError("AbRankLift policy produced a non-finite action score")
            scores[action.key] = score
        if len(scores) != len(actions):
            raise ValueError("action list contains duplicate actions")
        return scores
