"""ACRRank neural scorer used by the public AbGROLoop runtime.

The module deliberately imports PyTorch only when weighted inference is
requested.  Validation and package inspection therefore work on machines that
do not have the GPU environment installed yet.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path
from typing import Any, Mapping


WEIGHT_SCHEMA = "abgroloop.acrrank.weights.v1"
DEFAULT_ARCHITECTURE = {
    "conditioned": True,
    "width": 96,
    "queries": 4,
    "heads": 4,
    "dropout": 0.1,
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_architecture(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return a normalized architecture or reject a changed network."""
    if not isinstance(value, Mapping):
        raise ValueError("ACRRank architecture must be a mapping")
    result = {
        "conditioned": value.get("conditioned"),
        "width": value.get("width"),
        "queries": value.get("queries"),
        "heads": value.get("heads"),
        "dropout": value.get("dropout"),
    }
    if result != DEFAULT_ARCHITECTURE:
        raise ValueError(
            "ACRRank architecture differs from the released conditioned scorer"
        )
    return result


@lru_cache(maxsize=1)
def _network_classes():
    import math
    import torch
    from torch import nn
    from torch.nn import functional as functional

    class ResidueAttention(nn.Module):
        def __init__(self, features: int, width: int, heads: int, dropout: float):
            super().__init__()
            self.heads = heads
            self.head_width = width // heads
            self.dropout = dropout
            self.residue_projection = nn.Linear(features, width, bias=False)
            self.memory_norm = nn.LayerNorm(width)
            self.key_value = nn.Linear(width, 2 * width, bias=False)
            self.query_projection = nn.Linear(width, width, bias=False)
            self.read_projection = nn.Linear(width, width, bias=False)

        def forward(
            self,
            queries,
            residues,
            valid,
            record_to_memory=None,
            *,
            zero_padded: bool = False,
        ):
            if not (residues.is_cuda and torch.is_autocast_enabled()):
                residues = residues.to(self.residue_projection.weight.dtype)
            if not zero_padded:
                residues = residues.masked_fill(~valid.unsqueeze(-1), 0)
            memory = self.memory_norm(self.residue_projection(residues))
            key, value = self.key_value(memory).chunk(2, dim=-1)
            has_residues = valid.any(dim=-1)
            safe_mask = valid.clone()
            safe_mask[:, 0] |= ~has_residues

            records, queries_per_record, width = queries.shape
            projected = self.query_projection(queries)
            if record_to_memory is not None:
                has_residues = has_residues.index_select(0, record_to_memory)
                if memory.shape[0] == 1:
                    projected = projected.reshape(1, -1, width)
                else:
                    key = key.index_select(0, record_to_memory)
                    value = value.index_select(0, record_to_memory)
                    safe_mask = safe_mask.index_select(0, record_to_memory)

            def split_heads(values):
                return values.unflatten(-1, (self.heads, self.head_width)).transpose(1, 2)

            read = functional.scaled_dot_product_attention(
                split_heads(projected),
                split_heads(key),
                split_heads(value),
                attn_mask=safe_mask[:, None, None, :],
                dropout_p=self.dropout if self.training else 0.0,
            )
            read = read.transpose(1, 2).reshape(records, queries_per_record, width)
            return self.read_projection(read).masked_fill(
                ~has_residues[:, None, None], 0
            )

    class ACRRankNetwork(nn.Module):
        def __init__(
            self,
            conditioned: bool,
            width: int = 96,
            queries: int = 4,
            heads: int = 4,
            dropout: float = 0.1,
        ):
            super().__init__()
            if width < 1 or heads < 1 or width % heads or queries < 1:
                raise ValueError("invalid ACRRank attention dimensions")
            if not 0 <= dropout < 1:
                raise ValueError("dropout must be in [0, 1)")
            self.conditioned = conditioned

            def learned_queries(count: int):
                return nn.Parameter(torch.randn(count, width) / math.sqrt(width))

            self.vh_queries = learned_queries(queries)
            self.vl_queries = learned_queries(queries)
            self.antigen_queries = learned_queries(2 * queries)
            self.vh_attention = ResidueAttention(768, width, heads, dropout)
            self.vl_attention = ResidueAttention(768, width, heads, dropout)
            self.antigen_attention = ResidueAttention(1152, width, heads, dropout)
            self.query_norm = nn.LayerNorm(width)
            self.fallback = nn.ModuleList(nn.Linear(24, width) for _ in range(3))
            self.score = nn.Sequential(
                nn.LayerNorm(4 * queries * width + 3),
                nn.Linear(4 * queries * width + 3, 2 * width),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(2 * width, width),
                nn.GELU(),
                nn.Linear(width, 1),
            )

        def _with_fallback(self, read, fallback, present, chain: int):
            substitute = self.fallback[chain](fallback[:, chain, :])
            return torch.where(
                present[:, chain, None, None], read, substitute[:, None, :]
            )

        def forward(self, batch):
            present = batch["present"]
            fallback = batch["fallback"]
            antigen, antigen_valid = batch["antigen"]
            vh, vh_valid = batch["VH"]
            vl, vl_valid = batch["VL"]
            zero_padded = batch.get("zero_padded", False)
            records = present.shape[0]
            heavy = self.vh_attention(
                self.vh_queries.expand(records, -1, -1),
                vh,
                vh_valid,
                zero_padded=zero_padded,
            )
            light = self.vl_attention(
                self.vl_queries.expand(records, -1, -1),
                vl,
                vl_valid,
                zero_padded=zero_padded,
            )
            heavy = self._with_fallback(heavy, fallback, present, 1)
            light = self._with_fallback(light, fallback, present, 2)
            antibody = torch.cat((heavy, light), dim=1)
            antigen_queries = self.antigen_queries.expand(records, -1, -1)
            if self.conditioned:
                antigen_queries = antigen_queries + antibody
            antigen_read = self.antigen_attention(
                self.query_norm(antigen_queries),
                antigen,
                antigen_valid,
                batch.get("antigen_index"),
                zero_padded=zero_padded,
            )
            antigen_read = self._with_fallback(
                antigen_read, fallback, present, 0
            )
            features = torch.cat(
                (
                    antigen_read.flatten(1),
                    antibody.flatten(1),
                    present.to(antigen_read.dtype),
                ),
                dim=-1,
            )
            return self.score(features).squeeze(-1)

    return ACRRankNetwork


def build_network(architecture: Mapping[str, Any], device):
    normalized = validate_architecture(architecture)
    network = _network_classes()(**normalized)
    return network.to(device)


def load_released_network(
    path: str | Path,
    expected_sha256: str,
    device,
):
    """Load the inference-only weight container after its outer hash check."""
    source = Path(path).expanduser().resolve(strict=True)
    if sha256_file(source) != expected_sha256:
        raise ValueError("ACRRank weight SHA-256 differs from the release lock")
    import torch

    value = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(value, Mapping) or value.get("schema") != WEIGHT_SCHEMA:
        raise ValueError(f"ACRRank weights must use schema {WEIGHT_SCHEMA}")
    expected_fields = {
        "schema",
        "component",
        "architecture",
        "rank_scope",
        "rank_orientation",
        "cross_group_score_comparison",
        "state_dict",
    }
    if set(value) != expected_fields:
        raise ValueError("ACRRank weight container has unexpected metadata fields")
    if value.get("component") != "ACRRank":
        raise ValueError("ACRRank weight container names another component")
    if value.get("rank_scope") != "within_antigen_group":
        raise ValueError("ACRRank rank scope differs from the released contract")
    if value.get("rank_orientation") != "rank_1_predicted_strongest":
        raise ValueError("ACRRank rank orientation differs from the released contract")
    if value.get("cross_group_score_comparison") is not False:
        raise ValueError("ACRRank must forbid cross-group score comparisons")
    architecture = validate_architecture(value.get("architecture", {}))
    state = value.get("state_dict")
    if not isinstance(state, Mapping) or not state:
        raise ValueError("ACRRank weight container has no state_dict")
    if not all(isinstance(name, str) and torch.is_tensor(tensor) for name, tensor in state.items()):
        raise ValueError("ACRRank state_dict must contain named tensors only")
    model = build_network(architecture, device)
    model.load_state_dict(state, strict=True)
    model.eval()
    model.requires_grad_(False)
    return model, {
        "schema": WEIGHT_SCHEMA,
        "sha256": expected_sha256,
        "architecture": architecture,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
    }


def score_feature_store(model, store, record_count: int, device, batch_size: int):
    if batch_size < 1:
        raise ValueError("ACRRank batch_size must be positive")
    import numpy as np
    import torch

    model.eval()
    indexes = np.arange(record_count, dtype=np.int64)
    lengths = store.lengths[indexes]
    order = indexes[np.lexsort((lengths[:, 2], lengths[:, 1], lengths[:, 0]))]
    scores = np.full(record_count, np.nan, dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            values = model(store.batch(batch, device)).float()
            scores[batch] = values.cpu().numpy()
    if not bool(np.isfinite(scores).all()):
        raise ValueError("ACRRank produced non-finite scores")
    return scores
