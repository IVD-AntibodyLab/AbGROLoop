"""AbRankLift inference network.

This module contains only the architecture and tensor collation needed to
reconstruct the published policy checkpoint.  Training and dataset code are
intentionally excluded from the release package.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence


AA = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_ID = {aa: index for index, aa in enumerate(AA)}
PAD_ID = 20
UNK_ID = 21
NETWORK_SCHEMA = "abgroloop.abranklift.network.v1"


try:  # Keep metadata and CLI commands importable without the ML environment.
    import torch
    from torch import nn
    from torch.nn import functional as F
except ModuleNotFoundError:  # pragma: no cover - exercised on packaging hosts.
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

    class _TorchRequired:
        def __init__(self, *_: Any, **__: Any) -> None:
            raise RuntimeError("PyTorch is required for AbRankLift inference")

    class _NNFallback:
        Module = _TorchRequired

    nn = _NNFallback()  # type: ignore[assignment]


def require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for AbRankLift inference")


@dataclass(frozen=True)
class NetworkConfig:
    width: int = 128
    layers: int = 3
    attention_heads: int = 4
    feedforward_multiplier: int = 4
    dropout: float = 0.0
    max_antigen_length: int = 2048
    max_chain_length: int = 510
    antigen_pool_tokens: int = 128

    def validate(self) -> None:
        if self.width <= 0 or self.layers <= 0 or self.attention_heads <= 0:
            raise ValueError("width, layers and attention_heads must be positive")
        if self.width % self.attention_heads:
            raise ValueError("width must be divisible by attention_heads")
        if self.feedforward_multiplier < 1:
            raise ValueError("feedforward_multiplier must be at least one")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.max_antigen_length < 1 or self.max_chain_length < 1:
            raise ValueError("sequence length limits must be positive")
        if not 1 <= self.antigen_pool_tokens <= self.max_antigen_length:
            raise ValueError("antigen_pool_tokens must be within the antigen length limit")


def config_dict(config: NetworkConfig | Mapping[str, Any] | None) -> dict[str, Any]:
    if config is None:
        raw = asdict(NetworkConfig())
    elif isinstance(config, NetworkConfig):
        raw = asdict(config)
    else:
        raw = dict(config)
    parsed = NetworkConfig(**raw)
    parsed.validate()
    return asdict(parsed)


def _balanced_mean_pool_sequence(sequence: Any, output_size: int) -> Any:
    require_torch()
    if sequence.ndim != 2:
        raise ValueError("balanced sequence pooling expects [length, width]")
    length = int(sequence.shape[0])
    output_size = int(output_size)
    if output_size < 1 or output_size > length:
        raise ValueError("balanced sequence pooling output must be in [1, length]")
    if output_size == length:
        return sequence
    base, larger_bins = divmod(length, output_size)
    pooled: list[Any] = []
    cursor = 0
    if larger_bins:
        stop = larger_bins * (base + 1)
        pooled.append(
            sequence[:stop]
            .reshape(larger_bins, base + 1, sequence.shape[1])
            .mean(dim=1)
        )
        cursor = stop
    regular_bins = output_size - larger_bins
    if regular_bins:
        pooled.append(
            sequence[cursor:]
            .reshape(regular_bins, base, sequence.shape[1])
            .mean(dim=1)
        )
    return pooled[0] if len(pooled) == 1 else torch.cat(pooled, dim=0)


def _tokenize_one(sequence: str, maximum: int, field: str) -> list[int]:
    if not isinstance(sequence, str) or not sequence:
        raise ValueError(f"{field} must be a non-empty amino-acid sequence")
    if len(sequence) > maximum:
        raise ValueError(f"{field} length {len(sequence)} exceeds configured limit {maximum}")
    if sequence != sequence.upper() or set(sequence) - set(AA):
        raise ValueError(f"{field} must contain uppercase canonical amino acids only")
    return [AA_TO_ID[aa] for aa in sequence]


def _mask_values(value: Any, length: int, field: str) -> list[bool]:
    if value is None:
        return [False] * length
    if isinstance(value, str):
        if len(value) != length or set(value) - {"0", "1"}:
            raise ValueError(f"{field} string must contain exactly {length} zero/one values")
        return [item == "1" for item in value]
    values = [bool(item) for item in value]
    if len(values) != length:
        raise ValueError(f"{field} length does not match its chain")
    return values


def collate_interactions(
    records: Sequence[Mapping[str, Any]],
    *,
    max_antigen_length: int = 2048,
    max_chain_length: int = 510,
    device: Any = None,
) -> dict[str, Any]:
    """Convert records to the exact checkpoint tensor contract without truncation."""

    require_torch()
    if not records:
        raise ValueError("cannot collate an empty interaction batch")
    parsed: list[tuple[list[int], list[int], list[int], list[bool], list[bool]]] = []
    for index, row in enumerate(records):
        antigen = row.get("antigen_sequence", row.get("antigen"))
        vh = row.get("VH", row.get("vh"))
        vl = row.get("VL", row.get("vl"))
        antigen_tokens = _tokenize_one(antigen, max_antigen_length, f"records[{index}].antigen")
        vh_tokens = _tokenize_one(vh, max_chain_length, f"records[{index}].VH")
        vl_tokens = _tokenize_one(vl, max_chain_length, f"records[{index}].VL")
        vh_mask = _mask_values(row.get("edit_mask_vh"), len(vh_tokens), f"records[{index}].edit_mask_vh")
        vl_mask = _mask_values(row.get("edit_mask_vl"), len(vl_tokens), f"records[{index}].edit_mask_vl")
        parsed.append((antigen_tokens, vh_tokens, vl_tokens, vh_mask, vl_mask))

    def padded(values: Sequence[Sequence[int]], pad: int, dtype: Any) -> tuple[Any, Any]:
        width = max(map(len, values))
        output = torch.full((len(values), width), pad, dtype=dtype, device=device)
        valid = torch.zeros((len(values), width), dtype=torch.bool, device=device)
        for index, row in enumerate(values):
            output[index, : len(row)] = torch.as_tensor(row, dtype=dtype, device=device)
            valid[index, : len(row)] = True
        return output, valid

    antigen_tokens, antigen_mask = padded([item[0] for item in parsed], PAD_ID, torch.long)
    vh_tokens, vh_mask = padded([item[1] for item in parsed], PAD_ID, torch.long)
    vl_tokens, vl_mask = padded([item[2] for item in parsed], PAD_ID, torch.long)
    edit_mask_vh = torch.zeros_like(vh_mask)
    edit_mask_vl = torch.zeros_like(vl_mask)
    for index, (_, ht, lt, hm, lm) in enumerate(parsed):
        edit_mask_vh[index, : len(ht)] = torch.as_tensor(hm, dtype=torch.bool, device=device)
        edit_mask_vl[index, : len(lt)] = torch.as_tensor(lm, dtype=torch.bool, device=device)
    return {
        "antigen_tokens": antigen_tokens,
        "antigen_mask": antigen_mask,
        "vh_tokens": vh_tokens,
        "vh_mask": vh_mask,
        "vl_tokens": vl_tokens,
        "vl_mask": vl_mask,
        "edit_mask_vh": edit_mask_vh,
        "edit_mask_vl": edit_mask_vl,
    }


class _ResidualSequenceBlock(nn.Module):
    def __init__(self, width: int, multiplier: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.depthwise = nn.Conv1d(width, width, kernel_size=5, padding=2, groups=width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, width * multiplier),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width * multiplier, width),
            nn.Dropout(dropout),
        )

    def forward(self, value: Any, valid: Any) -> Any:
        encoded = self.norm(value) * valid[..., None]
        encoded = self.depthwise(encoded.transpose(1, 2)).transpose(1, 2)
        encoded = self.feedforward(encoded)
        return (value + encoded) * valid[..., None]


class RankLiftNetwork(nn.Module):
    """Shared sequence encoder with rank and one-step edit-policy heads."""

    def __init__(self, config: NetworkConfig | Mapping[str, Any] | None = None) -> None:
        require_torch()
        super().__init__()
        self.config = config_dict(config)
        parsed = NetworkConfig(**self.config)
        width = parsed.width
        self.token_embedding = nn.Embedding(22, width, padding_idx=PAD_ID)
        self.chain_embedding = nn.Embedding(3, width)
        self.position_embedding = nn.Embedding(
            max(parsed.max_antigen_length, parsed.max_chain_length), width
        )
        self.sequence_encoder = nn.ModuleList(
            _ResidualSequenceBlock(width, parsed.feedforward_multiplier, parsed.dropout)
            for _ in range(parsed.layers)
        )
        self.cross_attention = nn.MultiheadAttention(
            width, parsed.attention_heads, dropout=parsed.dropout, batch_first=True
        )
        self.interaction_encoder = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * parsed.feedforward_multiplier),
            nn.GELU(),
            nn.Dropout(parsed.dropout),
            nn.Linear(width * parsed.feedforward_multiplier, width),
            nn.Dropout(parsed.dropout),
        )
        self.interaction_norm = nn.LayerNorm(width)
        self.rank_head = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.LayerNorm(width), nn.Linear(width, 1)
        )
        self.location_key = nn.Linear(width, width, bias=False)
        self.location_query = nn.Linear(width, width, bias=False)
        self.stop_head = nn.Linear(width, 1)
        self.residue_head = nn.Sequential(
            nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, len(AA))
        )

    @property
    def schema(self) -> str:
        return NETWORK_SCHEMA

    def _validate_batch(self, batch: Mapping[str, Any]) -> None:
        values = {
            name: batch[name]
            for name in (
                "antigen_tokens",
                "antigen_mask",
                "vh_tokens",
                "vh_mask",
                "vl_tokens",
                "vl_mask",
            )
        }
        batch_size = int(values["antigen_tokens"].shape[0])
        for token_name, mask_name in (
            ("antigen_tokens", "antigen_mask"),
            ("vh_tokens", "vh_mask"),
            ("vl_tokens", "vl_mask"),
        ):
            tokens, mask = values[token_name], values[mask_name]
            if tokens.ndim != 2 or mask.shape != tokens.shape or int(tokens.shape[0]) != batch_size:
                raise ValueError(f"invalid {token_name}/{mask_name} tensor shapes")
            if tokens.dtype != torch.long or mask.dtype != torch.bool:
                raise TypeError(f"{token_name} must be long and {mask_name} must be bool")
            if not bool(mask.any(dim=1).all()):
                raise ValueError(f"every row must contain at least one real {token_name} residue")
            if bool(((tokens < 0) | (tokens > UNK_ID)).any()):
                raise ValueError(f"{token_name} contains an invalid token id")
        parsed = NetworkConfig(**self.config)
        if values["antigen_tokens"].shape[1] > parsed.max_antigen_length:
            raise ValueError("antigen tensor exceeds configured length limit")
        if max(values["vh_tokens"].shape[1], values["vl_tokens"].shape[1]) > parsed.max_chain_length:
            raise ValueError("antibody tensor exceeds configured chain length limit")

    def _embed(self, tokens: Any, valid: Any, chain_id: int) -> Any:
        positions = torch.arange(tokens.shape[1], device=tokens.device)[None]
        value = (
            self.token_embedding(tokens)
            + self.chain_embedding.weight[chain_id][None, None]
            + self.position_embedding(positions)
        ) * valid[..., None]
        for block in self.sequence_encoder:
            value = block(value, valid)
        return value

    def _pool_antigen(self, antigen: Any, valid: Any) -> tuple[Any, Any]:
        limit = int(self.config["antigen_pool_tokens"])
        lengths = valid.sum(dim=1)
        output_width = min(limit, int(lengths.max().item()))
        if antigen.shape[1] <= limit:
            return antigen[:, :output_width] * valid[:, :output_width, None], valid[:, :output_width]
        rows, masks = [], []
        for row, raw_length in zip(antigen, lengths):
            length = int(raw_length.item())
            sequence = row[:length]
            if length > limit:
                sequence = _balanced_mean_pool_sequence(sequence, limit)
            pooled_length = min(length, limit)
            rows.append(F.pad(sequence, (0, 0, 0, output_width - pooled_length)))
            masks.append(torch.arange(output_width, device=valid.device) < pooled_length)
        pooled = torch.stack(rows, dim=0)
        pooled_valid = torch.stack(masks, dim=0)
        return pooled * pooled_valid[..., None], pooled_valid

    def forward(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        self._validate_batch(batch)
        antigen_tokens, antigen_mask = batch["antigen_tokens"], batch["antigen_mask"]
        vh_tokens, vh_mask = batch["vh_tokens"], batch["vh_mask"]
        vl_tokens, vl_mask = batch["vl_tokens"], batch["vl_mask"]
        antigen = self._embed(antigen_tokens, antigen_mask, 0)
        antigen, antigen_mask = self._pool_antigen(antigen, antigen_mask)
        heavy = self._embed(vh_tokens, vh_mask, 1)
        light = self._embed(vl_tokens, vl_mask, 2)
        antibody = torch.cat((heavy, light), dim=1)
        antibody_mask = torch.cat((vh_mask, vl_mask), dim=1)
        current_tokens = torch.cat((vh_tokens, vl_tokens), dim=1)
        context, _ = self.cross_attention(
            antibody,
            antigen,
            antigen,
            key_padding_mask=~antigen_mask,
            need_weights=False,
        )
        combined = antibody + context
        memory = self.interaction_norm(combined + self.interaction_encoder(combined))
        memory = memory * antibody_mask[..., None]
        denominator = antibody_mask.sum(dim=1, keepdim=True).clamp_min(1)
        pooled = (memory * antibody_mask[..., None]).sum(dim=1) / denominator
        rank_score = self.rank_head(pooled).squeeze(-1)
        query = self.location_query(pooled)[:, None, :]
        location = (self.location_key(memory) * query).sum(dim=-1) / (self.config["width"] ** 0.5)
        edit_h = batch.get("edit_mask_vh", torch.zeros_like(vh_mask))
        edit_l = batch.get("edit_mask_vl", torch.zeros_like(vl_mask))
        if edit_h.shape != vh_mask.shape or edit_l.shape != vl_mask.shape:
            raise ValueError("edit masks must match their chain tensors")
        editable = torch.cat((edit_h.bool() & vh_mask, edit_l.bool() & vl_mask), dim=1)
        location = location.masked_fill(~editable, -torch.inf)
        location_logits = torch.cat((location, self.stop_head(pooled)), dim=1)
        expanded = pooled[:, None, :].expand(-1, memory.shape[1], -1)
        residue_logits = self.residue_head(torch.cat((memory, expanded), dim=-1))
        native = current_tokens.clamp(0, len(AA) - 1)
        residue_logits = residue_logits.scatter(
            2,
            native[..., None],
            torch.full_like(native[..., None], -torch.inf, dtype=residue_logits.dtype),
        )
        return {
            "rank_score": rank_score,
            "location_logits": location_logits,
            "residue_logits": residue_logits,
            "editable": editable,
            "current_tokens": current_tokens,
            "vh_width": vh_tokens.shape[1],
            "vl_width": vl_tokens.shape[1],
        }
