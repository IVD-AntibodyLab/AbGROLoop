"""Frozen feature encoders required by ACRRank.

Every base snapshot is supplied by the caller and checked against the release
lock before deserialization.  This module never downloads a model and never
falls back to a similarly named checkpoint.
"""
from __future__ import annotations

from collections import Counter
import gc
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping


CANONICAL = frozenset("ACDEFGHIKLMNPQRSTVWY")
CHAINS = ("antigen", "VH", "VL")
HIDDEN = {"antigen": 1152, "VH": 768, "VL": 768}
TOKEN_CAPS = {"antigen": 2048, "VH": 512, "VL": 512}
PALM_SPECIALS = {
    "pad_token": "$",
    "mask_token": ".",
    "unk_token": "?",
    "sep_token": "|",
    "cls_token": "*",
}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def verify_snapshot(
    root: str | Path,
    file_pins: Iterable[Mapping[str, Any]],
) -> tuple[Path, list[dict[str, Any]]]:
    """Verify an exact local snapshot without trusting its directory name."""
    base = Path(root).expanduser().resolve(strict=True)
    if not base.is_dir():
        raise ValueError("base-model snapshot must be a directory")
    pins = list(file_pins)
    if not pins:
        raise ValueError("base-model snapshot has no release-lock file pins")
    observed: list[dict[str, Any]] = []
    names: set[str] = set()
    for pin in pins:
        relative = str(pin.get("path", "")).replace("\\", "/")
        expected_bytes = pin.get("bytes")
        expected_sha = pin.get("sha256")
        if (
            not relative
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or relative in names
            or type(expected_bytes) is not int
            or expected_bytes < 0
            or not isinstance(expected_sha, str)
            or not _SHA256.fullmatch(expected_sha)
        ):
            raise ValueError("invalid or duplicate base-model file pin")
        names.add(relative)
        source = (base / relative).resolve(strict=True)
        if not source.is_relative_to(base) or not source.is_file():
            raise ValueError(f"pinned file escapes or is missing: {relative}")
        size = source.stat().st_size
        digest = sha256_file(source)
        if size != expected_bytes or digest != expected_sha:
            raise ValueError(f"base-model file fingerprint mismatch: {relative}")
        observed.append({"path": relative, "bytes": size, "sha256": digest})
    pinned_names = {item["path"] for item in observed}
    checkpoint_names = {
        "model.safetensors",
        "pytorch_model.bin",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
        "esmc_600m_2024_12_v0.pth",
    }
    present_checkpoints = {
        path.name for path in base.iterdir() if path.is_file() and path.name in checkpoint_names
    }
    if len(present_checkpoints) != 1 or not present_checkpoints <= pinned_names:
        raise ValueError(
            "base snapshot must contain exactly one supported, release-locked checkpoint"
        )
    return base, sorted(observed, key=lambda item: item["path"])


def canonical_chain(value: str) -> str:
    lowered = str(value).lower()
    if lowered in {"antigen", "ag", "esmc"}:
        return "antigen"
    if lowered in {"vh", "heavy"}:
        return "VH"
    if lowered in {"vl", "light"}:
        return "VL"
    raise ValueError(f"unknown ACRRank encoder chain: {value}")


def _encoded(tokenizer, text: str, add_special_tokens: bool) -> list[int]:
    value = tokenizer.encode(
        text,
        add_special_tokens=add_special_tokens,
        truncation=False,
        padding=False,
    )
    if not isinstance(value, (tuple, list)) or any(type(item) is not int for item in value):
        raise TypeError("tokenizer.encode must return integer IDs")
    return list(value)


def audit_sequence(sequence: str, tokenizer, chain: str) -> dict[str, Any]:
    chain = canonical_chain(chain)
    result: dict[str, Any] = {
        "token_ids": [],
        "token_length": 0,
        "residue_length": 0,
        "unknown_count": 0,
        "noncanonical_counts": {},
        "issues": [],
        "eligible": False,
    }
    if not isinstance(sequence, str):
        result["issues"].append("input_not_string")
        return result
    result["residue_length"] = len(sequence)
    result["noncanonical_counts"] = dict(
        sorted(Counter(char for char in sequence if char not in CANONICAL).items())
    )
    if not sequence:
        result["issues"].append("empty_input")
    if result["noncanonical_counts"]:
        result["issues"].append("noncanonical_characters")
    text = sequence if chain == "antigen" else " ".join(sequence)
    try:
        tokens = _encoded(tokenizer, text, True)
        result["token_ids"] = tokens
        result["token_length"] = len(tokens)
        result["unknown_count"] = tokens.count(tokenizer.unk_token_id)
        if result["unknown_count"]:
            result["issues"].append("unknown_token")
        end = tokenizer.eos_token_id if chain == "antigen" else tokenizer.sep_token_id
        if len(tokens) < 2 or tokens[0] != tokenizer.cls_token_id or tokens[-1] != end:
            result["issues"].append("boundary_mismatch")
        if len(tokens) != len(sequence) + 2:
            result["issues"].append("token_length_mismatch")
        expected = [tokenizer.convert_tokens_to_ids(char) for char in sequence]
        if tokens[1:-1] != expected:
            result["issues"].append("per_character_id_mismatch")
    except Exception as error:  # tokenizer failures are reported, not normalized
        result["issues"].append(f"tokenizer_exception:{type(error).__name__}")
    result["eligible"] = not result["issues"]
    return result


def build_tokenizer(chain: str, model_path: Path):
    chain = canonical_chain(chain)
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[key] = "1"
    if chain == "antigen":
        from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer

        tokenizer = EsmSequenceTokenizer(padding_side="right")
        if (
            tokenizer.cls_token_id,
            tokenizer.eos_token_id,
            tokenizer.pad_token_id,
            tokenizer.unk_token_id,
            tokenizer.mask_token_id,
        ) != (0, 2, 1, 3, 32):
            raise ValueError("ESMC token layout differs from the release contract")
    else:
        from transformers import BertTokenizer

        vocabulary = (model_path / "vocab.txt").read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if (
            len(vocabulary) != 25
            or len(set(vocabulary)) != 25
            or set(vocabulary) != CANONICAL | set(PALM_SPECIALS.values())
        ):
            raise ValueError("RoFormer vocabulary differs from the release contract")
        tokenizer = BertTokenizer.from_pretrained(
            str(model_path),
            local_files_only=True,
            do_lower_case=False,
            do_basic_tokenize=True,
            tokenize_chinese_chars=False,
            padding_side="right",
            **PALM_SPECIALS,
        )
        if len(tokenizer) != 25:
            raise ValueError("RoFormer tokenizer added unexpected tokens")
        config = json.loads((model_path / "config.json").read_text(encoding="utf-8-sig"))
        if config.get("vocab_size") != 25 or config.get("pad_token_id") != tokenizer.pad_token_id:
            raise ValueError("RoFormer tokenizer and model configuration disagree")
        for index, token in enumerate(vocabulary):
            if tokenizer.convert_tokens_to_ids(token) != index:
                raise ValueError("RoFormer vocabulary IDs differ")
    verification = audit_sequence("".join(sorted(CANONICAL)), tokenizer, chain)
    if not verification["eligible"]:
        raise ValueError("base tokenizer failed the lossless input audit")
    return tokenizer


def _checkpoint_files(directory: Path, allow_bin: bool, allow_official_esmc: bool = False):
    choices = [("model.safetensors", "safetensors")]
    if allow_bin:
        choices.append(("pytorch_model.bin", "bin"))
    if allow_official_esmc:
        choices.append(("esmc_600m_2024_12_v0.pth", "pth"))
    for name, kind in choices:
        candidate = directory / name
        if candidate.is_file():
            return kind, [candidate]
    raise ValueError("base snapshot has no supported single-file checkpoint")


def _read_state(torch, files: list[Path], kind: str):
    state = {}
    for path in files:
        if kind == "safetensors":
            from safetensors.torch import load_file

            part = load_file(str(path), device="cpu")
        else:
            part = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(part, Mapping) or not part:
            raise ValueError("base checkpoint is not a tensor state_dict")
        if not all(isinstance(key, str) and torch.is_tensor(value) for key, value in part.items()):
            raise ValueError("base checkpoint contains non-tensor entries")
        if set(state) & set(part):
            raise ValueError("duplicate keys across base checkpoint files")
        state.update(part)
    return state


def _legacy_esmc_class(cls) -> bool:
    import inspect

    signature = inspect.signature(cls)
    return all(
        name in signature.parameters
        and signature.parameters[name].default is inspect.Parameter.empty
        for name in ("d_model", "n_heads", "n_layers", "tokenizer")
    )


def _esmc_key_mapping(layers: int):
    parts = {
        "attn.layernorm_qkv.0.weight": "attn.layernorm_qkv.layer_norm_weight",
        "attn.layernorm_qkv.0.bias": "attn.layernorm_qkv.layer_norm_bias",
        "attn.layernorm_qkv.1.weight": "attn.layernorm_qkv.weight",
        "attn.out_proj.weight": "attn.out_proj.weight",
        "attn.q_ln.weight": "attn.q_ln.weight",
        "attn.k_ln.weight": "attn.k_ln.weight",
        "ffn.0.weight": "ffn.layer_norm_weight",
        "ffn.0.bias": "ffn.layer_norm_bias",
        "ffn.1.weight": "ffn.fc1_weight",
        "ffn.3.weight": "ffn.fc2_weight",
    }
    final = (
        "embed.weight",
        "transformer.norm.weight",
        "sequence_head.0.weight",
        "sequence_head.0.bias",
        "sequence_head.2.weight",
        "sequence_head.2.bias",
        "sequence_head.3.weight",
        "sequence_head.3.bias",
    )
    mapping = {
        key: (
            "lm_head." + key[len("sequence_head.") :]
            if key.startswith("sequence_head.")
            else "esmc." + key
        )
        for key in final
    }
    extras = set()
    for index in range(layers):
        prefix = f"transformer.blocks.{index}."
        mapping.update(
            {prefix + target: "esmc." + prefix + source for target, source in parts.items()}
        )
        extras.update(
            "esmc." + prefix + item + "._extra_state"
            for item in ("attn.layernorm_qkv", "attn.out_proj", "ffn")
        )
    return mapping, extras


def _esmc_layout(keys, layers: int):
    """Return the exact checkpoint name for each native ESMC model key."""
    mapping, extras = _esmc_key_mapping(layers)
    native, fused = set(mapping), set(mapping.values())
    observed = set(keys)
    if observed == native:
        return "legacy", {name: name for name in mapping}, set()
    if observed == fused or observed == fused | extras:
        return "fused", mapping, observed - fused
    closest = min((native, fused, fused | extras), key=lambda layout: len(layout ^ observed))
    raise ValueError(
        f"ESMC key mismatch: missing={sorted(closest - observed)[:3]}, "
        f"unexpected={sorted(observed - closest)[:3]}"
    )


def _adapt_esmc_state(state, expected, layers: int):
    _, mapping, extras = _esmc_layout(state, layers)
    if set(expected) != set(mapping):
        raise ValueError("installed ESMC parameter inventory differs")
    translated = {}
    for target, source in mapping.items():
        value, prototype = state[source], expected[target]
        if tuple(value.shape) != tuple(prototype.shape) or not value.is_floating_point():
            raise ValueError(f"ESMC tensor differs: {source}")
        translated[target] = value
    for source in extras:
        value = state[source]
        if str(value.dtype) != "torch.uint8" or value.ndim != 1:
            raise ValueError("unexpected ESMC runtime-state tensor")
    return translated


def _esmc_model_from_state(state):
    """Use the same strict CPU load in the audit and the inference runtime."""
    from esm.models.esmc import ESMC
    from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer

    if not _legacy_esmc_class(ESMC):
        raise RuntimeError("installed esm package lacks the locked legacy ESMC interface")
    shape = (1152, 18, 36)
    tokenizer = EsmSequenceTokenizer()
    model = ESMC(*shape, tokenizer=tokenizer, use_flash_attn=False)
    translated = _adapt_esmc_state(state, model.state_dict(), shape[2])
    model.load_state_dict(translated, strict=True)
    return model


def _load_esmc(torch, path: Path, dtype):
    # verify_snapshot checks the file pins before deserialization.
    kind, files = _checkpoint_files(
        path, allow_bin=False, allow_official_esmc=True
    )
    if kind != "pth" or files[0].name != "esmc_600m_2024_12_v0.pth":
        raise ValueError("ESMC requires the locked official 600M 2024-12 checkpoint")
    model = _esmc_model_from_state(_read_state(torch, files, kind))
    model = model.to(device="cuda", dtype=dtype)
    call = lambda tokens, mask: model(sequence_tokens=tokens).embeddings
    return model, call, (0, 2, 1), HIDDEN["antigen"]


def _roformer_backbone(state, expected_keys):
    prefixed = any(name.startswith("roformer.") for name in state)
    translated = {}
    for name, value in state.items():
        if prefixed and name.startswith("cls.predictions."):
            continue
        target = name[len("roformer.") :] if prefixed and name.startswith("roformer.") else name
        if target in translated:
            raise ValueError("duplicate RoFormer parameter after prefix removal")
        translated[target] = value
    if set(translated) != set(expected_keys):
        raise ValueError("RoFormer checkpoint does not match its base encoder")
    return translated


def _load_roformer(torch, path: Path, dtype):
    config = json.loads((path / "config.json").read_text(encoding="utf-8-sig"))
    if config.get("model_type") != "roformer" or tuple(
        config.get(key)
        for key in (
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "intermediate_size",
        )
    ) != (768, 12, 12, 1536):
        raise ValueError("RoFormer architecture differs from the release lock")
    from transformers import RoFormerConfig, RoFormerModel

    kind, files = _checkpoint_files(path, allow_bin=True)
    state = _read_state(torch, files, kind)
    model = RoFormerModel(RoFormerConfig.from_dict(config))
    translated = _roformer_backbone(state, model.state_dict().keys())
    model.load_state_dict(translated, strict=True)
    del state, translated
    model = model.to(device="cuda", dtype=dtype)
    call = lambda tokens, mask: model(
        input_ids=tokens,
        attention_mask=mask,
        token_type_ids=torch.zeros_like(tokens),
        output_hidden_states=False,
        output_attentions=False,
        return_dict=True,
    ).last_hidden_state
    tokenizer = build_tokenizer("VH", path)
    special = (tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id)
    return model, call, special, 768


def _cache_key(chain: str, snapshot: list[dict[str, Any]], sequence: str) -> str:
    return json_digest(
        {
            "schema": "abgroloop.acrrank.feature-cache.v1",
            "chain": chain,
            "snapshot": snapshot,
            "sequence_sha256": hashlib.sha256(sequence.encode("ascii")).hexdigest(),
        }
    )


def encode_unique_sequences(
    chain: str,
    sequences: Iterable[str],
    model_path: str | Path,
    file_pins: Iterable[Mapping[str, Any]],
    cache_root: str | Path,
) -> dict[str, Path]:
    """Encode unique sequences, using exact BF16-bit residue cache files."""
    chain = canonical_chain(chain)
    root, snapshot = verify_snapshot(model_path, file_pins)
    snapshot_names = {item["path"] for item in snapshot}
    if chain == "antigen":
        required_files = {"esmc_600m_2024_12_v0.pth"}
    else:
        required_files = {
            "config.json",
            "vocab.txt",
            "tokenizer_config.json",
            "special_tokens_map.json",
        }
        required_files.add(
            "model.safetensors"
            if "model.safetensors" in snapshot_names
            else "pytorch_model.bin"
        )
    if not required_files <= snapshot_names:
        missing = sorted(required_files - snapshot_names)
        raise ValueError(f"base snapshot lock omits files used at inference: {missing}")
    cache = Path(cache_root).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    tokenizer = build_tokenizer(chain, root)
    unique = sorted(set(sequences))
    planned: dict[str, tuple[Path, dict[str, Any], list[int]]] = {}
    missing: list[str] = []
    for sequence in unique:
        audited = audit_sequence(sequence, tokenizer, chain)
        if not audited["eligible"] or audited["token_length"] > TOKEN_CAPS[chain]:
            raise ValueError(f"{chain} tokenizer rejected input: {audited['issues']}")
        key = _cache_key(chain, snapshot, sequence)
        path = cache / chain / f"{key}.npy"
        metadata = {
            "schema": "abgroloop.acrrank.feature-cache.v1",
            "chain": chain,
            "sequence_sha256": hashlib.sha256(sequence.encode("ascii")).hexdigest(),
            "token_ids_sha256": json_digest(audited["token_ids"]),
            "shape": [len(sequence), HIDDEN[chain]],
            "snapshot_sha256": json_digest(snapshot),
        }
        planned[sequence] = (path, metadata, audited["token_ids"])
        marker = path.with_suffix(".json")
        try:
            import numpy as np

            observed = json.loads(marker.read_text(encoding="utf-8"))
            array = np.load(path, allow_pickle=False, mmap_mode="r")
            valid = (
                all(observed.get(key) == value for key, value in metadata.items())
                and observed.get("npy_sha256") == sha256_file(path)
                and array.dtype.str == "<u2"
                and list(array.shape) == metadata["shape"]
                and not bool(np.any((array & np.uint16(0x7F80)) == np.uint16(0x7F80)))
            )
        except (OSError, ValueError, json.JSONDecodeError):
            valid = False
        if not valid:
            missing.append(sequence)
    if missing:
        import numpy as np
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("ACRRank base encoders require a CUDA BF16 device")
        loaded = (
            _load_esmc(torch, root, torch.bfloat16)
            if chain == "antigen"
            else _load_roformer(torch, root, torch.bfloat16)
        )
        model, call, special, hidden = loaded
        model.eval()
        model.requires_grad_(False)
        if hidden != HIDDEN[chain]:
            raise ValueError("base encoder hidden size differs")
        try:
            for sequence in missing:
                path, metadata, token_ids = planned[sequence]
                if (token_ids[0], token_ids[-1]) != (special[0], special[1]):
                    raise ValueError("base tokenizer boundary IDs differ")
                with torch.inference_mode():
                    tensor = torch.tensor([token_ids], device="cuda", dtype=torch.long)
                    mask = tensor != special[2]
                    output = call(tensor, mask)
                    if tuple(output.shape) != (1, len(token_ids), hidden):
                        raise ValueError("base encoder output shape differs")
                    residue = output[0, 1:-1].detach().to("cpu").contiguous()
                    if not bool(torch.isfinite(residue).all()):
                        raise ValueError("base encoder produced non-finite features")
                    bits = residue.view(torch.uint16).numpy().astype("<u2", copy=False)
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_name(path.name + ".part")
                with temporary.open("wb") as handle:
                    np.save(handle, bits, allow_pickle=False)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, path)
                marker = path.with_suffix(".json")
                temporary_marker = marker.with_name(marker.name + ".part")
                stored_metadata = {**metadata, "npy_sha256": sha256_file(path)}
                temporary_marker.write_text(
                    json.dumps(stored_metadata, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                os.replace(temporary_marker, marker)
        finally:
            model = call = loaded = None
            gc.collect()
            torch.cuda.empty_cache()
    return {sequence: planned[sequence][0] for sequence in unique}


class FeatureStore:
    """Pack exact cached residue features into scorer batches."""

    def __init__(self, records: list[Mapping[str, Any]], paths: Mapping[str, Mapping[str, Path]]):
        import numpy as np

        self.paths = paths
        self.lengths = np.asarray(
            [[len(str(record[chain])) for chain in CHAINS] for record in records],
            dtype=np.int32,
        )
        self.sequences = {
            chain: [str(record[chain]) for record in records] for chain in CHAINS
        }
        self.fallback = np.zeros((len(records), 3, 24), dtype=np.float32)
        self.missing = np.zeros((len(records), 3), dtype=np.bool_)

    @staticmethod
    def _to_tensor(bits, device):
        import torch

        if device.type == "cuda":
            return torch.from_numpy(bits.view("<i2")).view(torch.bfloat16).to(device)
        expanded = (bits.astype("<u4") << 16).view("<f4")
        return torch.from_numpy(expanded).to(device)

    def _read(self, chain: str, sequence: str):
        import numpy as np

        value = np.load(self.paths[chain][sequence], allow_pickle=False, mmap_mode="r")
        return np.array(value, dtype="<u2", order="C", copy=True)

    def _chain_batch(self, indexes, column: int, chain: str, device):
        import numpy as np
        import torch

        sequences = [self.sequences[chain][int(index)] for index in indexes]
        lengths = self.lengths[indexes, column]
        lanes: dict[str, list[int]] = {}
        inverse = np.empty(len(indexes), dtype=np.int64) if chain == "antigen" else None
        for row, sequence in enumerate(sequences):
            if inverse is not None:
                positions = lanes.get(sequence)
                if positions is None:
                    positions = [len(lanes)]
                    lanes[sequence] = positions
                inverse[row] = positions[0]
            else:
                lanes.setdefault(sequence, []).append(row)
        lane_count = len(lanes) if chain == "antigen" else len(indexes)
        width = int(lengths.max())
        packed = np.zeros((lane_count, width, HIDDEN[chain]), dtype="<u2")
        mask = np.zeros((lane_count, width), dtype=np.bool_)
        for sequence, positions in lanes.items():
            values = self._read(chain, sequence)
            for lane in positions:
                packed[lane, : len(values)] = values
                mask[lane, : len(values)] = True
        features = self._to_tensor(packed, device)
        mapped = torch.from_numpy(inverse).to(device) if inverse is not None else None
        return (features, torch.from_numpy(mask).to(device)), mapped

    def batch(self, indexes, device):
        import numpy as np
        import torch

        indexes = np.asarray(indexes, dtype=np.int64)
        result = {}
        for column, chain in enumerate(CHAINS):
            result[chain], inverse = self._chain_batch(indexes, column, chain, device)
            if inverse is not None:
                result["antigen_index"] = inverse
        result["fallback"] = torch.from_numpy(self.fallback[indexes]).to(device)
        result["present"] = torch.from_numpy(~self.missing[indexes]).to(device)
        result["zero_padded"] = True
        return result


def prepare_feature_store(
    records: list[Mapping[str, Any]],
    base_models: Mapping[str, Mapping[str, Any]],
    cache_root: str | Path,
) -> tuple[FeatureStore, dict[str, Any]]:
    paths = {}
    report = {}
    for chain in CHAINS:
        config = base_models.get(chain)
        if not isinstance(config, Mapping):
            raise ValueError(f"missing locked base model for {chain}")
        paths[chain] = encode_unique_sequences(
            chain,
            (str(record[chain]) for record in records),
            config.get("path", ""),
            config.get("files", ()),
            cache_root,
        )
        report[chain] = {
            "unique_sequences": len(paths[chain]),
            "snapshot_files": len(list(config.get("files", ()))),
        }
    return FeatureStore(records, paths), report
