"""Clean, path-independent SelAbGen inference runtime.

The project adapter is merged into an immutable, caller-supplied MAGE snapshot
in memory.  MAGE and the official ProGen implementation remain third-party
dependencies and are verified against the release lock before model loading.
"""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass, field
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import sys
import types
from typing import Any, Iterable, Mapping

from ._selabgen_cache import install_cache_bridge, verify_generate_cache
from ._selabgen_parse import normalize_antigen, parse_generated_suffix


SEL_ABGEN_WEIGHT_SCHEMA = "abgroloop.selabgen.weights.v1"
SEL_ABGEN_CONFIG_SCHEMA = "abgroloop.selabgen.adapter.v1"
# Default public generation depth.  ``run_selabgen`` also accepts any positive
# integer so callers can choose another depth; this constant is only the
# default used when no explicit value is supplied.
RAW_DRAWS = 1000
BLOCK_SIZE = 10
CACHE_TOLERANCE = 0.065
EXPECTED_ADAPTER_PARAMETERS = 10_616_832
SPECIAL_TOKEN_IDS = {"[SEP]": 31, "[LC]": 30, "<|eos|>": 2, "<|pad|>": 0}
GENERATION_SETTINGS: dict[str, object] = {
    "block_size": BLOCK_SIZE,
    "seed": 42,
    "top_p": 0.9,
    "top_k": 50,
    "temperature": 1.0,
    "max_new_tokens": 250,
    "max_model_length": 1024,
    "precision": "bf16",
    "adapter_mode": "fp32_merge_to_bf16",
    "retry_invalid": False,
    "retry_duplicate": False,
}

MAGE_FILES = (
    "config.json",
    "generation_config.json",
    "pytorch_model.bin",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
PROGEN_FILES = (
    "progen2/models/progen/configuration_progen.py",
    "progen2/models/progen/modeling_progen.py",
)


@dataclass(frozen=True)
class ArtifactPin:
    bytes: int
    sha256: str

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "ArtifactPin":
        size = int(value["bytes"])
        digest = str(value["sha256"]).lower()
        if size < 0 or len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ValueError("invalid artifact pin")
        return cls(size, digest)


@dataclass(frozen=True)
class SelAbGenResources:
    """Resolved runtime artifacts plus their immutable release-lock pins."""

    mage_snapshot: Path
    progen_source: Path
    adapter_weight: Path
    pins: Mapping[str, ArtifactPin | Mapping[str, object]]
    runtime_versions: Mapping[str, str] = field(default_factory=dict)

    def normalized_pins(self) -> dict[str, ArtifactPin]:
        return {
            key.replace("\\", "/"): value
            if isinstance(value, ArtifactPin)
            else ArtifactPin.from_mapping(value)
            for key, value in self.pins.items()
        }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_file(path: Path, pin: ArtifactPin, logical_name: str) -> dict[str, object]:
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"required regular file is missing: {logical_name}")
    actual_size = path.stat().st_size
    if actual_size != pin.bytes:
        raise ValueError(
            f"size mismatch for {logical_name}: expected {pin.bytes}, observed {actual_size}"
        )
    actual_hash = _sha256_file(path)
    if actual_hash != pin.sha256:
        raise ValueError(f"SHA-256 mismatch for {logical_name}")
    return {"bytes": actual_size, "sha256": actual_hash}


def _resource_paths(resources: SelAbGenResources) -> dict[str, Path]:
    paths = {f"mage/{name}": resources.mage_snapshot / name for name in MAGE_FILES}
    paths.update(
        {f"progen/{name}": resources.progen_source / name for name in PROGEN_FILES}
    )
    paths["selabgen/adapter_weight"] = resources.adapter_weight
    return paths


def verify_resources(resources: SelAbGenResources) -> dict[str, dict[str, object]]:
    """Hash every runtime resource using logical, machine-independent names."""

    pins = resources.normalized_pins()
    paths = _resource_paths(resources)
    missing = sorted(set(paths) - set(pins))
    unexpected = sorted(set(pins) - set(paths))
    if missing or unexpected:
        raise ValueError(
            f"SelAbGen lock keys differ from the required inventory; "
            f"missing={missing}, unexpected={unexpected}"
        )
    return {
        logical_name: _verify_file(path, pins[logical_name], logical_name)
        for logical_name, path in paths.items()
    }


def _load_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path.name}")
    return value


def validate_adapter_config(value: Mapping[str, object]) -> dict[str, object]:
    """Validate the path-free public adapter configuration."""

    forbidden = {
        "base_mage_model_dir",
        "progen_code_dir",
        "progen2_base_dir",
        "training_branch",
        "training_run",
    }
    present = sorted(forbidden.intersection(value))
    if present:
        raise ValueError(f"adapter config contains construction-time fields: {present}")
    if value.get("schema") != SEL_ABGEN_CONFIG_SCHEMA:
        raise ValueError(f"adapter config schema must be {SEL_ABGEN_CONFIG_SCHEMA}")
    if value.get("adapter_type") != "custom_lora_linear":
        raise ValueError("SelAbGen requires the reviewed custom LoRA-linear adapter")
    rank = int(value.get("lora_r", 0))
    alpha = float(value.get("lora_alpha", 0.0))
    targets = value.get("target_full_names")
    if rank <= 0 or alpha <= 0:
        raise ValueError("invalid SelAbGen adapter rank or scale")
    if not isinstance(targets, list) or not targets or not all(isinstance(item, str) for item in targets):
        raise ValueError("target_full_names must be a non-empty string list")
    if len(targets) != len(set(targets)):
        raise ValueError("target_full_names contains duplicates")
    if value.get("format") != "antigen[SEP]heavy[LC]light<|eos|>":
        raise ValueError("unexpected SelAbGen sequence format")
    return dict(value)


def _unwrap_adapter_weight(value: object) -> tuple[Mapping[str, Any], dict[str, object]]:
    if not isinstance(value, Mapping):
        raise ValueError("SelAbGen weight must be an inference container")
    expected_fields = {"schema", "component", "adapter_config", "state_dict"}
    if set(value) != expected_fields:
        raise ValueError("SelAbGen weight container has unexpected metadata fields")
    if value.get("schema") != SEL_ABGEN_WEIGHT_SCHEMA:
        raise ValueError(f"weight schema must be {SEL_ABGEN_WEIGHT_SCHEMA}")
    if value.get("component") != "SelAbGen":
        raise ValueError("SelAbGen weight container names another component")
    state = value.get("state_dict")
    if not isinstance(state, Mapping):
        raise ValueError("SelAbGen weight container has no state_dict mapping")
    raw_config = value.get("adapter_config")
    if not isinstance(raw_config, Mapping):
        raise ValueError("SelAbGen weight container has no embedded adapter_config")
    return state, validate_adapter_config(raw_config)


def validate_adapter(model: Any, state: Mapping[str, Any], config: Mapping[str, object], torch: Any) -> int:
    targets = list(config["target_full_names"])
    rank = int(config["lora_r"])
    expected = {name + suffix for name in targets for suffix in (".lora_A", ".lora_B")}
    if set(state) != expected:
        missing = sorted(expected - set(state))
        unexpected = sorted(set(state) - expected)
        raise ValueError(f"adapter tensor keys differ; missing={missing}, unexpected={unexpected}")
    modules = dict(model.named_modules())
    count = 0
    for name in targets:
        module = modules.get(name)
        if not isinstance(module, torch.nn.Linear):
            raise ValueError(f"adapter target is absent or not linear: {name}")
        matrix_a = state[name + ".lora_A"]
        matrix_b = state[name + ".lora_B"]
        if not isinstance(matrix_a, torch.Tensor) or not isinstance(matrix_b, torch.Tensor):
            raise ValueError(f"adapter value is not a tensor: {name}")
        if tuple(matrix_a.shape) != (rank, module.in_features) or tuple(matrix_b.shape) != (
            module.out_features,
            rank,
        ):
            raise ValueError(f"adapter tensor shape mismatch: {name}")
        if (
            not matrix_a.is_floating_point()
            or not matrix_b.is_floating_point()
            or not bool(torch.isfinite(matrix_a).all())
            or not bool(torch.isfinite(matrix_b).all())
        ):
            raise ValueError(f"invalid adapter values: {name}")
        count += matrix_a.numel() + matrix_b.numel()
    return count


def merge_adapter(model: Any, state: Mapping[str, Any], config: Mapping[str, object], torch: Any) -> dict[str, object]:
    count = validate_adapter(model, state, config, torch)
    if count != EXPECTED_ADAPTER_PARAMETERS:
        raise ValueError(
            f"unexpected adapter parameter count: {count} != {EXPECTED_ADAPTER_PARAMETERS}"
        )
    modules = dict(model.named_modules())
    scale = float(config["lora_alpha"]) / int(config["lora_r"])
    changed = 0
    maximum_change = 0.0
    with torch.no_grad():
        for name in config["target_full_names"]:
            weight = modules[name].weight
            matrix_a = state[name + ".lora_A"].to(device=weight.device, dtype=torch.float32)
            matrix_b = state[name + ".lora_B"].to(device=weight.device, dtype=torch.float32)
            merged = (weight.float() + (matrix_b @ matrix_a) * scale).to(weight.dtype)
            if not bool(torch.isfinite(merged).all()):
                raise ValueError(f"non-finite merged weight: {name}")
            delta = float((merged.float() - weight.float()).abs().max())
            maximum_change = max(maximum_change, delta)
            changed += int(delta > 0)
            weight.copy_(merged)
    if changed == 0:
        raise ValueError("adapter produced no representable weight change")
    return {
        "tensors": len(state),
        "parameters": count,
        "changed_modules": changed,
        "max_absolute_weight_change": maximum_change,
        "merged_in_memory_only": True,
    }


def _install_legacy_transformers_compat() -> None:
    module_name = "transformers.utils.model_parallel_utils"
    try:
        importlib.import_module(module_name)
        return
    except ModuleNotFoundError:
        pass
    module = types.ModuleType(module_name)

    def assert_device_map(device_map: Any, num_blocks: int) -> None:
        if device_map is None:
            return
        values = [
            index
            for block in device_map.values()
            for index in ([block] if isinstance(block, int) else block)
        ]
        if sorted(values) != list(range(num_blocks)):
            raise ValueError("invalid legacy model device map")

    def get_device_map(num_blocks: int, devices: Iterable[int]) -> dict[int, list[int]]:
        device_list = list(devices) or [0]
        quotient, remainder = divmod(num_blocks, len(device_list))
        result: dict[int, list[int]] = {}
        start = 0
        for offset, device in enumerate(device_list):
            end = start + quotient + int(offset < remainder)
            result[int(device)] = list(range(start, end))
            start = end
        return result

    module.assert_device_map = assert_device_map  # type: ignore[attr-defined]
    module.get_device_map = get_device_map  # type: ignore[attr-defined]
    sys.modules[module_name] = module


def _load_model_class(progen_source: Path) -> Any:
    source = str(progen_source.resolve())
    if source not in sys.path:
        sys.path.insert(0, source)
    _install_legacy_transformers_compat()
    module = importlib.import_module("progen2.models.progen.modeling_progen")
    return module.ProGenForCausalLM


def _configure_inference(model: Any) -> None:
    for module in model.modules():
        if hasattr(module, "gradient_checkpointing"):
            module.gradient_checkpointing = False
        if hasattr(module, "config"):
            module.config.gradient_checkpointing = False
            module.config.use_cache = True
    model.config.pad_token_id = SPECIAL_TOKEN_IDS["<|pad|>"]
    model.config.eos_token_id = SPECIAL_TOKEN_IDS["<|eos|>"]
    model.requires_grad_(False)
    model.eval()


def _prepare_prompt(tokenizer: Any, antigen: str) -> list[int]:
    if len(tokenizer) != 32:
        raise ValueError("MAGE tokenizer differs from the trained 32-token vocabulary")
    for text, expected in SPECIAL_TOKEN_IDS.items():
        if tokenizer.encode(text, add_special_tokens=False) != [expected]:
            raise ValueError(f"MAGE special token mismatch: {text}")
    prompt_text = antigen + "[SEP]"
    prompt = tokenizer.encode(prompt_text, add_special_tokens=False)
    decoded = tokenizer.decode(
        prompt, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    if "".join(decoded.split()) != prompt_text:
        raise ValueError("MAGE antigen tokenization is lossy")
    if (
        not prompt
        or prompt[-1] != SPECIAL_TOKEN_IDS["[SEP]"]
        or len(prompt) + int(GENERATION_SETTINGS["max_new_tokens"])
        > int(GENERATION_SETTINGS["max_model_length"])
    ):
        raise ValueError("MAGE prompt exceeds the reviewed token budget")
    return prompt


def job_seed(antigen_sha256: str, block: int, seed: int = 42) -> int:
    return int(
        hashlib.sha256(f"{seed}:{antigen_sha256}:{block}".encode("utf-8")).hexdigest()[:8],
        16,
    )


def _sample_block(
    model: Any,
    tokenizer: Any,
    prompt: list[int],
    antigen_sha256: str,
    block: int,
    torch: Any,
    device: str,
    draw_count: int = BLOCK_SIZE,
) -> list[dict[str, object]]:
    seed = job_seed(antigen_sha256, block)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    input_ids = torch.tensor([prompt], dtype=torch.long, device=device)
    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=int(GENERATION_SETTINGS["max_new_tokens"]),
            do_sample=True,
            num_beams=1,
            num_return_sequences=draw_count,
            top_p=float(GENERATION_SETTINGS["top_p"]),
            top_k=int(GENERATION_SETTINGS["top_k"]),
            temperature=float(GENERATION_SETTINGS["temperature"]),
            repetition_penalty=1.0,
            eos_token_id=SPECIAL_TOKEN_IDS["<|eos|>"],
            pad_token_id=SPECIAL_TOKEN_IDS["<|pad|>"],
            use_cache=True,
            return_dict_in_generate=False,
        )
    if len(generated) != draw_count:
        raise RuntimeError("SelAbGen returned the wrong number of draws")
    rows: list[dict[str, object]] = []
    eos_token = SPECIAL_TOKEN_IDS["<|eos|>"]
    for offset, values in enumerate(generated.tolist()):
        if values[: len(prompt)] != prompt:
            raise RuntimeError("SelAbGen result has an unexpected prompt prefix")
        suffix = [int(value) for value in values[len(prompt) :]]
        eos_seen = eos_token in suffix
        cut = suffix.index(eos_token) if eos_seen else len(suffix)
        body = suffix[:cut]
        raw = tokenizer.decode(
            body, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        rows.append(
            {
                "sample_index": block * BLOCK_SIZE + offset + 1,
                "seed": seed,
                "generated_text": raw,
                "eos_seen": eos_seen,
                "hit_length_cap": not eos_seen
                and len(suffix) >= int(GENERATION_SETTINGS["max_new_tokens"]),
                "new_token_count": cut + int(eos_seen),
            }
        )
    return rows


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )


def _atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_csv(path: Path, rows: Iterable[Mapping[str, object]], fields: list[str]) -> None:
    temporary = path.with_name(path.name + ".part")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _load_blocks(
    directory: Path, antigen_sha256: str, raw_draws: int
) -> dict[int, list[dict[str, object]]]:
    result: dict[int, list[dict[str, object]]] = {}
    block_count = math.ceil(raw_draws / BLOCK_SIZE)
    for path in sorted(directory.glob("block_*.json")):
        stored = _load_json(path)
        payload = stored.get("payload")
        if not isinstance(payload, dict):
            raise ValueError(f"invalid SelAbGen block: {path.name}")
        expected_hash = hashlib.sha256(_canonical(payload)).hexdigest()
        if stored.get("sha256") != expected_hash:
            raise ValueError(f"SelAbGen block fingerprint mismatch: {path.name}")
        block = payload.get("block")
        rows = payload.get("rows")
        if not isinstance(block, int) or block < 0 or block >= block_count:
            raise ValueError(f"unexpected SelAbGen block index: {path.name}")
        if block in result or path.name != f"block_{block:03d}.json":
            raise ValueError(f"duplicate or misnamed SelAbGen block: {path.name}")
        if payload.get("antigen_sha256") != antigen_sha256 or not isinstance(rows, list):
            raise ValueError(f"SelAbGen block belongs to another input: {path.name}")
        expected_count = min(BLOCK_SIZE, raw_draws - block * BLOCK_SIZE)
        expected_indices = list(
            range(block * BLOCK_SIZE + 1, block * BLOCK_SIZE + expected_count + 1)
        )
        if [row.get("sample_index") for row in rows if isinstance(row, dict)] != expected_indices:
            raise ValueError(f"SelAbGen block is incomplete: {path.name}")
        result[block] = rows
    return result


def _export_candidates(
    output_dir: Path,
    antigen: str,
    blocks: Mapping[int, list[dict[str, object]]],
    expected_raw_draws: int,
) -> tuple[Path, dict[str, object]]:
    raw_rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []
    candidates: list[dict[str, object]] = []
    seen: set[str] = set()
    reasons: Counter[str] = Counter()
    for block in sorted(blocks):
        for raw in blocks[block]:
            parsed = parse_generated_suffix(
                str(raw["generated_text"]), bool(raw["eos_seen"])
            )
            accepted = bool(parsed["basic_qc_pass"])
            fingerprint = str(parsed["parsed_pair_sha256"])
            duplicate = accepted and fingerprint in seen
            keep = accepted and not duplicate
            reason = "kept" if keep else "duplicate_pair" if duplicate else str(parsed["qc_status"])
            reasons[reason] += 1
            if keep:
                seen.add(fingerprint)
                candidates.append(
                    {
                        "antigen_sequence": antigen,
                        "VH": parsed["parsed_heavy"],
                        "VL": parsed["parsed_light"],
                    }
                )
            raw_rows.append(raw)
            audit_rows.append(
                {
                    "sample_index": raw["sample_index"],
                    "reason": reason,
                    "termination": parsed["termination"],
                    "VH_length": parsed["parsed_heavy_length"],
                    "VL_length": parsed["parsed_light_length"],
                    "ignored_tail_characters": parsed["ignored_tail_characters"],
                    "pair_sha256": fingerprint,
                }
            )
    if len(raw_rows) != expected_raw_draws:
        raise RuntimeError(
            f"SelAbGen requires {expected_raw_draws} completed raw draws"
        )
    _atomic_csv(
        output_dir / "selabgen_raw_draws.csv",
        raw_rows,
        [
            "sample_index",
            "seed",
            "generated_text",
            "eos_seen",
            "hit_length_cap",
            "new_token_count",
        ],
    )
    _atomic_csv(
        output_dir / "selabgen_qc.csv",
        audit_rows,
        [
            "sample_index",
            "reason",
            "termination",
            "VH_length",
            "VL_length",
            "ignored_tail_characters",
            "pair_sha256",
        ],
    )
    destination = output_dir / "selabgen_candidates.csv"
    _atomic_csv(destination, candidates, ["antigen_sequence", "VH", "VL"])
    summary: dict[str, object] = {
        "schema": "abgroloop.selabgen.run.v1",
        "status": "completed",
        "requested_raw_draws": expected_raw_draws,
        "completed_raw_draws": len(raw_rows),
        "unique_candidates": len(candidates),
        "reasons": dict(reasons),
        "training_performed": False,
        "binding_or_affinity_measured": False,
    }
    _atomic_json(output_dir / "selabgen_summary.json", summary)
    return destination, summary


def run_selabgen(
    antigen_sequence: str,
    output_dir: str | Path,
    resources: SelAbGenResources,
    *,
    raw_draws: int = RAW_DRAWS,
    device: str = "cuda",
    cache_tolerance: float = CACHE_TOLERANCE,
) -> Path:
    """Generate and QC a requested number of raw SelAbGen draws.

    The output directory is resumable at ten-draw block boundaries.  A changed
    antigen, lock, generation setting, or cache tolerance requires a new output
    directory and is never silently mixed with existing draws.
    """

    if type(raw_draws) is not int or raw_draws < 1:
        raise ValueError("raw_draws must be a positive integer")
    if cache_tolerance != CACHE_TOLERANCE:
        raise ValueError(
            f"the published SelAbGen contract requires cache_tolerance={CACHE_TOLERANCE}"
        )
    antigen = normalize_antigen(antigen_sequence)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    blocks_dir = destination / "selabgen_blocks"
    blocks_dir.mkdir(exist_ok=True)

    inventory = verify_resources(resources)
    antigen_hash = hashlib.sha256(antigen.encode("utf-8")).hexdigest()
    contract = {
        "schema": "abgroloop.selabgen.contract.v1",
        "antigen_sha256": antigen_hash,
        "raw_draws": raw_draws,
        "generation_settings": GENERATION_SETTINGS,
        "special_token_ids": SPECIAL_TOKEN_IDS,
        "resources": inventory,
        "cache_tolerance": cache_tolerance,
    }
    contract_path = destination / "selabgen_contract.json"
    if contract_path.exists():
        if _load_json(contract_path) != contract:
            raise ValueError("SelAbGen output directory belongs to a different run contract")
    else:
        if any(blocks_dir.iterdir()):
            raise ValueError("SelAbGen blocks exist without a run contract")
        _atomic_json(contract_path, contract)
    blocks = _load_blocks(blocks_dir, antigen_hash, raw_draws)
    block_count = math.ceil(raw_draws / BLOCK_SIZE)
    pending = [block for block in range(block_count) if block not in blocks]
    if not pending:
        return _export_candidates(destination, antigen, blocks, raw_draws)[0]

    import torch
    import transformers

    for name, observed in (("torch", torch.__version__), ("transformers", transformers.__version__)):
        expected = resources.runtime_versions.get(name)
        if expected and observed != expected:
            raise RuntimeError(f"{name} version mismatch: expected {expected}, observed {observed}")
    if device != "cuda":
        raise ValueError("the published SelAbGen profile requires device='cuda'")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("SelAbGen requires a CUDA GPU with BF16 support")

    model_class = _load_model_class(resources.progen_source)
    tokenizer = transformers.PreTrainedTokenizerFast.from_pretrained(
        resources.mage_snapshot, local_files_only=True
    )
    tokenizer.pad_token = "<|pad|>"
    tokenizer.eos_token = "<|eos|>"
    prompt = _prepare_prompt(tokenizer, antigen)

    model = model_class.from_pretrained(
        resources.mage_snapshot,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        use_safetensors=False,
    ).to(device)
    if model.get_input_embeddings().num_embeddings != len(tokenizer):
        raise ValueError("MAGE model/tokenizer vocabulary mismatch")
    _configure_inference(model)
    bridge_report = install_cache_bridge(model)
    loaded = torch.load(resources.adapter_weight, map_location="cpu", weights_only=True)
    adapter, adapter_config = _unwrap_adapter_weight(loaded)
    merge_report = merge_adapter(model, adapter, adapter_config, torch)
    del adapter, loaded
    cache_report = verify_generate_cache(
        model,
        prompt,
        SPECIAL_TOKEN_IDS,
        torch,
        device,
        tolerance=cache_tolerance,
        report_path=destination / "selabgen_cache_check.json",
    )
    _atomic_json(
        destination / "selabgen_model_load.json",
        {
            "cache_bridge": bridge_report,
            "cache_check": cache_report,
            "adapter_merge": merge_report,
            "runtime": {
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0),
            },
        },
    )

    for block in pending:
        draw_count = min(BLOCK_SIZE, raw_draws - block * BLOCK_SIZE)
        rows = _sample_block(
            model, tokenizer, prompt, antigen_hash, block, torch, device, draw_count
        )
        payload = {"block": block, "antigen_sha256": antigen_hash, "rows": rows}
        _atomic_json(
            blocks_dir / f"block_{block:03d}.json",
            {"payload": payload, "sha256": hashlib.sha256(_canonical(payload)).hexdigest()},
        )
        blocks[block] = rows
    return _export_candidates(destination, antigen, blocks, raw_draws)[0]
