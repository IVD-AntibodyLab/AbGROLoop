"""Runtime-local KV-cache compatibility for the pinned ProGen implementation."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import time
import types
from typing import Any


CACHE_BACKEND = "abgroloop_selabgen_cache_v1"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def install_cache_bridge(model: Any) -> dict[str, object]:
    """Bridge Transformers' ``past_key_values`` name on one model instance.

    The reviewed ProGen source accepts ``past`` while current Transformers
    calls generation hooks with ``past_key_values``.  Refuse any different
    interface rather than applying an unreviewed monkey-patch.
    """

    original = model.prepare_inputs_for_generation
    parameters = inspect.signature(original).parameters
    _require(
        "past" in parameters and "past_key_values" not in parameters,
        "unexpected ProGen cache interface; verify the locked ProGen revision",
    )

    def prepare(
        self: Any,
        input_ids: Any,
        past_key_values: Any = None,
        past: Any = None,
        **kwargs: Any,
    ) -> Any:
        _require(
            past is None or past_key_values is None or past is past_key_values,
            "conflicting cache arguments",
        )
        cache = past_key_values if past_key_values is not None else past
        prepared = original(input_ids, past=cache, **kwargs)
        if cache is not None:
            _require(
                prepared.get("past_key_values") is cache,
                "cache bridge dropped the supplied cache",
            )
            _require(
                prepared["input_ids"].shape[-1] == 1,
                "cached generation must process exactly one new token",
            )
        return prepared

    model.prepare_inputs_for_generation = types.MethodType(prepare, model)
    return {
        "backend": CACHE_BACKEND,
        "original_arguments": str(inspect.signature(original)),
        "patch_scope": "model_instance_only",
        "upstream_source_modified": False,
    }


class GenerationTrace:
    """Check the model calls made by ``generate`` and confirm cache reuse."""

    def __init__(self, model: Any, prompt_length: int):
        self.model = model
        self.prompt_length = prompt_length
        self.steps = 0
        self.first_lengths: list[int] = []
        self.max_post_prefix_length = 0
        self.first_batch_size: int | None = None
        self._handle: Any = None

    def before(self, module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        del module
        ids = kwargs.get("input_ids", args[0] if args else None)
        _require(ids is not None, "cannot trace generated input IDs")
        width = int(ids.shape[-1])
        cache = kwargs.get("past_key_values")
        if self.steps == 0:
            _require(width == self.prompt_length, "unexpected first generation prefix width")
            self.first_batch_size = int(ids.shape[0])
        else:
            _require(
                cache is not None and width == 1,
                "generate did not reuse the KV cache",
            )
            cache_length = int(cache[0][0].shape[-2])
            _require(
                cache_length == self.prompt_length + self.steps - 1,
                "generated cache length is inconsistent",
            )
            self.max_post_prefix_length = max(self.max_post_prefix_length, width)
        if self.steps < 6:
            self.first_lengths.append(width)
        self.steps += 1

    def __enter__(self) -> "GenerationTrace":
        self._handle = self.model.register_forward_pre_hook(self.before, with_kwargs=True)
        return self

    def __exit__(self, *exc: object) -> None:
        del exc
        self._handle.remove()

    def summary(self) -> dict[str, object]:
        return {
            "backend": CACHE_BACKEND,
            "forward_calls": self.steps,
            "first_input_lengths": self.first_lengths,
            "post_prefix_max_input_length": self.max_post_prefix_length,
            "batch_size": self.first_batch_size,
            "cache_reuse_observed": self.steps > 1 and self.max_post_prefix_length == 1,
        }


def _write_report(path: str | Path, report: dict[str, object]) -> None:
    destination = Path(path)
    temporary = destination.with_name(destination.name + ".part")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)


def verify_generate_cache(
    model: Any,
    prompt: list[int],
    special_token_ids: dict[str, int],
    torch: Any,
    device: str,
    *,
    tolerance: float = 0.03,
    report_path: str | Path | None = None,
) -> dict[str, object]:
    """Compare cached generation logits with the same uncached prefixes.

    ``tolerance`` is explicit so a release lock can record any independently
    validated hardware-specific tolerance.  It must never be widened silently.
    """

    if not 0.0 < tolerance < 1.0:
        raise ValueError("cache comparison tolerance must be between zero and one")
    started = time.monotonic()
    report: dict[str, object] = {
        "status": "checking",
        "verification_method": "per_step_same_prefix_v2",
        "candidate_draws_added": 0,
        "bitwise_identity_not_claimed": True,
        "tolerance": tolerance,
        "steps": [],
    }
    try:
        ids = torch.tensor([prompt] * 10, dtype=torch.long, device=device)
        with torch.inference_mode(), GenerationTrace(model, len(prompt)) as trace:
            generated = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                min_new_tokens=4,
                max_new_tokens=4,
                do_sample=False,
                num_beams=1,
                num_return_sequences=1,
                eos_token_id=None,
                pad_token_id=special_token_ids["<|pad|>"],
                use_cache=True,
                return_dict_in_generate=True,
                output_logits=True,
            )
        report.update(trace.summary())
        _require(trace.steps == 4 and bool(report["cache_reuse_observed"]), "cache verification failed")
        _require(
            generated.sequences.shape[1] == len(prompt) + 4 and len(generated.logits) == 4,
            "unexpected diagnostic generation output",
        )
        rows: list[dict[str, object]] = []
        report["steps"] = rows
        for step in range(4):
            prefix = generated.sequences[:, : len(prompt) + step]
            with torch.inference_mode():
                baseline = model(
                    input_ids=prefix,
                    attention_mask=torch.ones_like(prefix),
                    use_cache=False,
                    return_dict=True,
                ).logits[:, -1, :].float()
                cached = generated.logits[step].float()
            finite = bool(torch.isfinite(baseline).all() and torch.isfinite(cached).all())
            row: dict[str, object] = {
                "step": step,
                "prefix_length": int(prefix.shape[1]),
                "finite": finite,
            }
            rows.append(row)
            _require(finite, "non-finite cache-comparison logits")
            total_variation = 0.5 * (baseline.softmax(-1) - cached.softmax(-1)).abs().sum(-1)
            row.update(
                max_total_variation=float(total_variation.max()),
                per_row_total_variation=total_variation.cpu().tolist(),
                max_absolute_logit_difference=float((baseline - cached).abs().max()),
                greedy_token_agreement=float(
                    (baseline.argmax(-1) == cached.argmax(-1)).float().mean()
                ),
            )
        worst = max(float(row["max_total_variation"]) for row in rows)
        report["full_prefix_comparison"] = {
            "method": "per_step_same_prefix",
            "max_total_variation": worst,
            "tolerance": tolerance,
            "max_absolute_logit_difference": max(
                float(row["max_absolute_logit_difference"]) for row in rows
            ),
            "greedy_token_agreement": sum(
                float(row["greedy_token_agreement"]) for row in rows
            )
            / 4,
        }
        _require(
            worst <= tolerance,
            f"cached/same-prefix probability difference {worst:.8g} exceeds {tolerance}",
        )
        report["status"] = "passed"
        return report
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = str(error)
        raise
    finally:
        report["verification_seconds"] = round(time.monotonic() - started, 3)
        if report_path is not None:
            _write_report(report_path, report)
