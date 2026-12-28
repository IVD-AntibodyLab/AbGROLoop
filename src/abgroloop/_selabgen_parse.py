"""Input and generated-sequence parsing for the SelAbGen component.

This module deliberately has no machine paths and no heavyweight imports.  The
parser preserves the reviewed PAD/EOS and ``[LC]`` boundary contract used to
produce the published SelAbGen adapter.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
MIN_ANTIGEN_LENGTH = 50
MAX_ANTIGEN_LENGTH = 299
MIN_CHAIN_LENGTH = 100


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize_antigen(value: str) -> str:
    """Validate and normalize one antigen amino-acid sequence."""

    sequence = "".join(value.split()).upper()
    if not sequence:
        raise ValueError("antigen sequence is empty")
    invalid = sorted(set(sequence) - AMINO_ACIDS)
    if invalid:
        raise ValueError(
            "antigen sequence contains non-standard amino-acid characters: "
            + "".join(invalid)
        )
    if not MIN_ANTIGEN_LENGTH <= len(sequence) <= MAX_ANTIGEN_LENGTH:
        raise ValueError(
            f"antigen length must be {MIN_ANTIGEN_LENGTH}-{MAX_ANTIGEN_LENGTH}; "
            f"observed {len(sequence)}"
        )
    return sequence


def read_antigen(path: str | Path) -> str:
    """Read one plain sequence or one-entry FASTA without truncation."""

    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    headers = [index for index, line in enumerate(lines) if line.strip().startswith(">")]
    if len(headers) > 1:
        raise ValueError("SelAbGen accepts exactly one FASTA entry")
    if headers:
        header = headers[0]
        if any(line.strip() for line in lines[:header]):
            raise ValueError("unexpected sequence content before the FASTA header")
        lines = lines[header + 1 :]
    return normalize_antigen("".join(lines))


def parse_generated_suffix(raw: str, eos_seen: bool) -> dict[str, object]:
    """Parse a generated heavy/light suffix using the reviewed native rules."""

    text = "".join(raw.split())
    endings = [
        (text.find(marker), name, marker)
        for name, marker in (("PAD", "<|pad|>"), ("EOS", "<|eos|>"))
        if marker in text
    ]
    if endings:
        offset, termination, marker = min(endings)
        body = text[:offset]
        ignored = len(text) - offset - len(marker)
    else:
        offset = len(text)
        ignored = 0
        body = text
        termination = "EOS_metadata" if eos_seen else "none"

    boundary = termination != "none"
    light_chain_markers = body.count("[LC]")
    heavy, light = body.split("[LC]") if light_chain_markers == 1 else ("", "")

    if light_chain_markers == 0:
        status = "missing_LC_before_boundary"
    elif light_chain_markers > 1:
        status = "multiple_LC_before_boundary"
    elif not heavy or not light:
        status = "empty_chain"
    elif set(heavy + light) - AMINO_ACIDS:
        status = "nonstandard_content_before_boundary"
    else:
        status = "pair_content_valid"

    valid = status == "pair_content_valid"
    length_pass = valid and min(len(heavy), len(light)) >= MIN_CHAIN_LENGTH
    passed = length_pass and boundary
    qc_status = (
        status
        if not valid
        else "short_chain"
        if not length_pass
        else "unconfirmed_termination"
        if not boundary
        else "basic_qc_pass"
    )
    return {
        "termination": termination,
        "boundary_observed": boundary,
        "termination_offset": offset,
        "ignored_tail_characters": ignored,
        "whitespace_removed": len(raw) - len(text),
        "parsed_heavy": heavy,
        "parsed_light": light,
        "parsed_heavy_length": len(heavy),
        "parsed_light_length": len(light),
        "LC_before_boundary": light_chain_markers,
        "parse_status": status,
        "pair_content_valid": valid,
        "terminated_pair_content_valid": valid and boundary,
        "length_screen_pass": length_pass,
        "unterminated_content_valid": valid and not boundary,
        "basic_qc_pass": passed,
        "qc_status": qc_status,
        "parsed_pair_sha256": _sha256_text(heavy + "|" + light) if valid else "",
    }
