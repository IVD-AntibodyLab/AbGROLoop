from __future__ import annotations
import json
from pathlib import Path
from .contracts import validate_config

def load_json(path: str | Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("configuration root must be an object")
    return value

def load_and_validate(path: str | Path):
    value = load_json(path)
    return value, validate_config(value)
