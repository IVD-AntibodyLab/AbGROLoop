from __future__ import annotations
import argparse
import json
from pathlib import Path
from .config import load_and_validate
from .planner import build_plan

def main(argv=None):
    parser = argparse.ArgumentParser(prog="abgroloop")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("validate-config", "plan"):
        command = sub.add_parser(name)
        command.add_argument("--config", required=True, type=Path)
        command.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    config, _ = load_and_validate(args.config)
    result = {"status": "valid", "mode": config["mode"]} if args.command == "validate-config" else build_plan(config)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output: args.output.write_text(text, encoding="utf-8")
    else: print(text, end="")
    return 0

if __name__ == "__main__": raise SystemExit(main())
