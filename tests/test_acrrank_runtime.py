import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from abgroloop._acrrank import all_pairs, prediction_rows, read_records
from abgroloop._acrrank_encoders import (
    _adapt_esmc_state,
    _esmc_key_mapping,
    verify_snapshot,
)
from abgroloop._acrrank_model import DEFAULT_ARCHITECTURE, validate_architecture


ANTIGEN = "A" * 50
VH = "C" * 100
VL = "D" * 100


class ESMCStateTests(unittest.TestCase):
    def setUp(self):
        names, extras = _esmc_key_mapping(36)
        self.assertEqual((len(names), len(set(names.values())), len(extras)), (368, 368, 108))
        self.native = {
            key: SimpleNamespace(shape=(2,), is_floating_point=lambda: True)
            for key in names
        }
        self.fused = {name: self.native[key] for key, name in names.items()}
        self.extra = {key: SimpleNamespace(dtype="torch.uint8", ndim=1) for key in extras}

    def test_whole_layouts_preserve_every_parameter(self):
        for state in (self.native, self.fused, {**self.fused, **self.extra}):
            translated = _adapt_esmc_state(state, self.native, 36)
            self.assertEqual(set(translated), set(self.native))
            for key, tensor in self.native.items():
                self.assertIs(translated[key], tensor)

    def test_mixed_missing_unknown_and_partial_state_rejected(self):
        first = next(iter(self.native))
        missing = dict(self.native)
        del missing[first]
        mixed = {**missing, next(iter(self.fused)): self.native[first]}
        for state in (missing, mixed, {**self.native, "unknown": self.native[first]},
                      {**self.fused, next(iter(self.extra)): next(iter(self.extra.values()))},
                      {**self.native, **self.extra}):
            with self.assertRaisesRegex(ValueError, "key mismatch"):
                _adapt_esmc_state(state, self.native, 36)

    def test_invalid_tensor_and_runtime_state_rejected(self):
        for shape, is_float in (((1,), True), ((2,), False)):
            broken = SimpleNamespace(shape=shape, is_floating_point=lambda: is_float)
            state = {**self.native, next(iter(self.native)): broken}
            with self.assertRaisesRegex(ValueError, "tensor differs"):
                _adapt_esmc_state(state, self.native, 36)
        state = {**self.fused, **self.extra}
        state[next(iter(self.extra))] = SimpleNamespace(dtype="torch.uint8", ndim=2)
        with self.assertRaisesRegex(ValueError, "runtime-state"):
            _adapt_esmc_state(state, self.native, 36)
        with self.assertRaisesRegex(ValueError, "installed ESMC"):
            _adapt_esmc_state(self.native, {}, 36)


class ACRRankContractTests(unittest.TestCase):
    def write_records(self, directory: Path, rows: list[str]) -> Path:
        path = directory / "records.csv"
        path.write_text(
            "object_id,record_id,antigen_sequence,VH,VL\n" + "\n".join(rows) + "\n",
            encoding="utf-8",
        )
        return path

    def test_same_antigen_group_and_all_pairs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write_records(
                Path(folder),
                [
                    f"target,r1,{ANTIGEN},{VH},{VL}",
                    f"target,r2,{ANTIGEN},{VH[:-1]}E,{VL}",
                    f"target,r3,{ANTIGEN},{VH},{VL[:-1]}F",
                ],
            )
            records, order = read_records(path)
            pairs = all_pairs(records, order)
            self.assertEqual(len(pairs), 3)
            self.assertEqual({pair["object_id"] for pair in pairs}, {"target"})

    def test_multiple_antigens_in_one_group_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write_records(
                Path(folder),
                [
                    f"target,r1,{ANTIGEN},{VH},{VL}",
                    f"target,r2,{'C' * 50},{VH[:-1]}E,{VL}",
                ],
            )
            with self.assertRaisesRegex(ValueError, "multiple antigens"):
                read_records(path)

    def test_scores_are_exposed_only_as_ranks_and_directions(self):
        records = [
            {"object_id": "target", "record_id": "r1"},
            {"object_id": "target", "record_id": "r2"},
            {"object_id": "target", "record_id": "r3"},
        ]
        pairs = [
            {
                "object_id": "target",
                "pair_id": "p1",
                "left": "r1",
                "right": "r3",
            }
        ]
        rankings, directions = prediction_rows(
            records, ["target"], pairs, [0.25, 0.25, 0.75]
        )
        by_id = {row["record_id"]: row["rank"] for row in rankings}
        self.assertEqual(by_id, {"r3": 1, "r1": 2, "r2": 2})
        self.assertEqual(directions[0]["prediction"], "right_stronger")
        self.assertTrue(all("score" not in row for row in rankings + directions))

    def test_only_released_architecture_is_accepted(self):
        self.assertEqual(validate_architecture(DEFAULT_ARCHITECTURE), DEFAULT_ARCHITECTURE)
        changed = dict(DEFAULT_ARCHITECTURE, width=128)
        with self.assertRaisesRegex(ValueError, "architecture differs"):
            validate_architecture(changed)

    def test_snapshot_verifier_is_path_independent(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            payload = b"locked-base-model"
            (root / "model.safetensors").write_bytes(payload)
            pins = [
                {
                    "path": "model.safetensors",
                    "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            ]
            _, observed = verify_snapshot(root, pins)
            self.assertEqual(observed, pins)


if __name__ == "__main__":
    unittest.main()
