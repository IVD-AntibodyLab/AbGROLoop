import hashlib
from pathlib import Path
import tempfile
import unittest

from abgroloop._acrrank import all_pairs, prediction_rows, read_records
from abgroloop._acrrank_encoders import verify_snapshot
from abgroloop._acrrank_model import DEFAULT_ARCHITECTURE, validate_architecture


ANTIGEN = "A" * 50
VH = "C" * 100
VL = "D" * 100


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
