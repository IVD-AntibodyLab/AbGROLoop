import csv
from pathlib import Path
import tempfile
import unittest

from abgroloop._abranklift import MutationPolicy

from abgroloop.pipeline import (
    PUBLISHED_PROFILE,
    PublicationProfile,
    _candidate_records,
    require_publication_profile,
    validate_runtime_profile,
    select_bottom,
    select_retained,
    selection_count,
    run_full_loop,
)


class PipelineContractTests(unittest.TestCase):
    def test_publication_profile_is_frozen(self):
        require_publication_profile(PUBLISHED_PROFILE)
        with self.assertRaises(ValueError):
            require_publication_profile(PublicationProfile(ranking_batch_size=64))
        validate_runtime_profile(PublicationProfile(iterations=3, ranking_batch_size=64))
        validate_runtime_profile(PublicationProfile(selabgen_raw_draws=99))
        with self.assertRaisesRegex(ValueError, "zero or at least two"):
            validate_runtime_profile(PublicationProfile(max_initial_candidates=1))

    def test_zero_initial_cap_keeps_every_unique_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidates.csv"
            rows = [
                {"antigen_sequence": "ACDEFG", "VH": f"H{index}", "VL": f"L{index}"}
                for index in range(3)
            ]
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=("antigen_sequence", "VH", "VL"))
                writer.writeheader()
                writer.writerows(rows)
            masker = lambda _vh, _vl: {"H": [], "L": []}
            records, audit = _candidate_records(path, "ACDEFG", 0, masker)
            self.assertEqual(len(records), 3)
            self.assertEqual(audit["accepted_candidates"], 3)
            capped, _ = _candidate_records(path, "ACDEFG", 2, masker)
            self.assertEqual(len(capped), 2)

    def test_selection_rounds_up(self):
        self.assertEqual(selection_count(3, 50), 2)
        ranks = {"a": 1, "b": 2, "c": 3}
        self.assertEqual(select_bottom(ranks, ranks, 50), ["c", "b"])

    def test_persistent_retention_uses_every_outer_ranking(self):
        records = {
            identifier: {"record_id": identifier}
            for identifier in ("a", "b", "c", "d")
        }
        ranks = {"a": 1, "b": 2, "c": 3, "d": 4}
        history = {
            "a": [(1, 4), (1, 4)],
            "b": [(3, 4), (2, 4)],
            "c": [(2, 4), (3, 4)],
            "d": [(4, 4), (4, 4)],
        }
        selected, audit = select_retained(
            records, ranks, history, expected_history_length=2,
            retention_rule="persistent",
        )
        self.assertEqual([row["record_id"] for row in selected], ["a"])
        self.assertEqual(audit["persistent_ids"], ["a"])

        final_selected, final_audit = select_retained(
            records, ranks, history, expected_history_length=2
        )
        self.assertEqual([row["record_id"] for row in final_selected], ["a", "b"])
        self.assertEqual(final_audit["selected_ids"], ["a", "b"])
        self.assertEqual(final_audit["persistent_ids"], ["a"])
        capped, capped_audit = select_retained(
            records, ranks, history, expected_history_length=2, final_top_k=1
        )
        self.assertEqual([row["record_id"] for row in capped], ["a"])
        self.assertEqual(capped_audit["final_top_k"], 1)

        all_selected, all_audit = select_retained(
            records,
            ranks,
            history,
            expected_history_length=2,
            final_top_percent=1,
            persistent_top_percent=1,
            retention_rule="all_survivors",
        )
        self.assertEqual([row["record_id"] for row in all_selected], ["a", "b", "c", "d"])
        self.assertEqual(all_audit["selected_candidate_count"], 4)

    def test_full_loop_orchestration_with_weighted_interfaces(self):
        antigen = "ACDEFGHIKLMNPQRSTVWY" * 3

        def fake_selabgen(_antigen, output, _resources, *, raw_draws):
            self.assertEqual(raw_draws, 1000)
            output = Path(output)
            output.mkdir(parents=True)
            path = output / "selabgen_candidates.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=("antigen_sequence", "VH", "VL")
                )
                writer.writeheader()
                for residue in "ADEG":
                    writer.writerow(
                        {
                            "antigen_sequence": antigen,
                            "VH": residue * 100,
                            "VL": "F" * 99 + residue,
                        }
                    )
            return path

        def fake_acrrank(records_file, output_dir, _resources, **kwargs):
            output = Path(output_dir)
            output.mkdir()
            with Path(records_file).open(encoding="utf-8", newline="") as handle:
                records = list(csv.DictReader(handle))
            grouped = {}
            for row in records:
                grouped.setdefault(row["object_id"], []).append(row["record_id"])
            rank_rows = []
            for object_id, identifiers in grouped.items():
                # Mutants sort before their parent; initial candidates keep numeric order.
                ordered = sorted(
                    identifiers,
                    key=lambda value: (0 if "mutation" in value else 1, value),
                )
                for rank, identifier in enumerate(ordered, 1):
                    rank_rows.append(
                        {
                            "object_id": object_id,
                            "record_id": identifier,
                            "rank": rank,
                            "candidate_count": len(ordered),
                        }
                    )
            with (output / "rankings.csv").open(
                "w", encoding="utf-8", newline=""
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=rank_rows[0])
                writer.writeheader()
                writer.writerows(rank_rows)
            pairs_file = kwargs.get("pairs_file")
            if pairs_file:
                with Path(pairs_file).open(encoding="utf-8", newline="") as handle:
                    pairs = list(csv.DictReader(handle))
                with (output / "pair_predictions.csv").open(
                    "w", encoding="utf-8", newline=""
                ) as handle:
                    fields = (
                        "object_id",
                        "pair_id",
                        "left_record_id",
                        "right_record_id",
                        "prediction",
                        "predicted_stronger_record_id",
                    )
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    for pair in pairs:
                        writer.writerow(
                            {
                                **pair,
                                "prediction": "right_stronger",
                                "predicted_stronger_record_id": pair["right_record_id"],
                            }
                        )
            return {"schema": "test.acrrank", "status": "complete"}

        class FakeScorer:
            candidate_budget = 64
            rounds = 2
            actions_per_round = 1
            mutation_policy = MutationPolicy()

            def __call__(self, _parent, _state, _masks, actions):
                return {action.key: -float(index) for index, action in enumerate(actions)}

        def fake_masker(vh, vl):
            return {"H": [True] * len(vh), "L": [True] * len(vl)}

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            summary = run_full_loop(
                antigen,
                output,
                selabgen_resources=None,
                acrrank_resources={},
                abranklift_weight=Path(temporary) / "weight.pt",
                abranklift_sha256="0" * 64,
                selabgen_runner=fake_selabgen,
                acrrank_runner=fake_acrrank,
                policy_scorer_factory=lambda *args, **kwargs: FakeScorer(),
                masker=fake_masker,
            )
            self.assertEqual(summary["status"], "PASS")
            self.assertEqual(summary["profile_mode"], "publication")
            self.assertGreater(summary["components"]["abranklift"]["policy_calls"], 0)
            self.assertTrue((output / "AbGROLoop_candidates.csv").is_file())

            custom_output = Path(temporary) / "custom-run"
            custom = run_full_loop(
                antigen,
                custom_output,
                selabgen_resources=None,
                acrrank_resources={},
                abranklift_weight=Path(temporary) / "weight.pt",
                abranklift_sha256="0" * 64,
                # Explicit legacy retention remains available for callers that
                # want a cap; the published default keeps all survivors.
                profile=PublicationProfile(
                    iterations=3,
                    final_top_k=2,
                    retention_rule="final_round",
                ),
                selabgen_runner=fake_selabgen,
                acrrank_runner=fake_acrrank,
                policy_scorer_factory=lambda *args, **kwargs: FakeScorer(),
                masker=fake_masker,
            )
            self.assertEqual(custom["profile_mode"], "custom")
            self.assertEqual(custom["profile"]["iterations"], 3)
            self.assertLessEqual(custom["retained_candidate_count"], 2)


if __name__ == "__main__":
    unittest.main()
