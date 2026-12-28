import unittest
from unittest.mock import patch
import types

from abgroloop._abranklift import (
    CANDIDATE_BUDGET,
    EXPECTED_MUTATION_POLICY,
    MutationAction,
    MutationPolicy,
    SequenceState,
    apply_action,
    legal_actions,
    mutation_policy_from_metadata,
    masks_with_anarcii,
    top_policy_mutations,
)
from abgroloop._abranklift_model import NETWORK_SCHEMA, NetworkConfig, config_dict


class AbRankLiftMutationTests(unittest.TestCase):
    def setUp(self):
        self.state = SequenceState("AA", "AA")
        self.masks = {"H": [True, False], "L": [False, False]}

    def test_public_network_contract_is_importable_without_torch(self):
        self.assertEqual(NETWORK_SCHEMA, "abgroloop.abranklift.network.v1")
        self.assertEqual(config_dict(NetworkConfig())["max_chain_length"], 510)

    def test_legal_space_applies_biochemical_guards(self):
        actions = legal_actions(self.state, self.masks)
        mutation_targets = {action.target_aa for action in actions if not action.is_stop}
        self.assertEqual(len(actions), 19)  # 18 mutations plus STOP.
        self.assertNotIn("A", mutation_targets)
        self.assertNotIn("C", mutation_targets)
        self.assertTrue(actions[-1].is_stop)

    def test_new_nglyco_site_is_rejected(self):
        state = SequenceState("AAS", "AA")
        with self.assertRaisesRegex(ValueError, "glycosylation"):
            apply_action(
                state,
                MutationAction("H", 0, "N"),
                {"H": [True, False, False], "L": [False, False]},
            )

    def test_top_policy_scores_complete_space_and_is_deterministic(self):
        def scorer(_parent, _state, _masks, actions):
            return {
                action.key: (0.0 if action.is_stop else float(ord(action.target_aa)))
                for action in actions
            }

        selected, audit = top_policy_mutations(
            scorer,
            {"antigen_sequence": "A" * 50},
            self.state,
            self.masks,
            MutationPolicy(),
            CANDIDATE_BUDGET,
        )
        self.assertEqual(selected[0].target_aa, max(action.target_aa for action in selected))
        self.assertEqual(audit["complete_legal_mutations"], 18)
        self.assertEqual(audit["effective_budget"], 18)

    def test_incomplete_policy_scores_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "complete legal action space"):
            top_policy_mutations(
                lambda *_args: {},
                {"antigen_sequence": "A" * 50},
                self.state,
                self.masks,
                MutationPolicy(),
            )

    def test_mutation_policy_requires_the_exact_released_contract(self):
        policy = mutation_policy_from_metadata(
            {"mutation_policy": dict(EXPECTED_MUTATION_POLICY)}
        )
        self.assertTrue(policy.forbid_cysteine_creation)
        self.assertTrue(policy.forbid_nglyco_motif_creation)
        self.assertTrue(policy.forbid_noncanonical_residues)
        changed = dict(EXPECTED_MUTATION_POLICY)
        changed["allow_indels"] = True
        with self.assertRaisesRegex(ValueError, "differs"):
            mutation_policy_from_metadata({"mutation_policy": changed})

    def test_anarcii_backend_is_selected_explicitly(self):
        calls = []

        class Position:
            def __init__(self, region):
                self.region = region

            def is_in_cdr(self):
                return self.region.startswith("CDR")

            def get_region(self):
                return self.region

        class Numbered:
            tail = ""

            def __init__(self, sequence, heavy):
                self.sequence = sequence
                self.heavy = heavy

            def __iter__(self):
                regions = ["CDR1", "CDR2", "CDR3"]
                return iter((Position(regions[index % 3]), residue) for index, residue in enumerate(self.sequence))

            def is_heavy_chain(self):
                return self.heavy

            def is_light_chain(self):
                return not self.heavy

        class Chain:
            @staticmethod
            def batch(values, *, scheme, use_anarcii):
                calls.append((dict(values), scheme, use_anarcii))
                return {
                    "H": Numbered(values["H"], True),
                    "L": Numbered(values["L"], False),
                }, []

        fake_module = types.SimpleNamespace(Chain=Chain)
        with patch("importlib.metadata.version", side_effect=lambda name: {"abnumber": "0.4.4", "anarcii": "2.0.5"}[name]), patch.dict("sys.modules", {"abnumber": fake_module}):
            masks = masks_with_anarcii("AAA", "AAA")
        self.assertEqual(calls, [({"H": "AAA", "L": "AAA"}, "imgt", True)])
        self.assertEqual(masks, {"H": [True, True, True], "L": [True, True, True]})


if __name__ == "__main__":
    unittest.main()
