from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from abgroloop._selabgen import (
    GENERATION_SETTINGS,
    CACHE_TOLERANCE,
    MAGE_FILES,
    PROGEN_FILES,
    RAW_DRAWS,
    SEL_ABGEN_CONFIG_SCHEMA,
    ArtifactPin,
    SelAbGenResources,
    _unwrap_adapter_weight,
    _verify_file,
    job_seed,
    validate_adapter_config,
    verify_resources,
)
from abgroloop._selabgen_parse import (
    normalize_antigen,
    parse_generated_suffix,
    read_antigen,
)


class SelAbGenParsingTests(unittest.TestCase):
    def test_single_fasta_is_normalized_without_truncation(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "input.fasta"
            sequence = "ACDEFGHIKLMNPQRSTVWY" * 3
            path.write_text(f">target\n{sequence[:25]}\n{sequence[25:]}\n", encoding="utf-8")
            self.assertEqual(read_antigen(path), sequence)

    def test_antigen_window_and_alphabet_are_strict(self):
        with self.assertRaises(ValueError):
            normalize_antigen("A" * 49)
        with self.assertRaises(ValueError):
            normalize_antigen("A" * 59 + "X")

    def test_generated_pair_requires_boundary_and_minimum_length(self):
        heavy = "A" * 100
        light = "C" * 100
        parsed = parse_generated_suffix(f"{heavy}[LC]{light}<|eos|>", eos_seen=True)
        self.assertTrue(parsed["basic_qc_pass"])
        self.assertEqual(parsed["parsed_heavy"], heavy)
        self.assertEqual(parsed["parsed_light"], light)
        unterminated = parse_generated_suffix(f"{heavy}[LC]{light}", eos_seen=False)
        self.assertFalse(unterminated["basic_qc_pass"])
        self.assertEqual(unterminated["qc_status"], "unconfirmed_termination")


class SelAbGenLockTests(unittest.TestCase):
    def _write(self, path: Path, data: bytes) -> ArtifactPin:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return ArtifactPin(len(data), hashlib.sha256(data).hexdigest())

    def test_exact_resource_inventory_is_verified_with_logical_names(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mage = root / "mage"
            progen = root / "progen"
            adapter = root / "weights" / "AbGROLoop_SelAbGen_adapter.pt"
            pins = {}
            for name in MAGE_FILES:
                pins[f"mage/{name}"] = self._write(mage / name, name.encode("utf-8"))
            for name in PROGEN_FILES:
                pins[f"progen/{name}"] = self._write(progen / name, name.encode("utf-8"))
            pins["selabgen/adapter_weight"] = self._write(adapter, b"weight")
            resources = SelAbGenResources(mage, progen, adapter, pins)
            observed = verify_resources(resources)
            self.assertEqual(set(observed), set(pins))
            self.assertNotIn(str(root), json.dumps(observed))

    def test_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "artifact"
            path.write_bytes(b"actual")
            pin = ArtifactPin(len(b"actual"), hashlib.sha256(b"different").hexdigest())
            with self.assertRaises(ValueError):
                _verify_file(path, pin, "test/artifact")


class SelAbGenContractTests(unittest.TestCase):
    def valid_config(self):
        return {
            "schema": SEL_ABGEN_CONFIG_SCHEMA,
            "adapter_type": "custom_lora_linear",
            "lora_r": 16,
            "lora_alpha": 32,
            "target_full_names": ["transformer.h.0.attn.qkv_proj"],
            "format": "antigen[SEP]heavy[LC]light<|eos|>",
        }

    def test_config_has_no_construction_paths(self):
        config = self.valid_config()
        self.assertEqual(validate_adapter_config(config)["lora_r"], 16)
        config["base_mage_model_dir"] = "/machine/path"
        with self.assertRaises(ValueError):
            validate_adapter_config(config)

    def test_adapter_config_is_embedded_in_the_single_weight_container(self):
        state, config = _unwrap_adapter_weight(
            {
                "schema": "abgroloop.selabgen.weights.v1",
                "component": "SelAbGen",
                "adapter_config": self.valid_config(),
                "state_dict": {"module.lora_A": object()},
            }
        )
        self.assertEqual(set(state), {"module.lora_A"})
        self.assertEqual(config["schema"], SEL_ABGEN_CONFIG_SCHEMA)

        with self.assertRaises(ValueError):
            _unwrap_adapter_weight(
                {
                    "schema": "abgroloop.selabgen.weights.v1",
                    "component": "SelAbGen",
                    "state_dict": {},
                }
            )

    def test_published_generation_profile_is_frozen(self):
        self.assertEqual(RAW_DRAWS, 1000)
        self.assertEqual(GENERATION_SETTINGS["block_size"], 10)
        self.assertEqual(GENERATION_SETTINGS["top_p"], 0.9)
        self.assertEqual(GENERATION_SETTINGS["top_k"], 50)
        self.assertEqual(GENERATION_SETTINGS["max_new_tokens"], 250)
        self.assertEqual(CACHE_TOLERANCE, 0.065)

    def test_block_seed_is_deterministic_and_block_specific(self):
        digest = "a" * 64
        self.assertEqual(job_seed(digest, 3), job_seed(digest, 3))
        self.assertNotEqual(job_seed(digest, 3), job_seed(digest, 4))


if __name__ == "__main__":
    unittest.main()
