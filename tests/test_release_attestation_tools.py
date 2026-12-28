from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    specification = importlib.util.spec_from_file_location(path.stem, path)
    assert specification and specification.loader
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


lock_tool = load_script("build_abgroloop_model_lock.py")
attest_tool = load_script("attest_abgroloop_release.py")


class ReleaseToolFixtures:
    def base_audit(self):
        dependencies = {}
        for name in lock_tool.BASE_DEPENDENCIES:
            payload = f"{name}\n".encode("ascii")
            dependencies[name] = {
                "display_name": name,
                "artifact_subdir": f"base/{name}",
                "source": {"type": "fixed", "identifier": name},
                "verification_status": "PROVEN",
                "pending_evidence": None,
                "files": [
                    {
                        "path": "artifact.bin",
                        "bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                ],
            }
        return {
            "schema": lock_tool.BASE_SCHEMA,
            "release_ready": False,
            "dependencies": dependencies,
        }

    def weight_report(self):
        outputs = {}
        for name, filename in lock_tool.WEIGHT_NAMES.items():
            payload = f"{name}-weight".encode("ascii")
            outputs[name] = {
                "file": filename,
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "tensor_equivalence": {
                    "key_set_equal": True,
                    "shape_dtype_equal": True,
                    "all_tensors_torch_equal": True,
                },
            }
        return {
            "schema": lock_tool.WEIGHT_SCHEMA,
            "status": "PASS",
            "metadata_policy": "inference-only allowlist",
            "source_tensor_values_modified": False,
            "outputs": outputs,
        }

    def model_lock(self):
        return lock_tool.build_model_lock(
            self.base_audit(),
            self.weight_report(),
            source_revision="a" * 40,
            model_revisions={name: str(index) * 40 for index, name in enumerate(lock_tool.COMPONENTS, 1)},
        )

    def base_report(self, model_lock):
        return {
            "schema": "abgroloop.base-dependencies.verification.v1",
            "status": "PASS",
            "require_proven": True,
            "dependencies": {
                name: {
                    "verification_status": "PROVEN",
                    "files": [
                        {
                            "path": pin["path"],
                            "bytes": pin["size"],
                            "sha256": pin["sha256"],
                        }
                        for pin in entry["files"]
                    ],
                }
                for name, entry in model_lock["base_dependencies"].items()
            },
        }

    def summary(self):
        return {
            "schema": "abgroloop.closed-loop.v1",
            "status": "PASS",
            "profile": dict(attest_tool.EXPECTED_PROFILE),
            "components": {
                "selabgen": {"weighted_inference": True},
                "acrrank": {"weighted_inference": True},
                "abranklift": {"weighted_inference": True},
            },
            "semantics": {"affinity_measured": False, "clinical_evidence": False},
        }


class ModelLockBuilderTests(unittest.TestCase, ReleaseToolFixtures):
    def test_builds_release_ready_lock_from_proven_evidence(self):
        lock = self.model_lock()
        self.assertTrue(lock["release_ready"])
        self.assertEqual(lock["source_revision"], "a" * 40)
        self.assertEqual(set(lock["project_models"]), set(lock_tool.COMPONENTS))
        self.assertEqual(set(lock["base_dependencies"]), set(lock_tool.BASE_DEPENDENCIES))
        self.assertEqual(
            lock["project_models"]["acrrank"]["files"][0]["path"],
            "AbGROLoop_ACRRank_ranker.pt",
        )

    def test_unknown_base_dependency_is_rejected(self):
        audit = self.base_audit()
        audit["dependencies"]["mage"]["verification_status"] = "UNKNOWN"
        with self.assertRaisesRegex(lock_tool.LockBuildError, "not PROVEN"):
            lock_tool.build_model_lock(
                audit,
                self.weight_report(),
                source_revision="a" * 40,
                model_revisions={name: "b" * 40 for name in lock_tool.COMPONENTS},
            )

    def test_inexact_tensor_evidence_is_rejected(self):
        report = self.weight_report()
        report["outputs"]["selabgen"]["tensor_equivalence"]["all_tensors_torch_equal"] = False
        with self.assertRaisesRegex(lock_tool.LockBuildError, "tensor-equivalence"):
            lock_tool.build_model_lock(
                self.base_audit(),
                report,
                source_revision="a" * 40,
                model_revisions={name: "b" * 40 for name in lock_tool.COMPONENTS},
            )


class ReleaseAttestationTests(unittest.TestCase, ReleaseToolFixtures):
    def write_json(self, path: Path, value) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def fixture(self, root: Path):
        source = root / "source"
        source.mkdir()
        (source / "README.md").write_text("# AbGROLoop\n", encoding="utf-8")
        (source / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
        lock = self.model_lock()
        paths = {
            "source": source,
            "lock": self.write_json(root / "evidence" / "lock.json", lock),
            "weights": self.write_json(root / "evidence" / "weights.json", self.weight_report()),
            "base": self.write_json(root / "evidence" / "base.json", self.base_report(lock)),
            "summary": self.write_json(root / "evidence" / "summary.json", self.summary()),
        }
        return paths

    def test_attestation_binds_source_lock_and_gpu_smoke(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.fixture(Path(directory))
            result = attest_tool.attest_release(
                source_root=paths["source"],
                model_lock_path=paths["lock"],
                weight_report_path=paths["weights"],
                base_report_path=paths["base"],
                full_loop_summary_path=paths["summary"],
                runtime_identity={
                    "python": "3.10.13",
                    "torch": "2.10.0+cu128",
                    "cuda": "12.8",
                    "gpu": "test GPU",
                },
                observed_source_revision="a" * 40,
            )
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(set(result["gates"]), set(attest_tool.GATES))
            self.assertEqual(result["source_revision"], "a" * 40)
            self.assertTrue(result["gpu_smoke"]["summary_sha256"])
            self.assertFalse(result["absolute_paths_exported"])

    def test_secret_or_unweighted_component_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.fixture(Path(directory))
            (paths["source"] / "bad.txt").write_text("hf_" + "A" * 30, encoding="utf-8")
            with self.assertRaisesRegex(attest_tool.AttestationError, "forbidden"):
                attest_tool.scan_source(paths["source"])
            (paths["source"] / "bad.txt").unlink()
            summary = self.summary()
            summary["components"]["abranklift"]["weighted_inference"] = False
            with self.assertRaisesRegex(attest_tool.AttestationError, "weighted inference"):
                attest_tool.verify_full_loop(summary)


if __name__ == "__main__":
    unittest.main()
