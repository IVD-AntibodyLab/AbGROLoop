import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from abgroloop import __version__
from abgroloop.cli import OFFICIAL_BASE_SOURCES, main, read_single_fasta, resolve_and_verify


class PublicationCliTests(unittest.TestCase):
    def _release(self, root: Path) -> Path:
        project_names = {
            "selabgen": "AbGROLoop_SelAbGen_adapter.pt",
            "acrrank": "AbGROLoop_ACRRank_ranker.pt",
            "abranklift": "AbGROLoop_AbRankLift_policy.pt",
        }
        dependency_files = {
            "mage": (
                "config.json",
                "generation_config.json",
                "pytorch_model.bin",
                "special_tokens_map.json",
                "tokenizer.json",
                "tokenizer_config.json",
            ),
            "progen2": (
                "progen2/models/progen/configuration_progen.py",
                "progen2/models/progen/modeling_progen.py",
            ),
            "esmc-600m-2024-12": ("esmc_600m_2024_12_v0.pth",),
            "palm-roformer-heavy": (
                "config.json",
                "pytorch_model.bin",
                "special_tokens_map.json",
                "tokenizer_config.json",
                "vocab.txt",
            ),
            "palm-roformer-light": (
                "config.json",
                "pytorch_model.bin",
                "special_tokens_map.json",
                "tokenizer_config.json",
                "vocab.txt",
            ),
        }

        def write_entry(directory: Path, names):
            pins = []
            for name in names:
                path = directory / name
                path.parent.mkdir(parents=True, exist_ok=True)
                payload = f"{directory.name}:{name}\n".encode()
                path.write_bytes(payload)
                pins.append(
                    {
                        "path": name,
                        "size": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                )
            return pins

        project = {}
        for offset, (name, filename) in enumerate(project_names.items(), 1):
            project[name] = {
                "revision": format(offset, "x") * 40,
                "verification_status": "PROVEN",
                "files": write_entry(root / "models" / name, (filename,)),
            }
        dependencies = {
            name: {
                "revision": f"fixed-{name}",
                "verification_status": "PROVEN",
                "source": dict(OFFICIAL_BASE_SOURCES[name]),
                "files": write_entry(root / "base" / name, files),
            }
            for name, files in dependency_files.items()
        }
        lock = {
            "schema": "abgroloop.models.lock.v1",
            "release_ready": True,
            "source_revision": "f" * 40,
            "runtime_versions": {"torch": "2.10.0+cu128"},
            "project_models": project,
            "base_dependencies": dependencies,
        }
        metadata = root / "metadata"
        metadata.mkdir()
        lock_path = metadata / "AbGROLoop-models.lock.json"
        lock_path.write_text(
            json.dumps(lock), encoding="utf-8"
        )
        validation = root / "validation"
        validation.mkdir()
        readiness = {
            "schema": "abgroloop.release-readiness.v1",
            "status": "PASS",
            "code_version": __version__,
            "source_revision": lock["source_revision"],
            "model_lock_sha256": hashlib.sha256(lock_path.read_bytes()).hexdigest(),
            "gates": {
                "source_scan": "PASS",
                "weight_integrity": "PASS",
                "base_dependencies": "PASS",
                "full_loop_smoke": "PASS",
            },
            "gpu_smoke": {
                "summary_sha256": "a" * 64,
                "gpu": "test GPU",
                "torch": "2.10.0+cu128",
                "cuda": "12.8",
            },
        }
        (validation / "release-readiness.json").write_text(
            json.dumps(readiness), encoding="utf-8"
        )
        return root

    def test_verify_checks_portable_release(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self._release(Path(directory) / "AbGROLoop")
            release = resolve_and_verify(root)
            self.assertEqual(len(release.evidence), 8)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(["verify", "--artifact-root", str(root)]), 0)
            result = json.loads(output.getvalue())
            self.assertEqual(result["status"], "PASS")
            self.assertFalse(result["absolute_paths_exported"])

    def test_verify_rejects_changed_weight(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self._release(Path(directory) / "AbGROLoop")
            (root / "models" / "acrrank" / "AbGROLoop_ACRRank_ranker.pt").write_bytes(
                b"changed"
            )
            with self.assertRaisesRegex(RuntimeError, "differs"):
                resolve_and_verify(root)

    def test_verify_rejects_missing_readiness_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self._release(Path(directory) / "AbGROLoop")
            (root / "validation" / "release-readiness.json").unlink()
            with self.assertRaisesRegex(RuntimeError, "readiness"):
                resolve_and_verify(root)

    def test_fasta_requires_one_canonical_record(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "antigen.fasta"
            path.write_text(">antigen\nACDEFG\nHIK\n", encoding="utf-8")
            self.assertEqual(read_single_fasta(path), "ACDEFGHIK")
            path.write_text(">one\nACD\n>two\nEFG\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly one"):
                read_single_fasta(path)

    def test_run_uses_only_the_frozen_publication_interface(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self._release(Path(directory) / "AbGROLoop")
            fasta = Path(directory) / "antigen.fasta"
            fasta.write_text(">antigen\nACDEFGHIK\n", encoding="utf-8")
            destination = Path(directory) / "results"
            fake_resources = {
                "selabgen": object(),
                "acrrank": {},
                "abranklift_weight": Path("policy.pt"),
                "abranklift_sha256": "a" * 64,
            }
            with mock.patch(
                "abgroloop.cli.build_runtime_resources", return_value=fake_resources
            ), mock.patch(
                "abgroloop.pipeline.run_full_loop",
                return_value={"schema": "abgroloop.closed-loop.v1", "status": "PASS"},
            ) as runner:
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    code = main(
                        [
                            "run",
                            "--artifact-root",
                            str(root),
                            "--sequence-file",
                            str(fasta),
                            "--output",
                            str(destination),
                        ]
                    )
            self.assertEqual(code, 0)
            runner.assert_called_once()
            args, kwargs = runner.call_args
            self.assertEqual(args[0], "ACDEFGHIK")
            self.assertEqual(args[1], destination)
            self.assertNotIn("profile", kwargs)
            self.assertEqual(os.environ.get("CUBLAS_WORKSPACE_CONFIG"), ":4096:8")


if __name__ == "__main__":
    unittest.main()
