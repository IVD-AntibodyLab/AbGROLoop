from __future__ import annotations

from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from abgroloop.cli import OFFICIAL_BASE_SOURCES
from abgroloop.pipeline import PUBLISHED_PROFILE


ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "run_abgroloop_release_smoke.py"
SPEC = importlib.util.spec_from_file_location("run_abgroloop_release_smoke", SCRIPT)
assert SPEC and SPEC.loader
smoke_tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(smoke_tool)


class ReleaseSmokeTests(unittest.TestCase):
    def _write_entry(self, directory: Path, names: tuple[str, ...]):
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
        projects = {}
        for offset, (name, filename) in enumerate(project_names.items(), 1):
            projects[name] = {
                "revision": format(offset, "x") * 40,
                "verification_status": "PROVEN",
                "files": self._write_entry(root / "models" / name, (filename,)),
            }
        bases = {
            name: {
                "verification_status": "PROVEN",
                "source": dict(OFFICIAL_BASE_SOURCES[name]),
                "files": self._write_entry(root / "base" / name, files),
            }
            for name, files in dependency_files.items()
        }
        lock = {
            "schema": "abgroloop.models.lock.v1",
            "release_ready": True,
            "source_revision": "f" * 40,
            "runtime_versions": {
                "python": "3.10.13",
                "torch": "2.10.0+cu128",
                "cuda": "12.8",
            },
            "project_models": projects,
            "base_dependencies": bases,
        }
        metadata = root / "metadata"
        metadata.mkdir()
        (metadata / "AbGROLoop-models.lock.json").write_text(
            json.dumps(lock), encoding="utf-8"
        )
        return root

    @staticmethod
    def _summary(weighted: bool = True):
        return {
            "schema": "abgroloop.closed-loop.v1",
            "status": "PASS",
            "profile": asdict(PUBLISHED_PROFILE),
            "components": {
                "selabgen": {"weighted_inference": True},
                "acrrank": {"weighted_inference": True},
                "abranklift": {"weighted_inference": weighted},
            },
            "semantics": {"affinity_measured": False, "clinical_evidence": False},
        }

    def test_bootstrap_smoke_requires_no_existing_readiness(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self._release(Path(directory) / "artifacts")
            fasta = Path(directory) / "antigen.fasta"
            fasta.write_text(">antigen\nACDEFGHIK\n", encoding="utf-8")
            output = Path(directory) / "smoke"

            def runner(_antigen, destination, **_kwargs):
                destination.mkdir()
                summary = self._summary()
                (destination / "AbGROLoop_summary.json").write_text(
                    json.dumps(summary), encoding="utf-8"
                )
                return summary

            with mock.patch.object(
                smoke_tool,
                "build_runtime_resources",
                return_value={
                    "selabgen": object(),
                    "acrrank": {},
                    "abranklift_weight": Path("policy.pt"),
                    "abranklift_sha256": "a" * 64,
                },
            ):
                result = smoke_tool.run_release_smoke(
                    source_root=ROOT,
                    artifact_root=root,
                    sequence_file=fasta,
                    output=output,
                    observed_source_revision="f" * 40,
                    runtime_checker=lambda _lock: {
                        "python": "3.10.13",
                        "torch": "2.10.0+cu128",
                        "cuda": "12.8",
                        "gpu": "test GPU",
                    },
                    runner=runner,
                )
            self.assertEqual(result["status"], "PASS")
            self.assertFalse((root / "validation" / "release-readiness.json").exists())
            self.assertEqual(smoke_tool.os.environ["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")

    def test_changed_weight_is_rejected_before_runner(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self._release(Path(directory) / "artifacts")
            (root / "models" / "acrrank" / "AbGROLoop_ACRRank_ranker.pt").write_bytes(
                b"changed"
            )
            fasta = Path(directory) / "antigen.fasta"
            fasta.write_text(">antigen\nACDEFGHIK\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "differs"):
                smoke_tool.run_release_smoke(
                    source_root=ROOT,
                    artifact_root=root,
                    sequence_file=fasta,
                    output=Path(directory) / "smoke",
                    observed_source_revision="f" * 40,
                    runtime_checker=lambda _lock: {},
                    runner=mock.Mock(),
                )

    def test_readiness_or_unweighted_component_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self._release(Path(directory) / "artifacts")
            validation = root / "validation"
            validation.mkdir()
            (validation / "release-readiness.json").write_text("{}", encoding="utf-8")
            fasta = Path(directory) / "antigen.fasta"
            fasta.write_text(">antigen\nACDEFGHIK\n", encoding="utf-8")
            with self.assertRaisesRegex(smoke_tool.ReleaseSmokeError, "already exists"):
                smoke_tool.run_release_smoke(
                    source_root=ROOT,
                    artifact_root=root,
                    sequence_file=fasta,
                    output=Path(directory) / "smoke",
                    observed_source_revision="f" * 40,
                    runtime_checker=lambda _lock: {},
                    runner=mock.Mock(),
                )
            with self.assertRaisesRegex(smoke_tool.ReleaseSmokeError, "weighted inference"):
                smoke_tool.validate_full_loop_summary(self._summary(weighted=False))

    def test_non_gpu_runtime_is_fail_closed(self):
        lock = {
            "runtime_versions": {
                "python": "3.10.13",
                "torch": "2.10.0+cu128",
                "cuda": "12.8",
            }
        }
        fake_torch = mock.Mock()
        fake_torch.cuda.is_available.return_value = False
        with mock.patch.dict("sys.modules", {"torch": fake_torch}):
            with self.assertRaisesRegex(smoke_tool.ReleaseSmokeError, "CUDA is unavailable"):
                smoke_tool.verify_gpu_runtime(lock)


if __name__ == "__main__":
    unittest.main()
