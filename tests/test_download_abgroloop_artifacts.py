"""Offline checks for the public artifact bootstrap path."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_abgroloop_artifacts.py"
SPEC = importlib.util.spec_from_file_location("download_abgroloop_artifacts", SCRIPT)
download = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(download)


def item(path, payload):
    return {"path": path, "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


class DownloadArtifactTests(unittest.TestCase):
    def test_lock_rejects_path_escape_before_network(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lock.json"
            project = {
                name: {
                    "repository": f"org/{name}", "revision": "a" * 40,
                    "verification_status": "PROVEN", "files": [item("weight.pt", b"weight")],
                }
                for name in download.PROJECTS
            }
            base = {
                name: {
                    "source": {"type": "huggingface", "repository": "org/base", "revision": "b" * 40},
                    "verification_status": "PROVEN", "files": [item("config.json", b"config")],
                }
                for name in download.BASES
            }
            base["mage"]["files"][0]["path"] = "../escape"
            path.write_text(json.dumps({
                "schema": "abgroloop.models.lock.v1", "release_ready": True,
                "project_models": project, "base_dependencies": base,
            }), encoding="utf-8")
            with self.assertRaisesRegex(download.DownloadError, "unsafe path"):
                download.load_lock(path)

    def test_zenodo_extracts_only_locked_members_and_verifies_sha(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / ".downloads"
            cache.mkdir()
            archive = cache / "Model.zip"
            heavy = b"heavy checkpoint"
            light = b"light checkpoint"
            with zipfile.ZipFile(archive, "w") as zipped:
                zipped.writestr("Model_Zenodo/Heavy_roformer/pytorch_model.bin", heavy)
                zipped.writestr("Model_Zenodo/Light_roformer/pytorch_model.bin", light)
                zipped.writestr("unrelated/private.txt", "do not extract")
            entries = {}
            for name, side, payload in (
                ("palm-roformer-heavy", "Heavy", heavy),
                ("palm-roformer-light", "Light", light),
            ):
                entries[name] = {
                    "source": {
                        "type": "zenodo", "record_doi": "10.5281/zenodo.7794583",
                    },
                    "files": [item("pytorch_model.bin", payload)],
                }
            download.fetch_zenodo({"base_dependencies": entries}, root)
            self.assertEqual((root / "base/palm-roformer-heavy/pytorch_model.bin").read_bytes(), heavy)
            self.assertEqual((root / "base/palm-roformer-light/pytorch_model.bin").read_bytes(), light)
            self.assertFalse((root / "unrelated").exists())
            self.assertFalse(archive.exists())

    def test_zenodo_rejects_mismatched_member(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / ".downloads"
            cache.mkdir()
            archive = cache / "Model.zip"
            with zipfile.ZipFile(archive, "w") as zipped:
                zipped.writestr("Model_Zenodo/Heavy_roformer/config.json", b"wrong")
            sources = {
                side: {
                    "source": {
                        "type": "zenodo", "record_doi": "10.5281/zenodo.7794583",
                        "archive": "Model.zip", "source_subdirectory": f"Model_Zenodo/{label}_roformer",
                    },
                    "files": [item("config.json", b"right")],
                }
                for side, label in (("palm-roformer-heavy", "Heavy"), ("palm-roformer-light", "Light"))
            }
            with self.assertRaisesRegex(download.DownloadError, "differs from lock"):
                download.fetch_zenodo({"base_dependencies": sources}, root)
            self.assertFalse((root / "base/palm-roformer-heavy/config.json").exists())

    def test_reuses_only_matching_local_base_and_installs_exact_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_root = root / "previous"
            target_root = root / "new"
            payload = b"official bytes"
            source = source_root / "base/mage/config.json"
            source.parent.mkdir(parents=True)
            source.write_bytes(payload)
            lock = {"base_dependencies": {
                name: {"files": [item("config.json", payload)]}
                for name in download.BASES
            }}
            target_root.mkdir()
            download.reuse_local_bases(lock, target_root, source_root)
            target = target_root / "base/mage/config.json"
            self.assertEqual(target.read_bytes(), payload)
            lock_file = root / "AbGROLoop-models.lock.json"
            lock_file.write_bytes(b'{"release_ready":true}\n')
            download.place_lock(lock_file, target_root)
            self.assertEqual(
                (target_root / "metadata/AbGROLoop-models.lock.json").read_bytes(),
                lock_file.read_bytes(),
            )
            source.write_bytes(b"changed bytes")
            target.unlink()
            with self.assertRaisesRegex(download.DownloadError, "differs from the model lock"):
                download.reuse_local_bases(lock, target_root, source_root)


if __name__ == "__main__":
    unittest.main()
