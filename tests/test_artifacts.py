import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from abgroloop.artifacts import (
    ArtifactError,
    FilePin,
    load_release_lock,
    sha256_file,
    verify_file,
    verify_release_artifacts,
)


class ArtifactTests(unittest.TestCase):
    def test_file_pin_checks_size_and_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = b"abgroloop\n"
            (root / "model.pt").write_bytes(payload)
            pin = FilePin("model.pt", hashlib.sha256(payload).hexdigest(), len(payload))
            self.assertEqual(verify_file(root, pin), root / "model.pt")

    def test_file_and_parent_symlinks_are_rejected_before_hashing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "real").mkdir()
            payload = b"abgroloop\n"
            (root / "real" / "model.pt").write_bytes(payload)
            try:
                (root / "model-link.pt").symlink_to(root / "real" / "model.pt")
                (root / "directory-link").symlink_to(root / "real", target_is_directory=True)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"symlinks unavailable on this system: {exc}")
            digest = hashlib.sha256(payload).hexdigest()
            with mock.patch("abgroloop.artifacts.sha256_file", wraps=sha256_file) as hasher:
                for relative in ("model-link.pt", "directory-link/model.pt"):
                    with self.subTest(relative=relative):
                        with self.assertRaises(ArtifactError):
                            verify_file(root, FilePin(relative, digest, len(payload)))
                hasher.assert_not_called()

    def test_release_evidence_hashes_each_file_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "project"
            dependency = root / "dependency"
            project.mkdir()
            dependency.mkdir()
            payloads = ((project, b"project weight"), (dependency, b"base weight"))
            for folder, payload in payloads:
                (folder / "model.pt").write_bytes(payload)
            lock = {
                section: {
                    name: {
                        "files": [{
                            "path": "model.pt",
                            "sha256": hashlib.sha256(payload).hexdigest(),
                            "size": len(payload),
                        }]
                    }
                }
                for (section, name), (_, payload) in zip(
                    (("project_models", "selabgen"), ("base_dependencies", "mage")),
                    payloads,
                )
            }
            with mock.patch("abgroloop.artifacts.sha256_file", wraps=sha256_file) as hasher:
                evidence = verify_release_artifacts(
                    lock,
                    project_roots={"selabgen": project},
                    dependency_roots={"mage": dependency},
                )
            self.assertEqual(hasher.call_count, 2)
            self.assertEqual(
                evidence,
                {
                    "project_models.selabgen": {
                        "model.pt": hashlib.sha256(payloads[0][1]).hexdigest()
                    },
                    "base_dependencies.mage": {
                        "model.pt": hashlib.sha256(payloads[1][1]).hexdigest()
                    },
                },
            )

    def test_unready_lock_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lock.json"
            path.write_text(
                json.dumps(
                    {
                        "schema": "abgroloop.models.lock.v1",
                        "release_ready": False,
                        "project_models": {"selabgen": {}},
                        "base_dependencies": {"mage": {}},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ArtifactError):
                load_release_lock(path)


if __name__ == "__main__":
    unittest.main()
