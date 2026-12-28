import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from abgroloop.artifacts import ArtifactError, FilePin, load_release_lock, verify_file


class ArtifactTests(unittest.TestCase):
    def test_file_pin_checks_size_and_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = b"abgroloop\n"
            (root / "model.pt").write_bytes(payload)
            pin = FilePin("model.pt", hashlib.sha256(payload).hexdigest(), len(payload))
            self.assertEqual(verify_file(root, pin), root / "model.pt")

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
