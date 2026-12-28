from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).parents[1] / "scripts" / "verify_abgroloop_base_dependencies.py"
SPEC = importlib.util.spec_from_file_location("verify_abgroloop_base_dependencies", SCRIPT)
assert SPEC and SPEC.loader
verify = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verify)


class BaseDependencyVerifierTests(unittest.TestCase):
    def _fixture(self, root: Path, unknown: str | None = None):
        dependencies = {}
        for name, subdir in verify.EXPECTED_SUBDIRECTORIES.items():
            path = root / subdir / "artifact.bin"
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = f"{name}\n".encode("ascii")
            path.write_bytes(payload)
            dependencies[name] = {
                "artifact_subdir": subdir,
                "verification_status": "UNKNOWN" if name == unknown else "PROVEN",
                "files": [
                    {
                        "path": "artifact.bin",
                        "bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                ],
            }
        return {
            "schema": verify.SCHEMA,
            "release_ready": False,
            "dependencies": dependencies,
        }

    def test_all_five_fixed_roots_and_hashes_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = verify.verify_dependencies(self._fixture(root), root, require_proven=True)
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["dependency_count"], 5)
            self.assertEqual(report["file_count"], 5)
            self.assertFalse(report["network_accessed"])
            self.assertFalse(report["files_modified"])

    def test_unknown_cannot_pass_require_proven(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lock = self._fixture(root, unknown="mage")
            relaxed = verify.verify_dependencies(lock, root, require_proven=False)
            self.assertEqual(
                relaxed["dependencies"]["mage"]["verification_status"], "UNKNOWN"
            )
            with self.assertRaisesRegex(verify.VerificationError, "remains UNKNOWN"):
                verify.verify_dependencies(lock, root, require_proven=True)

    def test_changed_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lock = self._fixture(root)
            (root / "base" / "progen2" / "artifact.bin").write_bytes(b"changed")
            with self.assertRaisesRegex(verify.VerificationError, "size differs"):
                verify.verify_dependencies(lock, root)

    def test_path_escape_and_wrong_fixed_directory_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lock = self._fixture(root)
            lock["dependencies"]["mage"]["files"][0]["path"] = "../artifact.bin"
            with self.assertRaisesRegex(verify.VerificationError, "unsafe relative path"):
                verify.verify_dependencies(lock, root)
            lock = self._fixture(root)
            lock["dependencies"]["mage"]["artifact_subdir"] = "base/other"
            with self.assertRaisesRegex(verify.VerificationError, "must be exactly"):
                verify.verify_dependencies(lock, root)

    def test_symlinked_file_is_rejected_when_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lock = self._fixture(root)
            target = root / "plain.bin"
            target.write_bytes(b"mage\n")
            link = root / "base" / "mage" / "artifact.bin"
            link.unlink()
            try:
                link.symlink_to(target)
            except OSError:
                self.skipTest("this host does not permit unprivileged symbolic links")
            with self.assertRaisesRegex(verify.VerificationError, "symbolic links"):
                verify.verify_dependencies(lock, root)


if __name__ == "__main__":
    unittest.main()
