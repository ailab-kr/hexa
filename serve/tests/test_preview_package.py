"""Check release contents using placeholder binaries on either host platform."""
import hashlib
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from tools import package_release as release


class PreviewTests(unittest.TestCase):
    def test_formats(self):
        for platform in ("windows-x64", "linux-x64"):
            with self.subTest(platform=platform), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "CMakeLists.txt").write_text("project(basalt VERSION 1.2.3 LANGUAGES CXX)")
                for tree in release.TREES:
                    (root / tree).mkdir(parents=True, exist_ok=True)
                windows = platform.startswith("windows")
                bins = tuple("bin/" + b + (".exe" if windows else "") for b in release.EXECUTABLES)
                for name in release.FILES + release.TOOLS + bins + ("serve/tests/private.json",):
                    path = root / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"placeholder")
                argv = ["pack", "--root", directory, "--out", directory, "--name", "hexa",
                        "--platform", platform, "--tag", "v1.2.3-preview"]
                with patch.object(sys, "argv", argv):
                    self.assertEqual(release.main(), 0)
                prefix = f"hexa-v1.2.3-preview-{platform}"
                archive = root / (prefix + (".zip" if windows else ".tar.gz"))
                digest = hashlib.sha256(archive.read_bytes()).hexdigest()
                self.assertEqual((root / (archive.name + ".sha256")).read_text(), f"{digest}  {archive.name}\n")
                if windows:
                    with zipfile.ZipFile(archive) as z:
                        names = z.namelist()
                else:
                    with tarfile.open(archive) as t:
                        names = t.getnames()
                        self.assertEqual(t.getmember(prefix + "/bin/basalt").mode, 0o755)
                for name in ("README.ko.md", "tools/compare_exact_speed.py", "tools/evaluate_exact.py",
                             "tools/evaluate_load.py", "tools/evaluate_judge.py",
                             "tools/evaluate_replay.py", "tools/judge_validation.py", "tools/judge_audit.py", "serve/tests/test_semantic.py"):
                    self.assertIn(prefix + "/" + name, names)
                self.assertNotIn(prefix + "/serve/tests/private.json", names)
                self.assertEqual(len(set(names)), len(names))
