import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from build_delivery import archive, copy_tree, verify_manifest, write_manifest


class DeliveryTests(unittest.TestCase):
    def test_copy_and_archive_exclude_generated_environment_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            source.mkdir()
            (source / "main.py").write_text("print('ok')\n", encoding="utf-8")
            for name in (".venv", "__pycache__", "package.egg-info"):
                folder = source / name
                folder.mkdir()
                (folder / "generated.txt").write_text("generated", encoding="utf-8")
            target = root / "package"
            copy_tree(source, target)
            self.assertEqual([p.name for p in target.iterdir()], ["main.py"])
            write_manifest(target)
            self.assertEqual(verify_manifest(target), 1)
            zipped = root / "package.zip"
            archive(target, zipped, "project")
            with zipfile.ZipFile(zipped) as z:
                self.assertIsNone(z.testzip())
                self.assertIn("project/main.py", z.namelist())

    def test_manifest_detects_modified_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            file = root / "source.py"
            file.write_text("x = 1\n", encoding="utf-8")
            write_manifest(root)
            self.assertEqual(verify_manifest(root), 1)
            manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["version"], "1.0.0")
            file.write_text("x = 2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_manifest(root)


if __name__ == "__main__":
    unittest.main()
