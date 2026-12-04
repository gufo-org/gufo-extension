"""Small source-digest contracts; no network or extension builds."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from registry import tree_digest


class TreeDigestTest(unittest.TestCase):
    def test_root_git_metadata_does_not_change_source_digest(self):
        content = b'{"name":"demo"}\n'
        expected = "sha256:" + hashlib.sha256(b"extension.json\0" + content).hexdigest()
        for metadata in ("absent", "directory", "worktree-file"):
            with self.subTest(metadata=metadata), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "extension.json").write_bytes(content)
                if metadata == "directory":
                    (root / ".git").mkdir()
                    (root / ".git" / "HEAD").write_text("checkout metadata\n")
                elif metadata == "worktree-file":
                    (root / ".git").write_text("gitdir: /example/repository/worktrees/demo\n")
                self.assertEqual(tree_digest(root), expected)

    def test_nested_git_name_remains_source_content(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "nested").mkdir()
            (root / "nested" / ".git").write_bytes(b"nested content")
            expected = "sha256:" + hashlib.sha256(b"nested/.git\0nested content").hexdigest()
            self.assertEqual(tree_digest(root), expected)


if __name__ == "__main__":
    unittest.main()
