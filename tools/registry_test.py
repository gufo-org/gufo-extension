"""Small source-digest and api_version contracts; no network or extension builds."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from registry import api_version_error, drafting_error, model_fields_error, tree_digest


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


class ApiVersionTest(unittest.TestCase):
    def test_accepts_a_floor_and_an_optional_upper_bound(self):
        for requirement in (">= 0.3.67", ">= 0.3.67, < 0.3.68", ">= 1.0.0, < 1.0.12"):
            with self.subTest(requirement=requirement):
                self.assertIsNone(api_version_error(requirement))

    def test_rejects_malformed_requirements(self):
        for requirement in (None, 3, "", "0.3.67", ">=0.3.67", ">= 0.3", ">= 0.3.07",
                            ">= 0.3.67,< 0.3.70", ">= 0.3.67, <= 0.3.70",
                            ">= 0.3.67, < 0.3.70, < 0.3.71", "< 0.3.70",
                            ">= 0.3.67 < 0.3.70", ">= 0.3.67, < 0.3.70 "):
            with self.subTest(requirement=requirement):
                self.assertIn("must read", api_version_error(requirement))

    def test_upper_bound_stays_in_the_series_above_the_floor(self):
        self.assertIn("same MAJOR.MINOR", api_version_error(">= 0.3.67, < 0.4.0"))
        self.assertIn("same MAJOR.MINOR", api_version_error(">= 0.3.67, < 1.3.70"))
        self.assertIn("above the floor", api_version_error(">= 0.3.67, < 0.3.67"))
        self.assertIn("above the floor", api_version_error(">= 0.3.67, < 0.3.10"))


MODEL = {"name": "demo", "base_model": "Gemma 4", "quantization": ["Q4_K_M"],
         "drafting": ["mtp"], "image_input": True}


class ModelFieldsTest(unittest.TestCase):
    def test_accepts_complete_fields(self):
        self.assertIsNone(model_fields_error(MODEL))
        self.assertIsNone(model_fields_error({**MODEL, "drafting": [], "variant_of": "qwen"}))
        self.assertIsNone(model_fields_error({**MODEL, "drafting": ["prompt-lookup"]}))
        # A community build named like the core extension it rebuilds.
        self.assertIsNone(model_fields_error({**MODEL, "name": "deepseek41flash", "variant_of": "deepseek41flash"}))

    def test_rejects_incomplete_fields(self):
        for change in ({"base_model": " "}, {"quantization": []}, {"quantization": ["Q8_0", "Q8_0"]},
                       {"drafting": ["MTP"]}, {"drafting": "mtp"}, {"image_input": "yes"},
                       {"variant_of": "demo"}, {"variant_of": "Not-A-Name"}):
            with self.subTest(change=change):
                self.assertIsNotNone(model_fields_error({**MODEL, **change}))

    def test_drafting_covers_the_manifest(self):
        manifest = {"providers": [{"speculative": ["mtp"]}, {"speculative": ["dflash2"]}]}
        self.assertIn("dflash2", drafting_error(MODEL, manifest))
        self.assertIsNone(drafting_error({**MODEL, "drafting": ["dflash2", "mtp"]}, manifest))
        self.assertIsNone(drafting_error(MODEL, {"providers": [{}]}))


if __name__ == "__main__":
    unittest.main()
