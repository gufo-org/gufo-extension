"""Small source-digest, api_version and benchmarks contracts; no network or
extension builds. testdata/benchmarks holds copies of gufo's benchmark
schemas and a trimmed model-bench benchmarks.json (Inkling 2 Mini)."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from registry import (api_version_error, benchmarks_errors, benchmarks_path_error,
                      drafting_error, gufo_schemas, measured_revisions, model_fields_error,
                      parse_json, release_benchmarks_errors, schema_errors,
                      SchemaUnsupported, tree_digest)

TESTDATA = Path(__file__).resolve().parent / "testdata" / "benchmarks"
GUFO_RUN = "gufo-2026-11-26-1d61903a-single-ar"
LLAMA_RUN = "llama.cpp-2026-11-24-4c92c5bfb-single-ar"
HOST = "3fcf92f8dd18973504c217987816f8b05b87a86f30533006c31337b79a56978b"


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


def benchmarks():
    return json.loads((TESTDATA / "benchmarks.json").read_text())


class BenchmarksTest(unittest.TestCase):
    def setUp(self):
        self.schemas = gufo_schemas(TESTDATA)

    def errors(self, document, name="demo", version="0.2.0"):
        return benchmarks_errors(document, *self.schemas, name, version)

    def test_release_path(self):
        for path in ("benchmarks.json", "docs/models/demo/benchmarks.json", "a_b/c-1.json"):
            with self.subTest(path=path):
                self.assertIsNone(benchmarks_path_error(path))
        for path in (None, "", "benchmarks.yaml", "/benchmarks.json", "../benchmarks.json",
                     "docs/../benchmarks.json", "./benchmarks.json", "docs//b.json",
                     ".hidden/benchmarks.json", "docs\\benchmarks.json"):
            with self.subTest(path=path):
                self.assertIsNotNone(benchmarks_path_error(path))

    def test_accepts_the_fixture(self):
        self.assertEqual(self.errors(benchmarks()), [])
        self.assertEqual(measured_revisions(benchmarks()), ["1" * 40])

    def test_rejects_invalid_variants(self):
        def edit(change):
            document = benchmarks()
            change(document)
            return document

        named = lambda d, i: next(s for s in d["suites"] if s["id"] == i)
        gufo_run = lambda d: d["runs"][GUFO_RUN]
        suite = lambda d: d["suites"][0]
        cases = {
            "schema version": (lambda d: d.update(schema="gufo-benchmarks/2"), "must be"),
            "model sources": (lambda d: d["model"].update(sources=["src/**"]), "model.sources"),
            "category": (lambda d: d["model"].update(category="hologram"), "not a profile"),
            "host arch": (lambda d: d["hosts"][HOST].update(gpuArchitecture="gfx1150"),
                          "gfx1151"),
            "no extension": (lambda d: gufo_run(d).pop("extension"), "carries extension"),
            "extension name": (lambda d: gufo_run(d)["extension"].update(name="other"),
                               "extension.name"),
            "extension version": (lambda d: gufo_run(d)["extension"].update(version="0.1.0"),
                                  "extension.version"),
            "short revision": (lambda d: gufo_run(d)["extension"].update(revision="1111111"),
                               "40-character"),
            "date": (lambda d: gufo_run(d).update(date="2026-13-01"), "ISO date"),
            "run host": (lambda d: gufo_run(d).update(host="elsewhere"), "not in hosts"),
            "unknown metric": (lambda d: suite(d)["metrics"].append("bogo_s"), "metric 'bogo_s'"),
            "unknown axis": (lambda d: suite(d).update(axes=["furlongs"]), "parameter 'furlongs'"),
            "params": (lambda d: suite(d)["results"][0].update(params={}), "exactly the axes"),
            "duplicate": (lambda d: suite(d)["results"].append(suite(d)["results"][0]),
                          "duplicate result"),
            "missing value": (lambda d: suite(d)["results"][0]["metrics"].pop("decode_tok_s"),
                              "no value"),
            "unresolved run": (lambda d: suite(d)["results"][0].update(run="nope"),
                               "not in runs"),
            "run of other engine": (lambda d: suite(d)["results"][0].update(run=LLAMA_RUN),
                                    "another engine"),
            "todo with run": (lambda d: named(d, "loading")["results"][0].update(run=GUFO_RUN),
                              "must not match"),
            "compare": (lambda d: suite(d).update(compare="vllm"), "compare 'vllm'"),
            "required suite": (lambda d: d["suites"].remove(named(d, "loading")), "requires suite 'loading'"),
            "highlight": (lambda d: d["model"]["highlights"][0].update(suite="nope"),
                          "does not exist"),
            "infinite": (lambda d: suite(d)["results"][0]["metrics"]["decode_tok_s"]
                         .update(value=float("inf")), "non-finite"),
            "null without unsupported": (lambda d: suite(d)["results"][0]["metrics"]
                                         ["decode_tok_s"].update(value=None), "status"),
            "foreign metric": (lambda d: suite(d)["results"][0]["metrics"].update(
                load_ready_s={"value": 1.0}), "not a metric of the suite"),
            "highlight params": (lambda d: d["model"]["highlights"][0].update(params={"depth": 7}),
                                 "no result has params"),
            "highlight metric": (lambda d: d["model"]["highlights"][0].update(
                metric="load_ready_s"), "not a metric of the suite"),
            "fixed type": (lambda d: suite(d)["fixed"].update(prompt_tokens="2048"), "wrong type"),
            "axis also fixed": (lambda d: suite(d)["fixed"].update(depth=0), "both fixed"),
            "schema type": (lambda d: suite(d)["results"][0].update(status="done"), "one of"),
        }
        for label, (change, message) in cases.items():
            with self.subTest(label):
                errors = self.errors(edit(change))
                self.assertTrue(any(message in e for e in errors), errors)

    def test_per_variant_suites_meet_a_required_suite(self):
        document = benchmarks()
        loading = next(s for s in document["suites"] if s["id"] == "loading")
        loading.update(id="loading-default", variant="default")
        self.assertEqual(self.errors(document), [])
        loading.update(id="loading-other")
        self.assertTrue(any("requires suite 'loading'" in e for e in self.errors(document)))

    def test_strict_json(self):
        with self.assertRaises(ValueError):
            parse_json('{"value": NaN}')

    def test_unsupported_schema_keywords_fail_loudly(self):
        with self.assertRaises(SchemaUnsupported):
            schema_errors({}, {"unevaluatedProperties": False})
        with self.assertRaises(SchemaUnsupported):
            schema_errors({}, {"$ref": "https://example.com/other.json"})

    def test_schema_subset(self):
        schema = {"type": "object", "additionalProperties": False,
                  "properties": {"a": {"oneOf": [{"type": "integer"}, {"type": "string"}]},
                                 "b": {"type": "array", "prefixItems": [{"const": 1}],
                                       "items": {"type": "boolean"}}},
                  "if": {"required": ["a"]}, "then": {"required": ["b"]}}
        self.assertEqual(schema_errors({"a": 1, "b": [1, True]}, schema), [])
        self.assertEqual(schema_errors({}, schema), [])
        self.assertTrue(schema_errors({"a": 1}, schema))
        self.assertTrue(schema_errors({"a": 1.5, "b": [1]}, schema))
        self.assertTrue(schema_errors({"a": 1, "b": [True]}, schema))
        self.assertTrue(schema_errors({"a": 1, "b": [1, 0]}, schema))
        self.assertTrue(schema_errors({"a": 1, "b": [1], "c": 0}, schema))


def git(directory, *args):
    return subprocess.run(["git", "-C", str(directory), "-c", "user.name=t", "-c",
                           "user.email=t@example.com", "-c", "commit.gpgsign=false", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


class ReleaseBenchmarksTest(unittest.TestCase):
    """The release commit adds the file, so a run measures the commit before."""

    def release(self, directory, extra_change=None):
        source = Path(directory) / "source"
        source.mkdir()
        git(source, "init", "--quiet")
        (source / "module.cpp").write_text("int x;\n")
        git(source, "add", ".")
        git(source, "commit", "--quiet", "-m", "code")
        measured = git(source, "rev-parse", "HEAD")
        document = benchmarks()
        for run in document["runs"].values():
            if run["engine"] == "gufo":
                run["extension"]["revision"] = measured
        (source / "docs").mkdir()
        (source / "docs" / "benchmarks.json").write_text(json.dumps(document))
        (source / "BENCHMARKS.md").write_text("generated\n")
        if extra_change:
            (source / "module.cpp").write_text(extra_change)
        git(source, "add", ".")
        git(source, "commit", "--quiet", "-m", "benchmarks")
        revision = git(source, "rev-parse", "HEAD")
        tree = Path(directory) / "tree"
        subprocess.run(["git", "clone", "--quiet", str(source), str(tree)], check=True)
        entry = {"name": "demo", "source": source.as_uri()}
        release = {"version": "0.2.0", "revision": revision, "benchmarks": "docs/benchmarks.json"}
        return entry, release, tree

    def test_measured_parent_with_only_docs_changed(self):
        with tempfile.TemporaryDirectory() as directory:
            entry, release, tree = self.release(directory)
            self.assertEqual(release_benchmarks_errors(entry, release, tree,
                                                       gufo_schemas(TESTDATA)), [])

    def test_measured_parent_with_code_changed(self):
        with tempfile.TemporaryDirectory() as directory:
            entry, release, tree = self.release(directory, extra_change="int y;\n")
            errors = release_benchmarks_errors(entry, release, tree, gufo_schemas(TESTDATA))
            self.assertTrue(any("module.cpp" in e for e in errors), errors)

    def test_missing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            entry, release, tree = self.release(directory)
            release = {**release, "benchmarks": "missing.json"}
            errors = release_benchmarks_errors(entry, release, tree, gufo_schemas(TESTDATA))
            self.assertIn("not a regular file", errors[0])


if __name__ == "__main__":
    unittest.main()
