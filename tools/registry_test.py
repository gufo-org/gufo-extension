"""Small source-digest, api_version and benchmarks contracts; no network or
extension builds. testdata/gufo is a minimal gufo tree (the benchmark
validator and metric registry); GUFO_DIR=<gufo checkout> also checks that it
matches that checkout. testdata/benchmarks holds a trimmed model-bench
benchmarks.json (Inkling 2 Mini)."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from unittest import mock

import registry
from registry import (GUFO_FILES, api_version_error, benchmarks_errors, benchmarks_path_error,
                      classes_error, drafting_error, fetch, gufo_benchmarks, measured_revisions, model_fields_error,
                      parse_json, release_benchmarks_errors, releases_at, tree_digest)

TESTDATA = Path(__file__).resolve().parent / "testdata"
GUFO_TREE = TESTDATA / "gufo"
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

    def test_labs_are_distinct_names(self):
        self.assertIsNone(model_fields_error({**MODEL, "labs": ["Qwen", "Google"]}))
        for labs in ([], [""], ["Qwen", "Qwen"], "Qwen"):
            with self.subTest(labs=labs):
                self.assertIn("labs", model_fields_error({**MODEL, "labs": labs}))

    def test_classes_are_known_classes(self):
        self.assertIsNone(model_fields_error({**MODEL, "classes": {"demo-7b": "small"}}))
        for classes in ({}, {"demo-7b": "tiny"}, {"": "small"}, ["small"]):
            with self.subTest(classes=classes):
                self.assertIn("classes", model_fields_error({**MODEL, "classes": classes}))

    def test_classes_cover_the_manifest(self):
        manifest = {"models": [{"id": "demo-7b", "provider": "text"}, {"id": "demo-asr", "provider": "asr"}],
                    "providers": [{"id": "text", "model_ids": ["Demo-7B", "demo-7b"]},
                                  {"id": "asr", "model_ids": ["demo-asr"]}]}
        both = {"demo-7b": "small", "demo-asr": "companion"}
        self.assertIsNone(classes_error({**MODEL, "classes": both}, manifest))
        self.assertIn("missing", classes_error(MODEL, manifest))
        self.assertIn("demo-asr", classes_error({**MODEL, "classes": {"demo-7b": "small"}}, manifest))
        self.assertIn("other", classes_error({**MODEL, "classes": {**both, "other": "small"}}, manifest))
        # Without models, every provider's model_ids is a model.
        ids = {"providers": [{"id": "text", "model_ids": ["Demo-7B", "demo-7b"]}]}
        self.assertIsNone(classes_error({**MODEL, "classes": {"Demo-7B": "small", "demo-7b": "small"}}, ids))
        self.assertIn("demo-7b", classes_error({**MODEL, "classes": {"Demo-7B": "small"}}, ids))


def benchmarks():
    return json.loads((TESTDATA / "benchmarks" / "benchmarks.json").read_text())


@unittest.skipUnless(os.environ.get("GUFO_DIR"), "set GUFO_DIR to a gufo checkout")
class GufoCopyTest(unittest.TestCase):
    def test_testdata_matches_gufo(self):
        for name in GUFO_FILES:
            with self.subTest(name=name):
                self.assertEqual((GUFO_TREE / name).read_bytes(),
                                 (Path(os.environ["GUFO_DIR"]) / name).read_bytes(),
                                 f"refresh tools/testdata/gufo/{name}")


class BenchmarksTest(unittest.TestCase):
    def setUp(self):
        self.gufo = gufo_benchmarks(GUFO_TREE)

    def errors(self, document, name="demo", version="0.2.0"):
        return benchmarks_errors(document, self.gufo, name, version)

    def test_release_path(self):
        for path in ("benchmarks.json", "docs/models/demo/benchmarks.json", "a_b/c-1.json"):
            with self.subTest(path=path):
                self.assertIsNone(benchmarks_path_error(path))
        self.assertIsNone(benchmarks_path_error(["docs/a.json", "docs/b/benchmarks.json"]))
        for paths in ([], ["a.json", "a.json"], ["a.json", 3], ["a.json", "../b.json"]):
            with self.subTest(paths=paths):
                self.assertIsNotNone(benchmarks_path_error(paths))
        for path in (None, "", "benchmarks.yaml", "/benchmarks.json", "../benchmarks.json",
                     "docs/../benchmarks.json", "./benchmarks.json", "docs//b.json",
                     ".hidden/benchmarks.json", "docs\\benchmarks.json"):
            with self.subTest(path=path):
                self.assertIsNotNone(benchmarks_path_error(path))

    def test_gufo_ref_stays_in_gufo(self):
        for ref in ("main/../../../other/repo/main", "a..b", "main//x", "/main", "-x", ""):
            with self.subTest(ref=ref), self.assertRaises(SystemExit):
                gufo_benchmarks(ref=ref)

    def test_accepts_the_fixture(self):
        self.assertEqual(self.errors(benchmarks()), [])
        self.assertEqual(measured_revisions(benchmarks()), ["1" * 40])

    def test_registry_rules(self):
        subject_run = lambda d: d["runs"][GUFO_RUN]

        def rename_subject(d):
            # The subject is whatever engine has role subject, not the id "gufo".
            d["engines"]["mine"] = d["engines"].pop("gufo")
            for run in d["runs"].values():
                if run["engine"] == "gufo":
                    run["engine"] = "mine"
                    run.pop("extension")
            for suite in d["suites"]:
                for result in suite["results"]:
                    if result["engine"] == "gufo":
                        result["engine"] = "mine"

        def only_reference(d):
            for suite in d["suites"]:
                suite["results"] = [r for r in suite["results"] if r["engine"] != "gufo"]
            d["model"].pop("highlights")
            for run_id in [k for k, run in d["runs"].items() if run["engine"] == "gufo"]:
                d["runs"].pop(run_id)

        def cross_platform(d):
            # A second host on another platform measures llama.cpp only.
            other = {**d["hosts"][HOST], "cpuModel": "AMD RYZEN AI MAX+ 495", "platform": "Gorgon Halo",
                     "gpuName": "AMD Radeon 8065S Graphics"}
            d["hosts"]["other"] = other
            d["runs"][LLAMA_RUN]["host"] = "other"

        cases = {
            "model sources": (lambda d: d["model"].update(sources=["src/**"]), "model.sources"),
            "host arch": (lambda d: d["hosts"][HOST].update(gpuArchitecture="gfx1150"), "gfx1151"),
            "no extension": (lambda d: subject_run(d).pop("extension"), "carries extension"),
            "extension name": (lambda d: subject_run(d)["extension"].update(name="other"),
                               "extension.name"),
            "extension version": (lambda d: subject_run(d)["extension"].update(version="0.1.0"),
                                  "extension.version"),
            "short revision": (lambda d: subject_run(d)["extension"].update(revision="1111111"),
                               "40-character"),
            "renamed subject": (rename_subject, "carries extension"),
            "two subjects": (lambda d: d["engines"]["llama.cpp"].update(role="subject"),
                             "exactly one engine"),
            "no subject": (lambda d: d["engines"]["gufo"].update(role="reference"),
                           "exactly one engine"),
            "no host platform": (lambda d: d["hosts"][HOST].pop("platform"), "platform None"),
            "unknown platform": (lambda d: d["hosts"][HOST].update(platform="Pentium"),
                                 "platform 'Pentium'"),
            "model platform": (lambda d: d["model"].update(platform="Pentium"), "model.platform"),
            "reference only": (only_reference, "no measured result"),
            # gufo's own rules come from its validator.
            "gufo rule": (lambda d: d["suites"][0]["results"][0].update(run="nope"), "run"),
            "platform mismatch": (lambda d: d["hosts"][HOST].update(platform="Gorgon Halo"),
                                  "but the fingerprint is"),
            "cross-platform compare": (cross_platform, "compare within one platform"),
        }
        for label, (change, message) in cases.items():
            with self.subTest(label):
                document = benchmarks()
                change(document)
                errors = self.errors(document)
                self.assertTrue(any(message in e for e in errors), errors)

    def test_inline_evidence_is_accepted(self):
        # gufo keeps evidence out of its own tree and model-bench never
        # publishes it; with require_sources=False the validator still
        # accepts it inline, and the registry reads only the benchmarks file.
        document = benchmarks()
        document["runs"][GUFO_RUN]["evidence"] = {"samples": [1, 2]}
        document["suites"][0]["results"][0]["evidence"] = {"rows": [{"prefill": 1.0}]}
        self.assertEqual(self.errors(document), [])

    def test_hostile_input_is_an_error_not_a_crash(self):
        with self.assertRaises(ValueError):
            parse_json('{"value": NaN}')
        with self.assertRaises(ValueError):
            parse_json("[" * 100000 + "]" * 100000)
        self.assertTrue(self.errors([]))
        self.assertTrue(self.errors({"schema": "gufo-benchmarks/1", "model": 3, "hosts": [],
                                     "engines": None, "runs": "x", "suites": {}}))


def git(directory, *args):
    return subprocess.run(["git", "-C", str(directory), "-c", "user.name=t", "-c",
                           "user.email=t@example.com", "-c", "commit.gpgsign=false", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def commit(repository, message):
    git(repository, "add", "-A")
    git(repository, "commit", "--quiet", "-m", message)
    return git(repository, "rev-parse", "HEAD")


class ReleaseBenchmarksTest(unittest.TestCase):
    """The release commit adds the file, so a run measures the commit before."""

    def release(self, directory, change=None, benchmarks_path="docs/benchmarks.json"):
        source = Path(directory) / "source"
        source.mkdir()
        git(source, "init", "--quiet")
        (source / "module.cpp").write_text("int x;\n")
        (source / "README.md").write_text("readme\n")
        measured = commit(source, "code")
        document = benchmarks()
        for run in document["runs"].values():
            if run["engine"] == "gufo":
                run["extension"]["revision"] = measured
        target = source / benchmarks_path
        target.parent.mkdir(parents=True, exist_ok=True)
        if change:
            change(source)
        target.write_text(json.dumps(document))
        (source / "BENCHMARKS.md").write_text("generated\n")
        revision = commit(source, "benchmarks")
        tree = Path(directory) / "tree"
        subprocess.run(["git", "clone", "--quiet", str(source), str(tree)], check=True)
        entry = {"name": "demo", "source": source.as_uri()}
        release = {"version": "0.2.0", "revision": revision, "benchmarks": benchmarks_path}
        return entry, release, tree

    def errors(self, *args, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            entry, release, tree = self.release(directory, *args, **kwargs)
            return release_benchmarks_errors(entry, release, tree, gufo_benchmarks(GUFO_TREE))

    def test_measured_parent_with_only_docs_changed(self):
        self.assertEqual(self.errors(change=lambda s: (s / "README.md").write_text("new\n")), [])

    def test_code_changes_fail(self):
        def edit(source):
            (source / "module.cpp").write_text("int y;\n")

        def rename_to_markdown(source):
            (source / "module.cpp").rename(source / "notes.md")

        def rename_to_benchmarks(source):
            (source / "module.cpp").rename(source / "docs" / "benchmarks.json")

        def markdown_link(source):
            (source / "README.md").unlink()
            (source / "README.md").symlink_to("module.cpp")

        for change in (edit, rename_to_markdown, rename_to_benchmarks, markdown_link):
            with self.subTest(change.__name__):
                errors = self.errors(change=change)
                self.assertTrue(any("differs from the release" in e for e in errors), errors)

    def test_file_must_be_a_regular_blob(self):
        with tempfile.TemporaryDirectory() as directory:
            entry, release, tree = self.release(directory)
            gufo = gufo_benchmarks(GUFO_TREE)
            for path in ("missing.json", "docs"):
                with self.subTest(path=path):
                    errors = release_benchmarks_errors(entry, {**release, "benchmarks": path},
                                                       tree, gufo)
                    self.assertIn("not a regular file", errors[0])

        with tempfile.TemporaryDirectory() as directory:
            entry, release, tree = self.release(directory, benchmarks_path="docs/other.json")
            (Path(directory) / "source" / "docs" / "link.json").symlink_to("other.json")
            revision = commit(Path(directory) / "source", "link")
            git(tree, "fetch", "--quiet", "origin")
            errors = release_benchmarks_errors(
                entry, {**release, "revision": revision, "benchmarks": "docs/link.json"},
                tree, gufo_benchmarks(GUFO_TREE))
            self.assertIn("not a regular file", errors[0])

    def test_oversized_and_non_utf8_files(self):
        for content, message in ((b" " * (8 << 20) + b"{}", "byte limit"),
                                 (b'{"a": "\xff"}', "utf-8")):
            with self.subTest(message), tempfile.TemporaryDirectory() as directory:
                entry, release, tree = self.release(directory)
                source = Path(directory) / "source"
                (source / "docs" / "benchmarks.json").write_bytes(content)
                revision = commit(source, "replace")
                git(tree, "fetch", "--quiet", "origin")
                errors = release_benchmarks_errors(entry, {**release, "revision": revision},
                                                   tree, gufo_benchmarks(GUFO_TREE))
                self.assertIn(message, errors[0])


class ReleaseBenchmarkListTest(unittest.TestCase):
    """A release lists one file per model; runs may come from an earlier
    release whose code is the same."""

    def release(self, directory, change=None, version="0.1.0", model_ids=("demo-a", "demo-b"), samples=None,
                carried=None, listed="0.1.0", listed_change=None, notes=None):
        source = Path(directory) / "source"
        source.mkdir()
        git(source, "init", "--quiet")
        (source / "module.cpp").write_text("int x;\n")
        (source / "extension.json").write_text(json.dumps({"name": "demo", "version": "0.1.0"}))
        measured = published = commit(source, "code")
        if listed_change:
            listed_change(source)
            published = commit(source, "listed")
        (source / "extension.json").write_text(json.dumps({"name": "demo", "version": "0.2.0"}))
        if change:
            change(source)
        paths = []
        for index, model in enumerate(model_ids):
            document = benchmarks()
            document["model"]["id"] = model
            for run in document["runs"].values():
                if run["engine"] == "gufo":
                    run["extension"].update(revision=measured, version=version)
            path = f"docs/m{index}/benchmarks.json"
            (source / path).parent.mkdir(parents=True, exist_ok=True)
            (source / path).write_text(json.dumps(document))
            (source / f"docs/m{index}/artifacts").mkdir(exist_ok=True)
            (source / f"docs/m{index}/artifacts/bench.json").write_text("{}")
            (source / f"docs/m{index}/samples").mkdir()
            (source / f"docs/m{index}/samples/clip.opus").write_bytes(b"OggS")
            (source / f"docs/m{index}/samples/samples.json").write_text(json.dumps(
                {"schema": "gufo-benchmark-samples/1",
                 "samples": [{"id": "clip", "kind": "speech", "title": "Clip", "audio": "clip.opus"}]}))
            if samples:
                samples(source / f"docs/m{index}/samples")
            paths.append(path)
        revision = commit(source, "benchmarks")
        tree = Path(directory) / "tree"
        subprocess.run(["git", "clone", "--quiet", str(source), str(tree)], check=True)
        entry = {"name": "demo", "source": source.as_uri(),
                 "releases": [{"version": "0.2.0"}, {"version": listed, "revision": published}]}
        release = {"version": "0.2.0", "revision": revision, "benchmarks": paths}
        if carried:
            release.update(version="0.1.1", benchmarks_carried_over=carried)
        return release_benchmarks_errors(entry, release, tree, gufo_benchmarks(GUFO_TREE), notes)

    def errors(self, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            return self.release(directory, **kwargs)

    def ruled_out(self, errors, text):
        self.assertTrue(errors and all(text in e for e in errors), errors)

    def test_earlier_release_of_the_same_code(self):
        self.assertEqual(self.errors(), [])
        self.assertEqual(self.errors(version="0.2.0"), [])

    def test_unknown_or_later_version(self):
        for version in ("0.0.9", "0.3.0"):
            with self.subTest(version):
                self.assertTrue(any("neither the release" in e for e in self.errors(version=version)))

    def test_manifest_change_beyond_version(self):
        def options(source):
            (source / "extension.json").write_text(
                json.dumps({"name": "demo", "version": "0.2.0", "options": []}))
        self.ruled_out(self.errors(change=options), "differs from the release in extension.json")

    def test_code_beside_the_files(self):
        def code(source):
            (source / "docs" / "m0").mkdir(parents=True)
            (source / "docs" / "m0" / "build.cmake").write_text("x")
        self.ruled_out(self.errors(change=code), "docs/m0/build.cmake")

    @staticmethod
    def fix(source):
        (source / "module.cpp").write_text("int y;\n")

    def test_carried_over_numbers(self):
        notes = []
        self.assertEqual(self.errors(change=self.fix, carried="only a check", notes=notes), [])
        self.assertEqual(len(notes), 2, notes)
        self.assertIn("carried over from 0.1.0; changed since: module.cpp", notes[0])

    def test_carried_over_numbers_need_an_earlier_patch_release(self):
        self.ruled_out(self.errors(change=self.fix), "give the reason in benchmarks_carried_over")
        self.ruled_out(self.errors(change=self.fix, carried="x", version="0.1.1"),
                       "only runs of an earlier listed release")
        self.ruled_out(self.errors(change=self.fix, carried="x", version="0.0.9", listed="0.0.9"),
                       "same MAJOR.MINOR")

    def test_carried_over_numbers_measured_the_named_release(self):
        def other(source):
            (source / "module.cpp").write_text("int z;\n")
        self.ruled_out(self.errors(change=self.fix, carried="x", listed_change=other),
                       "is not the code of release 0.1.0")

    def test_carried_over_reason_without_need(self):
        self.ruled_out(self.errors(carried="x"), "leave the field out")

    def test_carried_over_numbers_keep_their_examples(self):
        def media(source):
            target = source / "docs/m0/artifacts/examples/badge.png"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"x")
        errors = self.errors(change=media, carried="x")
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("measure the model again", errors[0])

    def test_example_media_beside_the_files(self):
        def media(name):
            def change(source):
                target = source / "docs/m0/artifacts/examples" / name
                target.parent.mkdir(parents=True)
                target.write_bytes(b"x")
            return change
        # Adding one to m0 keeps m1's numbers, but m0 itself must be measured with it.
        errors = self.errors(change=media("badge.png"))
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("docs/m0/benchmarks.json: measured revision", errors[0])
        self.assertIn("examples/badge.png", errors[0])
        self.ruled_out(self.errors(change=media("build.cmake")), "examples/build.cmake")

    def test_samples_are_checked(self):
        def link(folder):
            (folder / "clip.opus").unlink()
            (folder / "clip.opus").symlink_to("samples.json")

        def nested(folder):
            (folder / "more").mkdir()
            (folder / "more/clip.opus").write_bytes(b"x")

        def edited_run(folder):
            manifest = json.loads((folder / "samples.json").read_text())
            manifest["samples"].append({
                "id": "refund", "kind": "decision", "set": "standard", "title": "Refund?", "input": "Pay me back.",
                "questions": {"refund": {"type": "noul"}}, "answers": {"refund": {"noul": 0.9}}, "run": "other"})
            (folder / "samples.json").write_text(json.dumps(manifest))

        for change, text in (
                (lambda f: (f / "stray.txt").write_text("x"), "files no sample names: stray.txt"),
                (lambda f: (f / "clip.opus").unlink(), "samples/clip.opus does not exist"),
                (lambda f: (f / "clip.opus").write_bytes(b"x" * (5 << 20)), "over the 4 MiB budget"),
                (lambda f: (f / "samples.json").write_text("[1"), "not JSON"),
                (lambda f: (f / "samples.json").write_text(
                    '{"schema": "gufo-benchmark-samples/1", "samples": [{"kind": []}]}'), "cannot be checked"),
                (edited_run, "is no run of benchmarks.json"),
                (lambda f: [(f / f"{i}.opus").write_bytes(b"") for i in range(100)], "above the limit of 100"),
                (link, "not a regular file"), (nested, "only files directly in samples/")):
            with self.subTest(text):
                errors = self.errors(samples=change)
                self.assertTrue(any(text in e for e in errors), errors)

    def test_one_file_per_model(self):
        errors = self.errors(model_ids=("demo", "demo"))
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("also the model of docs/m0/benchmarks.json", errors[0])


class EntryFieldsTest(unittest.TestCase):
    def problems(self, **fields):
        path = registry.ENTRIES / "lfm3.json"
        entry = registry.load(path)
        for key, value in fields.items():
            entry["releases"][0].pop(key, None)
            if value is not None:
                entry["releases"][0][key] = value
        errors = []
        registry.validate(path, entry, errors, [])
        return errors

    def test_carried_over_reason(self):
        self.assertEqual(self.problems(benchmarks_carried_over="only a check"), [])
        for reason in ("", " ", True, {"from": "0.9.0"}):
            with self.subTest(reason=reason):
                self.assertIn("must say why", self.problems(benchmarks_carried_over=reason)[0])
        self.assertIn("needs benchmarks",
                      self.problems(benchmarks_carried_over="x", benchmarks=None)[0])


class EncodingTest(unittest.TestCase):
    def test_index_is_utf8_whatever_the_locale(self):
        # Windows defaults to a legacy code page; the C locale without UTF-8 mode is as strict.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tools").mkdir()
            (root / "extensions").mkdir()
            shutil.copy(registry.__file__, root / "tools/registry.py")
            entry = registry.load(registry.ENTRIES / "lfm3.json")
            entry["description"] = "Größe \u2014 \u6a21\u578b"
            (root / "extensions/lfm3.json").write_bytes(
                json.dumps(entry, ensure_ascii=False).encode("utf-8"))
            environment = {**os.environ, "LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
            for command in ("index", "check", "crlf", "check"):
                if command == "crlf":  # as Git may check it out on Windows
                    unix = (root / "index.json").read_bytes()
                    (root / "index.json").write_bytes(unix.replace(b"\n", b"\r\n"))
                    continue
                done = subprocess.run([sys.executable, "-B", str(root / "tools/registry.py"), command],
                                      env=environment, capture_output=True)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertNotIn(b"\r", unix)
            self.assertEqual(json.loads(unix.decode("utf-8"))["extensions"]["lfm3"]["description"],
                             entry["description"])


class FetchTest(unittest.TestCase):
    def test_fetch_starts_no_git_maintenance(self):
        """Since git 2.47 a fetch starts auto maintenance in the background; git 2.56
        repacked the temporary clone while verify removed it ("Directory not empty")."""
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            source.mkdir()
            git(source, "init", "--quiet")
            (source / "extension.json").write_text("{}\n")
            revision = commit(source, "release")
            trace = Path(directory) / "trace.json"
            with mock.patch.dict(os.environ, {"GIT_TRACE2_EVENT": str(trace)}):
                fetch(source.as_uri(), revision, Path(directory) / "clone")
            started = [json.loads(line).get("argv", []) for line in trace.read_text().splitlines()
                       if json.loads(line).get("event") == "child_start"]
            self.assertTrue(started)
            self.assertFalse([argv for argv in started if "maintenance" in argv or "gc" in argv])


class ReleasesAtTest(unittest.TestCase):
    def test_reads_releases_of_a_registry_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            git(root, "init", "--quiet")
            (root / "extensions").mkdir()
            releases = [{"version": "0.1.0", "benchmarks": "b.json"}]
            (root / "extensions" / "demo.json").write_text(json.dumps({"releases": releases}))
            (root / "extensions" / "odd.json").write_text("[]")
            base = commit(root, "base")
            self.assertEqual(releases_at(base, "demo", root), releases)
            self.assertEqual(releases_at(base, "absent", root), [])
            self.assertEqual(releases_at(base, "odd", root), [])
            self.assertEqual(releases_at("0" * 40, "demo", root), [])


if __name__ == "__main__":
    unittest.main()
