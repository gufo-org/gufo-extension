#!/usr/bin/env python3
"""Maintain the Gufo extension registry. Python standard library and Git only.

  registry.py check              validate every entry and the generated index
  registry.py index              regenerate index.json from extensions/
  registry.py verify NAME [VER]  fetch a release and compare it with its entry,
                                 including its benchmarks files
  registry.py digest DIR         print the source digest gufo computes for DIR
  registry.py benchmarks FILE NAME VERSION
                                 validate a benchmarks.json before releasing it

verify and benchmarks validate with gufo's own tools/gufo/benchmarks/core.py,
samples.py beside it and schemas/benchmark-metrics.json, downloaded from gufo main (--gufo-ref REF
for another ref), or read from a gufo checkout with --gufo-dir DIR. verify
--base REV checks only releases added or changed since registry commit REV,
which must publish benchmarks; merged files were checked against the format
of their day.
"""
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import types
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
ENTRIES = ROOT / "extensions"
INDEX = ROOT / "index.json"
SCHEMA = 1

NAME = re.compile(r"^[a-z][a-z0-9_]*$")
VERSION = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
REVISION = re.compile(r"^[0-9a-f]{40}$")
DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
PART = r"(0|[1-9][0-9]*)"
TRIPLE = rf"{PART}\.{PART}\.{PART}"
API = re.compile(rf"^>= {TRIPLE}(?:, < {TRIPLE})?$")
HANDLE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
SOURCE = re.compile(r"^https://[^\s@]+$")
PLATFORMS = {"linux", "windows"}
FIELDS = {"schema", "name", "description", "homepage", "license", "maintainers",
          "source", "base_model", "quantization", "drafting", "image_input", "releases"}
OPTIONAL_FIELDS = {"variant_of", "classes", "labs"}
# Model classes, as gufo's benchmark registry (schemas/benchmark-metrics.json)
# and the homepage's model tree group models.
CLASSES = {"frontier", "large-moe", "medium-dense", "medium-moe", "small",
           "companion", "studio"}
# Core extensions, from gufo's extensions.lock: valid variant_of targets.
CORE = {"deepseek41flash", "embedding_gemma2", "inkling2", "loom", "minimax_h3",
        "qwen", "qwen3_asr", "qwen3_reranker", "qwen3_tts", "qwen38_flash_next",
        "qwen4_35b_a3b", "qwen_image_21"}
# Speculative decoding methods: the provider ids gufo's --speculative accepts,
# plus prompt-lookup, which needs no draft model.
DRAFTING = re.compile(r"^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$")
RELEASE_FIELDS = {"version", "revision", "digest", "api_version", "platforms",
                  "notes", "benchmarks", "benchmarks_carried_over"}
OPTIONAL_RELEASE_FIELDS = {"notes", "benchmarks", "benchmarks_carried_over"}
# Self-reported benchmarks: a gufo benchmarks.json in the release tree,
# validated by gufo's own validator and metric registry.
GUFO_RAW = "https://raw.githubusercontent.com/gufo-org/gufo/{ref}/"
# A Git ref name: no ".." or "//", which raw.githubusercontent.com resolves
# as path steps, to a file of another repository.
GUFO_REF = re.compile(r"^(?!.*\.\.)(?!.*//)[A-Za-z0-9][A-Za-z0-9._/-]*$")
GUFO_FILES = ("tools/gufo/benchmarks/core.py", "tools/gufo/benchmarks/samples.py",
              "schemas/benchmark-metrics.json")
BENCHMARK_SEGMENT = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*$")
BENCHMARK_MAX_BYTES = 8 << 20
SAMPLES_MAX_FILES = 100
# The files a decision example sends, committed before the run.
EXAMPLE_MEDIA = (".jpg", ".jpeg", ".png", ".webp", ".wav")
# gufo's benchmarks cover gfx1151 only for now.
BENCHMARK_ARCHITECTURES = {"gfx1151"}
GIT = ["git", "-c", "maintenance.auto=false", "-c", "advice.detachedHead=false", "-c", "core.autocrlf=false"]


def tree_digest(root: Path) -> str:
    """The digest `gufo extension install` records: SHA-256 over every regular
    file below `root` outside .git, in path-component order, each as its
    relative POSIX path, a NUL byte, then its contents."""
    files = []
    for directory, subdirectories, names in os.walk(root):
        subdirectories[:] = [d for d in subdirectories
                             if not (Path(directory) == root and d == ".git")]
        for name in names:
            if Path(directory) == root and name == ".git":
                continue
            path = Path(directory) / name
            if path.is_file():
                files.append(path.relative_to(root))
    hasher = hashlib.sha256()
    for relative in sorted(files, key=lambda p: p.parts):
        hasher.update(relative.as_posix().encode() + b"\0")
        hasher.update((root / relative).read_bytes())
    return "sha256:" + hasher.hexdigest()


def version_key(version):
    return tuple(int(part) for part in version.split("."))


def api_version_error(requirement):
    """Why `requirement` is not a valid api_version, or None. It reads
    '>= MAJOR.MINOR.REVISION', optionally followed by ', < MAJOR.MINOR.REVISION':
    an exclusive upper bound in the same MAJOR.MINOR series, above the floor."""
    match = API.match(requirement) if isinstance(requirement, str) else None
    if not match:
        return ("api_version must read '>= MAJOR.MINOR.REVISION' or "
                "'>= MAJOR.MINOR.REVISION, < MAJOR.MINOR.REVISION'")
    if match.group(4) is None:
        return None
    floor = tuple(int(part) for part in match.group(1, 2, 3))
    ceiling = tuple(int(part) for part in match.group(4, 5, 6))
    if ceiling[:2] != floor[:2]:
        return "api_version upper bound must be in the same MAJOR.MINOR series as the floor"
    if ceiling[2] <= floor[2]:
        return "api_version upper bound must be above the floor"
    return None


def load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"{path}: invalid JSON: {error}")


def model_fields_error(entry):
    """What the catalogue needs to group and compare builds of one model."""
    if not isinstance(entry["base_model"], str) or not entry["base_model"].strip():
        return "base_model must name the model the extension serves, such as \"Gemma 4\""
    if "variant_of" in entry and (not isinstance(entry["variant_of"], str)
                                  or not NAME.match(entry["variant_of"])
                                  or (entry["variant_of"] == entry["name"]
                                      and entry["name"] not in CORE)):
        # A community build may share its name with the core extension it
        # rebuilds (deepseek41flash predates the core one); otherwise a variant
        # names another extension.
        return "variant_of must name another extension, such as qwen38_flash_next"
    quantization = entry["quantization"]
    if (not isinstance(quantization, list) or not quantization
            or not all(isinstance(q, str) and q.strip() for q in quantization)
            or len(set(quantization)) != len(quantization)):
        return "quantization must list the distinct weight formats served, such as [\"Q4_K_M\"] or [\"BF16\"]"
    drafting = entry["drafting"]
    if (not isinstance(drafting, list)
            or not all(isinstance(d, str) and DRAFTING.match(d) for d in drafting)
            or len(set(drafting)) != len(drafting)):
        return "drafting must list distinct speculative decoding methods such as \"mtp\", or be []"
    if not isinstance(entry["image_input"], bool):
        return "image_input must be true or false"
    if "labs" in entry:
        labs = entry["labs"]
        if (not isinstance(labs, list) or not labs
                or not all(isinstance(l, str) and l.strip() for l in labs)
                or len(set(labs)) != len(labs)):
            return "labs must list the distinct labs that made the models, such as [\"Qwen\"]"
    if "classes" in entry:
        classes = entry["classes"]
        if (not isinstance(classes, dict) or not classes
                or not all(isinstance(k, str) and k.strip() for k in classes)
                or not all(c in CLASSES for c in classes.values())):
            return ("classes must map each model id of extension.json to one of "
                    f"{sorted(CLASSES)}")
    return None


def manifest_models(manifest):
    """The model ids an extension.json installs: its `models`, or, in a
    manifest without them, every provider's `model_ids`."""
    models = [m.get("id") for m in manifest.get("models", []) if isinstance(m, dict)]
    if models:
        return models
    return list(dict.fromkeys(i for p in manifest.get("providers", []) for i in p.get("model_ids", [])))


def classes_error(entry, manifest):
    """classes names a class for every model the manifest installs, and only its ids."""
    if "classes" not in entry:
        return "classes is missing: the review classifies each model (REVIEW.md)"
    classes = entry["classes"]
    known = {i for p in manifest.get("providers", []) for i in p.get("model_ids", [])}
    known |= set(manifest_models(manifest))
    unknown = sorted(set(classes) - known)
    if unknown:
        return f"classes names {unknown}, not model ids of extension.json"
    missing = [i for i in manifest_models(manifest) if i not in classes]
    if missing:
        return f"classes has no class for {missing}"
    return None


def drafting_error(entry, manifest):
    """The manifest's speculative providers must all be listed in drafting."""
    declared = {s for p in manifest.get("providers", []) for s in p.get("speculative", [])}
    missing = declared - set(entry.get("drafting", []))
    if missing:
        return f"extension.json declares speculative {sorted(missing)}, missing from drafting"
    return None


def benchmark_paths(release):
    """The benchmarks files a release names: one path, a list of them, or none."""
    value = release.get("benchmarks")
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def benchmarks_path_error(value):
    """A release's benchmarks field: a repo-relative POSIX path of a .json file,
    or a non-empty list of distinct ones (one file per model and category)."""
    paths = value if isinstance(value, list) else [value]
    if (not paths or not all(isinstance(path, str) for path in paths)
            or len(set(paths)) != len(paths)
            or not all(path.endswith(".json")
                       and all(BENCHMARK_SEGMENT.match(part) for part in path.split("/"))
                       for path in paths)):
        return ("benchmarks must be a repo-relative path of a .json file, such as "
                "\"benchmarks.json\" or \"docs/benchmarks.json\", or a list of distinct ones")
    return None


def _not_json(constant):
    raise ValueError(f"{constant} is not a JSON number")


MAX_JSON_DEPTH = 64


def parse_json(text):
    """Strict JSON: no NaN or Infinity, which Python's parser accepts."""
    try:
        value = json.loads(text, parse_constant=_not_json)
    except RecursionError:
        raise ValueError("nested too deeply") from None
    # Some Python versions parse very deep nesting without a RecursionError;
    # validators that walk the value recursively would then crash.
    stack = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if depth > MAX_JSON_DEPTH:
            raise ValueError("nested too deeply")
        if isinstance(item, dict):
            stack.extend((child, depth + 1) for child in item.values())
        elif isinstance(item, list):
            stack.extend((child, depth + 1) for child in item)
    return value


class GufoBenchmarks:
    """gufo's reference validators and metric registry, from one gufo ref."""

    def __init__(self, core, samples, registry, origin):
        self.core, self.samples, self.registry, self.origin = core, samples, registry, origin


_gufo = {}


def gufo_benchmarks(directory=None, ref="main"):
    """gufo's tools/gufo/benchmarks/core.py and samples.py (standard library
    only) and schemas/benchmark-metrics.json, from the gufo checkout `directory` or
    downloaded from gufo `ref`. core.py is gufo's hand-written equivalent of
    schemas/benchmarks.schema.json, so the JSON Schema itself is not read."""
    origin = str(Path(directory).resolve()) if directory else GUFO_RAW.format(ref=ref)
    if origin in _gufo:
        return _gufo[origin]
    if not directory and not GUFO_REF.match(ref):
        raise SystemExit(f"invalid gufo ref {ref!r}")
    with tempfile.TemporaryDirectory() as temp:
        files = {}
        for name in GUFO_FILES:
            target = Path(temp) / Path(name).name
            try:
                if directory:
                    target.write_bytes((Path(directory) / name).read_bytes())
                else:
                    with urllib.request.urlopen(origin + name, timeout=60) as response:
                        target.write_bytes(response.read())
            except OSError as error:
                raise SystemExit(f"cannot read gufo's {name} from {origin}: {error}")
            files[name] = target
        # A package, since samples.py imports from core.py beside it.
        package = types.ModuleType(f"gufo_benchmarks_{len(_gufo)}")
        package.__path__ = [temp]
        sys.modules[package.__name__] = package
        importlib.invalidate_caches()
        try:
            core = importlib.import_module(f"{package.__name__}.core")
            samples = importlib.import_module(f"{package.__name__}.samples")
            registry = parse_json(files[GUFO_FILES[2]].read_text(encoding="utf-8"))
            problems = core.validate_registry(registry)
        except Exception as error:  # a broken gufo ref, not a broken release
            raise SystemExit(f"cannot load gufo's benchmark validator from {origin}: {error!r}")
    if problems:
        raise SystemExit(f"gufo's {GUFO_FILES[2]} at {origin} is invalid: {problems[0]}")
    _gufo[origin] = GufoBenchmarks(core, samples, registry, origin)
    return _gufo[origin]


def _members(value):
    return value if isinstance(value, dict) else {}


def subject_engines(document):
    return [key for key, engine in _members(_members(document).get("engines")).items()
            if _members(engine).get("role") == "subject"]


def _list(value):
    return value if isinstance(value, list) else []


def subject_measured(document, subjects):
    """The measured results of `document` from a run of a subject engine."""
    runs = _members(document.get("runs"))
    for suite in _list(document.get("suites")):
        for result in map(_members, _list(_members(suite).get("results"))):
            run = result.get("run")
            if (result.get("status") == "measured" and result.get("engine") in subjects
                    and isinstance(run, str) and _members(runs.get(run)).get("engine") in subjects):
                yield result


def benchmarks_errors(document, gufo, name, version, earlier=()):
    """Why `document` cannot be published as release `version` of extension
    `name`: gufo's own validator first, then the registry's provenance rules.
    Empty when it can. A run may name an `earlier` release instead: the tree
    check then shows that the code it measured is the release's."""
    try:
        errors = list(gufo.core.validate(document, gufo.registry, require_sources=False))
    except Exception as error:  # malformed input that crashes the validator
        return [f"gufo's validator failed on the file: {error!r}"]
    if not isinstance(document, dict):
        return errors
    fail = errors.append
    if "sources" in _members(document.get("model")):
        fail("model.sources names gufo source paths; an extension leaves it out")
    subjects = subject_engines(document)
    if len(subjects) != 1:
        fail(f"engines: exactly one engine has role \"subject\" (gufo running the "
             f"extension), found {sorted(subjects)}")
    # gufo requires `platform` only in-tree; the catalogue groups by it, so
    # the registry requires it too, as one of the platforms gufo knows.
    platforms = getattr(gufo.core, "PLATFORMS", ())
    for host_id, host in _members(document.get("hosts")).items():
        architecture = _members(host).get("gpuArchitecture")
        if architecture not in BENCHMARK_ARCHITECTURES:
            fail(f"hosts.{host_id}: gpuArchitecture {architecture!r}; only "
                 f"{', '.join(sorted(BENCHMARK_ARCHITECTURES))} is accepted for now")
        platform = _members(host).get("platform")
        if platform not in platforms:
            fail(f"hosts.{host_id}: platform {platform!r}; name one of "
                 f"{', '.join(platforms)}")
    model = _members(document.get("model"))
    if "platform" in model and model["platform"] not in platforms:
        fail(f"model.platform {model['platform']!r}; name one of {', '.join(platforms)}")
    for run_id, run in _members(document.get("runs")).items():
        run = _members(run)
        where = f"runs.{run_id}"
        if run.get("engine") not in subjects:
            continue
        extension = run.get("extension")
        if not isinstance(extension, dict):
            fail(f"{where}: a subject run carries extension {{name, version, revision}}")
            continue
        if extension.get("name") != name:
            fail(f"{where}: extension.name is {extension.get('name')!r}, the entry is {name!r}")
        if extension.get("version") != version and extension.get("version") not in earlier:
            fail(f"{where}: extension.version is {extension.get('version')!r}, "
                 f"neither the release {version!r} nor an earlier release")
        revision = extension.get("revision")
        if not isinstance(revision, str) or not REVISION.match(revision):
            fail(f"{where}: extension.revision must be the full 40-character measured commit")
    if not any(subject_measured(document, subjects)):
        fail("suites: no measured result from a run of the subject engine; "
             "a file with only reference numbers measures nothing of the extension")
    return errors


def measured_revisions(document):
    """The extension commits the subject runs of `document` measured."""
    return sorted({revision for revision, _ in measured_releases(document)})


def measured_releases(document):
    """The (commit, version) pairs the subject runs of `document` measured."""
    subjects = subject_engines(document)
    pairs = set()
    for run in _members(_members(document).get("runs")).values():
        run = _members(run)
        extension = _members(run.get("extension"))
        revision, version = extension.get("revision"), extension.get("version")
        if (run.get("engine") in subjects and isinstance(version, str)
                and isinstance(revision, str) and REVISION.match(revision)):
            pairs.add((revision, version))
    return sorted(pairs)


def _git(tree, *args):
    return subprocess.run(GIT + ["-C", str(tree), *args], check=True,
                          capture_output=True).stdout


def tree_entries(tree, revision):
    """{path: (mode, type, object)} of every entry of `revision`, recursively;
    no rename detection, so a moved file is a removal and an addition."""
    entries = {}
    for line in _git(tree, "ls-tree", "-r", "-z", "--full-tree", revision).split(b"\0"):
        if line:
            meta, path = line.split(b"\t", 1)
            entries[path.decode("utf-8", "surrogateescape")] = tuple(meta.decode().split())
    return entries


def release_blob(tree, revision, path, entries=None):
    """The file at `revision`: a regular blob, never a link or the working
    tree, at most BENCHMARK_MAX_BYTES. `entries` is its tree, when known."""
    entry = (entries or tree_entries(tree, revision)).get(path)
    if entry is None or entry[:2] != ("100644", "blob"):
        raise ValueError(f"not a regular file at {revision}")
    size = int(_git(tree, "cat-file", "-s", entry[2]))
    if size > BENCHMARK_MAX_BYTES:
        raise ValueError(f"{size} bytes, above the {BENCHMARK_MAX_BYTES} byte limit")
    return _git(tree, "cat-file", "blob", entry[2])


def samples_errors(directory: Path, document, gufo):
    """gufo's check of `samples/` in `directory`, for a valid `document`."""
    try:
        return gufo.samples.samples_problems(directory, document, gufo.registry)
    except (OSError, ValueError, TypeError, AttributeError, RecursionError) as error:
        return [f"samples/: cannot be checked: {error!r}"]  # samples.json is the author's


def release_samples_errors(tree, revision, benchmarks, document, gufo):
    """The same check of the samples beside the file `benchmarks` at `revision`."""
    folder = f"{benchmarks.rpartition('/')[0]}/samples/".lstrip("/")
    entries = tree_entries(tree, revision)
    paths = [p for p in entries if p.startswith(folder)]
    if len(paths) > SAMPLES_MAX_FILES:
        return [f"samples/: {len(paths)} files, above the limit of {SAMPLES_MAX_FILES}"]
    with tempfile.TemporaryDirectory() as temp:
        total = 0
        for path in paths:
            name = path[len(folder):]
            if "/" in name:
                return [f"samples/{name}: only files directly in samples/"]
            try:
                data = release_blob(tree, revision, path, entries)
            except ValueError as error:
                return [f"samples/{name}: {error}"]
            total += len(data)
            if total > BENCHMARK_MAX_BYTES:
                return [f"samples/: above the {BENCHMARK_MAX_BYTES} byte limit"]
            target = Path(temp) / "samples" / name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(data)
        return samples_errors(Path(temp), document, gufo)


def _same_manifest(tree, sides):
    """Two extension.json blobs that differ at most in `version`: a release
    that only renames the code it ships."""
    try:
        manifests = [json.loads(_git(tree, "cat-file", "blob", e[2])) for e in sides]
    except ValueError:
        return False
    if not all(isinstance(m, dict) for m in manifests):
        return False
    for manifest in manifests:
        manifest.pop("version", None)
    return manifests[0] == manifests[1]


def fetch_error(source, tree: Path, revision):
    """Fetch `revision` into `tree`; why it could not be, or None."""
    fetched = subprocess.run(GIT + ["-C", str(tree), "fetch", "--quiet", "--depth", "1",
                                    source, revision], capture_output=True)
    if fetched.returncode != 0:
        return f"revision {revision} is not available from {source}"
    return None


def code_changes(tree: Path, measured, release, benchmarks, own):
    """A file cannot name the commit that adds it, so a run may measure an
    earlier commit: one whose tree differs from the release's only in the
    benchmarks files, model-bench's inputs and samples beside them
    (`artifacts/bench.json`, `samples/`), the charts model-bench renders from
    them (`artifacts/charts/*.svg`), the example media (`artifacts/examples/`)
    of models other than the measured one, whose file is `own`, regular
    Markdown files and the `version` of extension.json. Returns every other
    path that differs. `tree` holds both commits."""
    before, after = tree_entries(tree, measured), tree_entries(tree, release)

    def folder(path):
        return path[:path.rfind("/") + 1]

    beside = {folder(path) for path in benchmarks}
    # The measured model answered its own examples: their media must not change.
    others = tuple(f"{d}artifacts/examples/" for d in beside - {folder(own)})

    def documentation(path):
        sides = [e for e in (before.get(path), after.get(path)) if e]
        regular = all(e[:2] == ("100644", "blob") for e in sides)
        if path in benchmarks:
            return True
        if path == "extension.json":
            return len(sides) == 2 and regular and _same_manifest(tree, sides)
        if any(path == f"{d}artifacts/bench.json" or path.startswith(f"{d}samples/")
               or (path.startswith(f"{d}artifacts/charts/") and path.endswith(".svg"))
               for d in beside):
            return regular
        if path.startswith(others) and path.endswith(EXAMPLE_MEDIA):
            return regular
        return path.endswith(".md") and regular

    return sorted(p for p in before.keys() | after.keys()
                  if before.get(p) != after.get(p) and not documentation(p))


def measured_code_error(entry, release, tree: Path, measured, version, own, notes):
    """Why a run that measured commit `measured` as release `version` cannot
    stand for `release`, or None. It measured the released code, or the release
    gives a reason to carry over numbers (`benchmarks_carried_over`) and the run
    measured an earlier listed release of the same MAJOR.MINOR. The files that
    changed since then go to `notes`, for the reviewer."""
    source, revision = entry["source"], release["revision"]
    problem = fetch_error(source, tree, measured)
    if problem:
        return f"measured {problem}"
    code = code_changes(tree, measured, revision, benchmark_paths(release), own)
    if not code:
        return None
    shown = ", ".join(code[:5]) + (", ..." if len(code) > 5 else "")
    differs = f"measured revision {measured} differs from the release in {shown}; "
    if "benchmarks_carried_over" not in release:
        return differs + ("measure the released code, or give the reason in "
                          "benchmarks_carried_over when the change cannot affect the numbers")
    listed = next((r for r in entry.get("releases", []) if r.get("version") == version), {})
    if version == release["version"] or not listed.get("revision"):
        return differs + "only runs of an earlier listed release can be carried over"
    if version_key(version)[:2] != version_key(release["version"])[:2]:
        return differs + f"numbers of {version} carry over only to releases of the same MAJOR.MINOR"
    # The model answered these pictures and recordings: no reason replaces a run.
    examples = f"{own.rpartition('/')[0]}/artifacts/examples/".lstrip("/")
    if any(path.startswith(examples) for path in code):
        return differs + f"measure the model again when its {examples} change"
    if measured != listed["revision"]:
        problem = fetch_error(source, tree, listed["revision"])
        if problem:
            return f"release {version}: {problem}"
        other = code_changes(tree, measured, listed["revision"],
                             benchmark_paths(listed) or [own], own)
        if other:
            return (f"measured revision {measured} is not the code of release {version}: "
                    f"it differs in {', '.join(other[:5])}")
    notes.append(f"{own}: numbers carried over from {version}; changed since: {', '.join(code)}")
    return None


def earlier_versions(entry, version):
    """The versions of the entry's releases older than `version`."""
    older = []
    for release in entry.get("releases", []):
        try:
            if version_key(release["version"]) < version_key(version):
                older.append(release["version"])
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return older


def release_benchmarks_errors(entry, release, tree: Path, gufo, notes=None):
    """Validate the benchmarks files of `release`; `tree` is a Git checkout
    holding its revision. `notes` receives what the reviewer has to judge."""
    notes = [] if notes is None else notes
    paths = benchmark_paths(release)
    earlier = earlier_versions(entry, release["version"])
    errors, models = [], {}
    for path in paths:
        try:
            document = parse_json(release_blob(tree, release["revision"], path).decode("utf-8"))
            problems = benchmarks_errors(document, gufo, entry["name"], release["version"], earlier)
            problems = problems or release_samples_errors(tree, release["revision"], path, document, gufo)
            errors += [f"{path}: {e}" for e in problems]
            model = _members(_members(document).get("model")).get("id")
            if isinstance(model, str):
                if model in models:
                    errors.append(f"{path}: model.id {model!r} is also the model of {models[model]}; "
                                  "each file describes its own model")
                models.setdefault(model, path)
            for measured, measured_version in measured_releases(document):
                if measured != release["revision"]:
                    problem = measured_code_error(entry, release, tree, measured,
                                                  measured_version, path, notes)
                    if problem:
                        errors.append(f"{path}: {problem}")
        except subprocess.CalledProcessError as error:
            errors.append(f"{path}: git {' '.join(map(str, error.cmd[len(GIT):]))} failed: "
                          f"{(error.stderr or b'').decode(errors='replace').strip()}")
        except (ValueError, OverflowError, RecursionError, MemoryError) as error:
            errors.append(f"{path}: {error}")
    if "benchmarks_carried_over" in release and not notes and not errors:
        errors.append("benchmarks_carried_over: every run measured the released code; "
                      "leave the field out")
    return errors


def validate(path: Path, entry, errors, warnings):
    def fail(message):
        errors.append(f"{path.relative_to(ROOT)}: {message}")

    if not isinstance(entry, dict):
        return fail("an entry is a JSON object")
    unknown = set(entry) - FIELDS - OPTIONAL_FIELDS
    missing = FIELDS - set(entry)
    if unknown:
        fail(f"unknown fields {sorted(unknown)}")
    if missing:
        return fail(f"missing fields {sorted(missing)}")
    if entry["schema"] != SCHEMA:
        fail(f"schema must be {SCHEMA}")
    name = entry["name"]
    if not isinstance(name, str) or not NAME.match(name):
        fail("name must match ^[a-z][a-z0-9_]*$")
    elif path.name != f"{name}.json":
        fail(f"file must be named {name}.json")
    for field in ("description", "homepage", "license"):
        if not isinstance(entry[field], str) or not entry[field].strip():
            fail(f"{field} must be a non-empty string")
    for field in ("classes", "labs"):
        if field not in entry:
            warnings.append(f"{path.relative_to(ROOT)}: no {field}; the review adds it "
                            "before approving")
    if entry["license"] == "NOASSERTION":
        warnings.append(f"{path.relative_to(ROOT)}: the source has no license; "
                        "review requires one before merging")
    model_error = model_fields_error(entry)
    if model_error:
        fail(model_error)
    if not isinstance(entry["source"], str) or not SOURCE.match(entry["source"]):
        fail("source must be an https Git URL without a revision")
    maintainers = entry["maintainers"]
    if (not isinstance(maintainers, list) or not maintainers
            or not all(isinstance(m, str) and HANDLE.match(m) for m in maintainers)):
        fail("maintainers must list GitHub handles such as @octocat")
    releases = entry["releases"]
    if not isinstance(releases, list) or not releases:
        return fail("releases must list at least one release")
    versions = []
    for index, release in enumerate(releases):
        where = f"releases[{index}]"
        if not isinstance(release, dict):
            fail(f"{where} must be an object")
            continue
        unknown = set(release) - RELEASE_FIELDS
        missing = (RELEASE_FIELDS - OPTIONAL_RELEASE_FIELDS) - set(release)
        if unknown:
            fail(f"{where}: unknown fields {sorted(unknown)}")
        if missing:
            fail(f"{where}: missing fields {sorted(missing)}")
            continue
        if not isinstance(release["version"], str) or not VERSION.match(release["version"]):
            fail(f"{where}: version must be MAJOR.MINOR.PATCH")
            continue
        versions.append(release["version"])
        if not isinstance(release["revision"], str) or not REVISION.match(release["revision"]):
            fail(f"{where}: revision must be a full 40-character commit")
        if not isinstance(release["digest"], str) or not DIGEST.match(release["digest"]):
            fail(f"{where}: digest must be sha256:<64 hex>")
        problem = api_version_error(release["api_version"])
        if problem:
            fail(f"{where}: {problem}")
        platforms = release["platforms"]
        if (not isinstance(platforms, list) or not platforms
                or not set(platforms) <= PLATFORMS or len(set(platforms)) != len(platforms)):
            fail(f"{where}: platforms must be distinct values of {sorted(PLATFORMS)}")
        if "notes" in release and not isinstance(release["notes"], str):
            fail(f"{where}: notes must be a string")
        if "benchmarks" in release:
            problem = benchmarks_path_error(release["benchmarks"])
            if problem:
                fail(f"{where}: {problem}")
        if "benchmarks_carried_over" in release:
            reason = release["benchmarks_carried_over"]
            if not isinstance(reason, str) or not reason.strip():
                fail(f"{where}: benchmarks_carried_over must say why the numbers still hold")
            elif "benchmarks" not in release:
                fail(f"{where}: benchmarks_carried_over needs benchmarks")
    if len(set(versions)) != len(versions):
        fail("release versions must be unique")
    if versions != sorted(versions, key=version_key, reverse=True):
        fail("releases must be listed newest first")


def entries():
    return sorted(ENTRIES.glob("*.json"))


def build_index():
    extensions = {}
    for path in entries():
        entry = load(path)
        extensions[entry["name"]] = {
            key: entry[key] for key in ("description", "homepage", "license",
                                        "maintainers", "source", "base_model",
                                        "variant_of", "quantization", "drafting",
                                        "image_input", "classes", "labs", "releases")
            if key in entry}
    return {"schema": SCHEMA, "extensions": extensions}


def render(index):
    return json.dumps(index, indent=2, sort_keys=True) + "\n"


def check():
    errors, warnings = [], []
    names = set()
    loaded = []
    for path in entries():
        entry = load(path)
        validate(path, entry, errors, warnings)
        loaded.append((path, entry))
        if isinstance(entry, dict):
            names.add(entry.get("name"))
    # A variant of another registry entry must name one that exists; core
    # extensions ship with gufo and are not listed here.
    for path, entry in loaded:
        parent = entry.get("variant_of") if isinstance(entry, dict) else None
        if parent and parent not in names and parent not in CORE:
            errors.append(f"{path.relative_to(ROOT)}: variant_of {parent!r} is neither "
                          "a registry entry nor a core extension")
    if not errors:
        expected = render(build_index())
        if not INDEX.exists() or INDEX.read_text(encoding="utf-8") != expected:
            errors.append("index.json is stale: run tools/registry.py index")
    for warning in warnings:
        print(f"warning: {warning}")
    for error in errors:
        print(f"error: {error}")
    if errors:
        return 1
    print(f"PASS: {len(entries())} extension entries and index.json")
    return 0


def fetch(source, revision, destination: Path):
    # Exact bytes, as gufo fetches them: no line-ending conversion.
    git = GIT
    subprocess.run(git + ["init", "--quiet", str(destination)], check=True)
    subprocess.run(git + ["-C", str(destination), "fetch", "--quiet", "--depth", "1",
                          source, revision], check=True)
    subprocess.run(git + ["-C", str(destination), "checkout", "--quiet", "FETCH_HEAD"],
                   check=True)
    head = subprocess.run(git + ["-C", str(destination), "rev-parse", "HEAD"],
                          check=True, capture_output=True, text=True).stdout.strip()
    if head != revision:
        raise SystemExit(f"fetched {head}, expected {revision}")


def releases_at(base, name, root=ROOT):
    """The releases of `name` in registry commit `base`; [] when absent."""
    shown = subprocess.run(["git", "-C", str(root), "show", f"{base}:extensions/{name}.json"],
                           capture_output=True, encoding="utf-8")
    if shown.returncode != 0:
        return []
    try:
        releases = json.loads(shown.stdout).get("releases")
    except (ValueError, AttributeError):
        return []
    return releases if isinstance(releases, list) else []


def verify(name, version=None, gufo=None, base=None):
    path = ENTRIES / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"no entry {path.relative_to(ROOT)}")
    entry = load(path)
    merged = releases_at(base, name) if base else []
    releases = [r for r in entry["releases"] if version in (None, r["version"])]
    if not releases:
        raise SystemExit(f"{name} has no release {version}")
    failures = 0
    for release in releases:
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "source"
            fetch(entry["source"], release["revision"], source)
            manifest = load(source / "extension.json")
            problems, notes = [], []
            for field, expected in (("name", entry["name"]),
                                    ("version", release["version"]),
                                    ("api_version", release["api_version"]),
                                    ("platforms", release["platforms"])):
                if manifest.get(field) != expected:
                    problems.append(f"extension.json {field} is {manifest.get(field)!r}, "
                                    f"the entry says {expected!r}")
            # Only the newest release must match today's drafting list and classes.
            if release is entry["releases"][0]:
                for problem in (drafting_error(entry, manifest), classes_error(entry, manifest)):
                    if problem:
                        problems.append(problem)
            digest = tree_digest(source)
            if digest != release["digest"]:
                problems.append(f"digest is {digest}, the entry says {release['digest']}")
            if release not in merged:
                if benchmark_paths(release):
                    problems += release_benchmarks_errors(entry, release, source,
                                                          gufo_benchmarks(**(gufo or {})), notes)
                elif base:
                    # A release added or changed by a pull request publishes its numbers.
                    problems.append("a new release lists benchmarks: measure it with gufo's "
                                    "model-bench (see README, Publish benchmarks)")
            for note in notes:
                print(f"note: {name} {release['version']}: {note}")
            if notes:
                print(f"note: {name} {release['version']}: reason given: "
                      f"{json.dumps(release['benchmarks_carried_over'])}")
            if problems:
                failures += 1
                for problem in problems:
                    print(f"error: {name} {release['version']}: {problem}")
            else:
                print(f"PASS: {name} {release['version']} at {release['revision']}")
    return 1 if failures else 0


def check_benchmarks(path, name, version, gufo=None):
    """An author's check of a benchmarks.json, and the samples beside it,
    before tagging the release.
    verify later also compares the measured commit with the release."""
    try:
        document = parse_json(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise SystemExit(f"{path}: {error}")
    entry = ENTRIES / f"{name}.json"
    earlier = earlier_versions(load(entry), version) if entry.exists() else []
    gufo = gufo_benchmarks(**(gufo or {}))
    errors = benchmarks_errors(document, gufo, name, version, earlier)
    errors = errors or samples_errors(Path(path).resolve().parent, document, gufo)
    for error in errors:
        print(f"error: {path}: {error}")
    if errors:
        return 1
    print(f"PASS: {path} for {name} {version}; measured "
          f"{', '.join(measured_revisions(document)) or 'no subject run'}")
    return 0


def main(argv):
    argv = list(argv)
    options = {}
    for flag in ("--gufo-dir", "--gufo-ref", "--base"):
        if flag in argv:
            at = argv.index(flag)
            if at + 1 >= len(argv):
                print(__doc__.strip(), file=sys.stderr)
                return 2
            options[flag] = argv[at + 1]
            del argv[at:at + 2]
    gufo = {"directory": options.get("--gufo-dir"), "ref": options.get("--gufo-ref", "main")}
    if "--base" in options and argv[1:2] != ["verify"]:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    if len(argv) >= 2 and argv[1] == "check" and len(argv) == 2:
        return check()
    if len(argv) == 2 and argv[1] == "index":
        INDEX.write_bytes(render(build_index()).encode("utf-8"))
        return 0
    if len(argv) in (3, 4) and argv[1] == "verify":
        return verify(*argv[2:], gufo=gufo, base=options.get("--base"))
    if len(argv) == 5 and argv[1] == "benchmarks":
        return check_benchmarks(*argv[2:], gufo=gufo)
    if len(argv) == 3 and argv[1] == "digest":
        print(tree_digest(Path(argv[2]).resolve()))
        return 0
    print(__doc__.strip(), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
