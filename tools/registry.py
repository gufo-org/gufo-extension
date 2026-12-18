#!/usr/bin/env python3
"""Maintain the Gufo extension registry. Python standard library and Git only.

  registry.py check              validate every entry and the generated index
  registry.py index              regenerate index.json from extensions/
  registry.py verify NAME [VER]  fetch a release and compare it with its entry,
                                 including its benchmarks file
  registry.py digest DIR         print the source digest gufo computes for DIR
  registry.py benchmarks FILE NAME VERSION
                                 validate a benchmarks.json before releasing it

verify and benchmarks read gufo's benchmark schemas from gufo main; pass
--gufo-schemas DIR (holding benchmarks.schema.json and benchmark-metrics.json)
to use local copies instead. verify --base REV checks benchmarks only of
releases added or changed since registry commit REV: merged files were
checked against the schema of their day.
"""
import datetime
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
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
OPTIONAL_FIELDS = {"variant_of"}
# Core extensions, from gufo's extensions.lock: valid variant_of targets.
CORE = {"deepseek41flash", "embedding_gemma2", "inkling2", "loom", "minimax_h3",
        "qwen", "qwen3_asr", "qwen3_reranker", "qwen3_tts", "qwen38_flash_next",
        "qwen4_35b_a3b", "qwen_image_21"}
# Speculative decoding methods: the provider ids gufo's --speculative accepts,
# plus prompt-lookup, which needs no draft model.
DRAFTING = re.compile(r"^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$")
RELEASE_FIELDS = {"version", "revision", "digest", "api_version", "platforms",
                  "notes", "benchmarks"}
OPTIONAL_RELEASE_FIELDS = {"notes", "benchmarks"}
# Self-reported benchmarks: a gufo benchmarks.json in the release tree,
# validated against gufo's own schema and metric registry.
GUFO_SCHEMAS = "https://raw.githubusercontent.com/gufo-org/gufo/main/schemas/"
BENCHMARK_SCHEMA = "benchmarks.schema.json"
BENCHMARK_METRICS = "benchmark-metrics.json"
BENCHMARK_FORMAT = "gufo-benchmarks/1"
BENCHMARK_SEGMENT = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*$")
# gufo's benchmarks cover gfx1151 only for now.
BENCHMARK_ARCHITECTURES = {"gfx1151"}
GIT = ["git", "-c", "advice.detachedHead=false", "-c", "core.autocrlf=false"]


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
        return json.loads(path.read_text())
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
    return None


def drafting_error(entry, manifest):
    """The manifest's speculative providers must all be listed in drafting."""
    declared = {s for p in manifest.get("providers", []) for s in p.get("speculative", [])}
    missing = declared - set(entry.get("drafting", []))
    if missing:
        return f"extension.json declares speculative {sorted(missing)}, missing from drafting"
    return None


def benchmarks_path_error(path):
    """A release's benchmarks field: a repo-relative POSIX path of a .json file."""
    if (not isinstance(path, str) or not path.endswith(".json")
            or not all(BENCHMARK_SEGMENT.match(part) for part in path.split("/"))):
        return ("benchmarks must be a repo-relative path of a .json file, such as "
                "\"benchmarks.json\" or \"docs/benchmarks.json\"")
    return None


def _not_json(constant):
    raise ValueError(f"{constant} is not a JSON number")


def parse_json(text):
    """Strict JSON: no NaN or Infinity, which Python's parser accepts."""
    return json.loads(text, parse_constant=_not_json)


# A subset of JSON Schema draft 2020-12, enough for gufo's benchmark schema.
# A keyword outside it raises SchemaUnsupported, so the check fails loudly
# instead of passing a rule it did not apply.
class SchemaUnsupported(Exception):
    pass


SCHEMA_ANNOTATIONS = {"$schema", "$id", "$comment", "$defs", "definitions", "$anchor",
                      "title", "description", "default", "examples", "deprecated",
                      "readOnly", "writeOnly"}
SCHEMA_KEYWORDS = {"$ref", "type", "const", "enum", "minLength", "maxLength", "pattern",
                   "format", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
                   "multipleOf", "items", "prefixItems", "minItems", "maxItems",
                   "uniqueItems", "contains", "required", "properties",
                   "patternProperties", "additionalProperties", "propertyNames",
                   "minProperties", "maxProperties", "dependentRequired", "allOf",
                   "anyOf", "oneOf", "not", "if", "then", "else"}
ISO_DATE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")


def _is_type(value, name):
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    checks = {"null": value is None, "boolean": isinstance(value, bool),
              "integer": number and float(value).is_integer(), "number": number,
              "string": isinstance(value, str), "array": isinstance(value, list),
              "object": isinstance(value, dict)}
    if name not in checks:
        raise SchemaUnsupported(f"unknown JSON Schema type {name!r}")
    return checks[name]


def _json_equal(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_json_equal, a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def _resolve(reference, root):
    if not isinstance(reference, str) or not reference.startswith("#"):
        raise SchemaUnsupported(f"only local $ref is supported, not {reference!r}")
    node = root
    for token in reference[1:].split("/")[1:]:
        token = token.replace("~1", "/").replace("~0", "~")
        try:
            node = node[int(token)] if isinstance(node, list) else node[token]
        except (KeyError, IndexError, ValueError, TypeError):
            raise SchemaUnsupported(f"$ref {reference!r} does not resolve") from None
    return node


def schema_errors(value, schema, root=None, where="$"):
    """Where `value` breaks `schema`, as 'path: message' lines."""
    errors = []
    _apply(value, schema, schema if root is None else root, where, errors)
    return errors


def _apply(value, schema, root, where, errors):
    if schema is True:
        return
    if schema is False:
        errors.append(f"{where}: is not allowed")
        return
    if not isinstance(schema, dict):
        raise SchemaUnsupported(f"a schema is an object or a boolean, not {schema!r}")
    unsupported = set(schema) - SCHEMA_KEYWORDS - SCHEMA_ANNOTATIONS
    if unsupported:
        raise SchemaUnsupported(f"unsupported JSON Schema keywords {sorted(unsupported)}")

    def add(message):
        errors.append(f"{where}: {message}")

    def passes(subschema, at=where, target=value):
        found = []
        _apply(target, subschema, root, at, found)
        return not found

    if "$ref" in schema:
        _apply(value, _resolve(schema["$ref"], root), root, where, errors)
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(value, t) for t in types):
            return add(f"must be {' or '.join(types)}")
    if "const" in schema and not _json_equal(value, schema["const"]):
        add(f"must be {json.dumps(schema['const'])}")
    if "enum" in schema and not any(_json_equal(value, v) for v in schema["enum"]):
        add(f"must be one of {json.dumps(schema['enum'])}")

    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            add(f"must have at least {schema['minLength']} characters")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            add(f"must have at most {schema['maxLength']} characters")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            add(f"must match {schema['pattern']}")
        if schema.get("format") == "date":
            try:
                valid = bool(ISO_DATE.match(value)) and bool(datetime.date.fromisoformat(value))
            except ValueError:
                valid = False
            if not valid:
                add("must be an ISO date YYYY-MM-DD")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        for keyword, holds in (("minimum", lambda v, b: v >= b),
                               ("maximum", lambda v, b: v <= b),
                               ("exclusiveMinimum", lambda v, b: v > b),
                               ("exclusiveMaximum", lambda v, b: v < b)):
            if keyword in schema and not holds(value, schema[keyword]):
                add(f"must satisfy {keyword} {schema[keyword]}")
        if "multipleOf" in schema and not float(value / schema["multipleOf"]).is_integer():
            add(f"must be a multiple of {schema['multipleOf']}")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            add(f"must have at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            add(f"must have at most {schema['maxItems']} items")
        if schema.get("uniqueItems") and any(_json_equal(a, b) for i, a in enumerate(value)
                                             for b in value[i + 1:]):
            add("items must be unique")
        prefix = schema.get("prefixItems", [])
        for index, item in enumerate(value):
            subschema = prefix[index] if index < len(prefix) else schema.get("items", True)
            _apply(item, subschema, root, f"{where}[{index}]", errors)
        if "contains" in schema and not any(passes(schema["contains"], target=item)
                                            for item in value):
            add("must contain an item matching 'contains'")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                add(f"missing {key!r}")
        if len(value) < schema.get("minProperties", 0):
            add(f"must have at least {schema['minProperties']} members")
        if "maxProperties" in schema and len(value) > schema["maxProperties"]:
            add(f"must have at most {schema['maxProperties']} members")
        for key, needed in schema.get("dependentRequired", {}).items():
            if key in value:
                for other in needed:
                    if other not in value:
                        add(f"{key!r} requires {other!r}")
        properties = schema.get("properties", {})
        patterns = schema.get("patternProperties", {})
        for key, item in value.items():
            at = f"{where}.{key}"
            if "propertyNames" in schema:
                _apply(key, schema["propertyNames"], root, f"{at} (name)", errors)
            matched = key in properties
            if matched:
                _apply(item, properties[key], root, at, errors)
            for pattern, subschema in patterns.items():
                if re.search(pattern, key):
                    matched = True
                    _apply(item, subschema, root, at, errors)
            if not matched and "additionalProperties" in schema:
                if schema["additionalProperties"] is False:
                    add(f"unknown member {key!r}")
                else:
                    _apply(item, schema["additionalProperties"], root, at, errors)

    for subschema in schema.get("allOf", []):
        _apply(value, subschema, root, where, errors)
    if "anyOf" in schema and not any(passes(s) for s in schema["anyOf"]):
        add("matches none of anyOf")
    if "oneOf" in schema and sum(passes(s) for s in schema["oneOf"]) != 1:
        add("must match exactly one of oneOf")
    if "not" in schema and passes(schema["not"]):
        add("matches a schema it must not match")
    if "if" in schema:
        branch = schema.get("then" if passes(schema["if"]) else "else", True)
        _apply(value, branch, root, where, errors)


def _non_finite(value, where="$"):
    """Paths of numbers JSON cannot carry: 1e999 parses as infinity."""
    if isinstance(value, float) and not math.isfinite(value):
        return [where]
    if isinstance(value, dict):
        return [p for k, v in value.items() for p in _non_finite(v, f"{where}.{k}")]
    if isinstance(value, list):
        return [p for i, v in enumerate(value) for p in _non_finite(v, f"{where}[{i}]")]
    return []


_gufo_schemas = {}


def gufo_schemas(directory=None):
    """gufo's benchmarks.schema.json and benchmark-metrics.json, read from
    `directory` when given, else downloaded from gufo main."""
    key = str(directory or "")
    if key in _gufo_schemas:
        return _gufo_schemas[key]
    loaded = []
    for name in (BENCHMARK_SCHEMA, BENCHMARK_METRICS):
        try:
            if directory:
                text = (Path(directory) / name).read_text()
            else:
                with urllib.request.urlopen(GUFO_SCHEMAS + name, timeout=60) as response:
                    text = response.read().decode()
            loaded.append(parse_json(text))
        except (OSError, ValueError) as error:
            raise SystemExit(f"cannot read gufo's {name} from "
                             f"{directory or GUFO_SCHEMAS}: {error}")
    if (not isinstance(loaded[1], dict)
            or loaded[1].get("schema") != "gufo-benchmark-metrics/1"):
        raise SystemExit(f"{BENCHMARK_METRICS} is not gufo-benchmark-metrics/1")
    _gufo_schemas[key] = tuple(loaded)
    return _gufo_schemas[key]


def _members(value):
    return value if isinstance(value, dict) else {}


def _items(value):
    return value if isinstance(value, list) else []


def benchmarks_errors(document, schema, metrics, name, version):
    """Why `document` cannot be published as release `version` of extension
    `name`: gufo's schema, gufo's metric registry, then the registry's own
    provenance rules. Empty when it can."""
    errors = [f"non-finite number at {p}" for p in _non_finite(document)]
    errors += schema_errors(document, schema)
    if errors or not isinstance(document, dict):
        return errors or ["a benchmarks file is a JSON object"]
    fail = errors.append
    if document.get("schema") != BENCHMARK_FORMAT:
        fail(f"schema must be {BENCHMARK_FORMAT!r}")
    known_metrics = _members(metrics.get("metrics"))
    known_parameters = _members(metrics.get("parameters"))
    profiles = _members(metrics.get("profiles"))
    model = _members(document.get("model"))
    if "sources" in model:
        fail("model.sources names gufo source paths; an extension leaves it out")
    category = model.get("category")
    if category not in profiles:
        fail(f"model.category {category!r} is not a profile in {BENCHMARK_METRICS}")
    variants = _members(model.get("variants"))
    hosts = _members(document.get("hosts"))
    engines = _members(document.get("engines"))
    runs = _members(document.get("runs"))

    for host_id, host in hosts.items():
        architecture = _members(host).get("gpuArchitecture")
        if architecture not in BENCHMARK_ARCHITECTURES:
            fail(f"hosts.{host_id}: gpuArchitecture {architecture!r}; only "
                 f"{', '.join(sorted(BENCHMARK_ARCHITECTURES))} is accepted for now")
    for run_id, run in runs.items():
        run = _members(run)
        where = f"runs.{run_id}"
        if run.get("engine") not in engines:
            fail(f"{where}: engine {run.get('engine')!r} is not in engines")
        if run.get("host") not in hosts:
            fail(f"{where}: host {run.get('host')!r} is not in hosts")
        date = run.get("date")
        try:
            if not (isinstance(date, str) and ISO_DATE.match(date)
                    and datetime.date.fromisoformat(date)):
                raise ValueError
        except ValueError:
            fail(f"{where}: date must be an ISO date YYYY-MM-DD")
        if run.get("engine") != "gufo":
            continue
        extension = run.get("extension")
        if not isinstance(extension, dict):
            fail(f"{where}: a gufo run carries extension {{name, version, revision}}")
            continue
        if extension.get("name") != name:
            fail(f"{where}: extension.name is {extension.get('name')!r}, the entry is {name!r}")
        if extension.get("version") != version:
            fail(f"{where}: extension.version is {extension.get('version')!r}, "
                 f"the release is {version!r}")
        revision = extension.get("revision")
        if not isinstance(revision, str) or not REVISION.match(revision):
            fail(f"{where}: extension.revision must be the full 40-character measured commit")

    suites = [_members(s) for s in _items(document.get("suites"))]
    suite_ids = [s.get("id") for s in suites]
    if len(set(suite_ids)) != len(suite_ids):
        fail("suite ids must be unique")
    for required in _items(_members(profiles.get(category)).get("required")):
        # Met by the suite itself, or by per-variant suites <id>-<variant>.
        if not any(s.get("id") == required
                   or (s.get("variant") and s.get("id") == f"{required}-{s['variant']}")
                   for s in suites):
            fail(f"profile {category!r} requires suite {required!r} (it may be all todo)")

    def typed(value, parameter):
        kind = _members(known_parameters.get(parameter)).get("type")
        if kind == "integer":
            return isinstance(value, int) and not isinstance(value, bool)
        if kind == "number":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        if kind == "string":
            return isinstance(value, str)
        return isinstance(value, bool)

    for suite in suites:
        where = f"suites.{suite.get('id')}"
        axes = _items(suite.get("axes"))
        fixed = _members(suite.get("fixed"))
        suite_metrics = _items(suite.get("metrics"))
        for metric in suite_metrics:
            if metric not in known_metrics:
                fail(f"{where}: metric {metric!r} is not in {BENCHMARK_METRICS}")
        for parameter in list(axes) + list(fixed):
            if parameter not in known_parameters:
                fail(f"{where}: parameter {parameter!r} is not in {BENCHMARK_METRICS}")
        for parameter, value in fixed.items():
            if parameter in known_parameters and not typed(value, parameter):
                fail(f"{where}: fixed {parameter} has the wrong type")
            if parameter in axes:
                fail(f"{where}: {parameter!r} is both fixed and an axis")
        if "variant" in suite and suite["variant"] not in variants:
            fail(f"{where}: variant {suite['variant']!r} is not in model.variants")
        if "compare" in suite and suite["compare"] not in engines:
            fail(f"{where}: compare {suite['compare']!r} is not in engines")
        seen = set()
        for index, result in enumerate(_items(suite.get("results"))):
            result = _members(result)
            at = f"{where}.results[{index}]"
            engine = result.get("engine")
            if engine not in engines:
                fail(f"{at}: engine {engine!r} is not in engines")
            params = _members(result.get("params"))
            if set(params) != set(axes):
                fail(f"{at}: params {sorted(params)} must be exactly the axes {axes}")
            for parameter, value in params.items():
                if parameter in known_parameters and not typed(value, parameter):
                    fail(f"{at}: param {parameter} has the wrong type")
            key = (engine, json.dumps(params, sort_keys=True))
            if key in seen:
                fail(f"{at}: duplicate result for {engine!r} {params}")
            seen.add(key)
            status, run = result.get("status"), result.get("run")
            if status in ("measured", "inconclusive"):
                if run not in runs:
                    fail(f"{at}: run {run!r} is not in runs")
                elif _members(runs[run]).get("engine") != engine:
                    fail(f"{at}: run {run!r} measured another engine")
            elif "run" in result:
                fail(f"{at}: a {status} result carries no run")
            values = _members(result.get("metrics"))
            for metric, cell in values.items():
                cell = _members(cell)
                if metric not in suite_metrics:
                    fail(f"{at}: {metric!r} is not a metric of the suite")
                if cell.get("value") is None and cell.get("status") != "unsupported":
                    fail(f"{at}: a null {metric!r} needs \"status\": \"unsupported\"")
            if status == "measured":
                for metric in suite_metrics:
                    if "value" not in _members(values.get(metric)):
                        fail(f"{at}: measured result has no value for {metric!r}")
    by_id = {s.get("id"): s for s in suites}
    for index, highlight in enumerate(_items(model.get("highlights"))):
        highlight = _members(highlight)
        at = f"model.highlights[{index}]"
        suite = by_id.get(highlight.get("suite"))
        if suite is None:
            fail(f"{at}: suite {highlight.get('suite')!r} does not exist")
            continue
        if highlight.get("metric") not in _items(suite.get("metrics")):
            fail(f"{at}: metric {highlight.get('metric')!r} is not a metric of the suite")
        engine = highlight.get("engine")
        if not any(_members(r).get("params") == highlight.get("params")
                   and engine in (None, _members(r).get("engine"))
                   for r in _items(suite.get("results"))):
            fail(f"{at}: no result has params {highlight.get('params')}")
    return errors


def measured_revisions(document):
    """The extension commits the gufo runs of `document` measured."""
    runs = _members(_members(document).get("runs"))
    return sorted({_members(run.get("extension")).get("revision")
                   for run in map(_members, runs.values())
                   if run.get("engine") == "gufo"
                   and REVISION.match(str(_members(run.get("extension")).get("revision")))})


def measured_tree_error(source, tree: Path, measured, release, benchmarks):
    """A file cannot name the commit that adds it, so a run may measure an
    earlier commit: one whose tree differs from the release's only in the
    benchmarks file and Markdown. `tree` is a checkout of `release`."""
    fetched = subprocess.run(GIT + ["-C", str(tree), "fetch", "--quiet", "--depth", "1",
                                    source, measured], capture_output=True, text=True)
    if fetched.returncode != 0:
        return f"measured revision {measured} is not available from {source}"
    changed = subprocess.run(GIT + ["-C", str(tree), "diff", "--name-only", "-z",
                                    measured, release],
                             check=True, capture_output=True, text=True).stdout
    code = [p for p in changed.split("\0") if p and p != benchmarks and not p.endswith(".md")]
    if code:
        shown = ", ".join(code[:5]) + (", ..." if len(code) > 5 else "")
        return (f"measured revision {measured} differs from the release in {shown}; "
                "measure the released code")
    return None


def release_benchmarks_errors(entry, release, tree: Path, schemas):
    """Validate the benchmarks file of `release`, checked out at `tree`."""
    path = release["benchmarks"]
    file = tree / PurePosixPath(path)
    if file.is_symlink() or not file.is_file():
        return [f"benchmarks file {path} is not a regular file at {release['revision']}"]
    try:
        document = parse_json(file.read_text())
    except (UnicodeDecodeError, ValueError) as error:
        return [f"{path}: invalid JSON: {error}"]
    try:
        errors = benchmarks_errors(document, *schemas, entry["name"], release["version"])
    except SchemaUnsupported as error:
        return [f"{path}: cannot apply gufo's schema: {error}"]
    errors = [f"{path}: {error}" for error in errors]
    for measured in measured_revisions(document):
        if measured != release["revision"]:
            problem = measured_tree_error(entry["source"], tree, measured,
                                          release["revision"], path)
            if problem:
                errors.append(f"{path}: {problem}")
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
                                        "image_input", "releases")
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
        if not INDEX.exists() or INDEX.read_text() != expected:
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


def releases_at(base, name):
    """The releases of `name` in registry commit `base`; [] when absent."""
    shown = subprocess.run(["git", "-C", str(ROOT), "show", f"{base}:extensions/{name}.json"],
                           capture_output=True, text=True)
    if shown.returncode != 0:
        return []
    try:
        return _items(_members(json.loads(shown.stdout)).get("releases"))
    except ValueError:
        return []


def verify(name, version=None, schemas_dir=None, base=None):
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
            problems = []
            for field, expected in (("name", entry["name"]),
                                    ("version", release["version"]),
                                    ("api_version", release["api_version"]),
                                    ("platforms", release["platforms"])):
                if manifest.get(field) != expected:
                    problems.append(f"extension.json {field} is {manifest.get(field)!r}, "
                                    f"the entry says {expected!r}")
            # Only the newest release must match today's drafting list.
            if release is entry["releases"][0]:
                problem = drafting_error(entry, manifest)
                if problem:
                    problems.append(problem)
            digest = tree_digest(source)
            if digest != release["digest"]:
                problems.append(f"digest is {digest}, the entry says {release['digest']}")
            if "benchmarks" in release and release not in merged:
                problems += release_benchmarks_errors(entry, release, source,
                                                      gufo_schemas(schemas_dir))
            if problems:
                failures += 1
                for problem in problems:
                    print(f"error: {name} {release['version']}: {problem}")
            else:
                print(f"PASS: {name} {release['version']} at {release['revision']}")
    return 1 if failures else 0


def check_benchmarks(path, name, version, schemas_dir=None):
    """An author's check of a benchmarks.json before tagging the release.
    verify later also compares the measured commit with the release."""
    try:
        document = parse_json(Path(path).read_text())
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise SystemExit(f"{path}: {error}")
    try:
        errors = benchmarks_errors(document, *gufo_schemas(schemas_dir), name, version)
    except SchemaUnsupported as error:
        errors = [f"cannot apply gufo's schema: {error}"]
    for error in errors:
        print(f"error: {path}: {error}")
    if errors:
        return 1
    print(f"PASS: {path} for {name} {version}; measured "
          f"{', '.join(measured_revisions(document)) or 'no gufo run'}")
    return 0


def main(argv):
    argv = list(argv)
    options = {}
    for flag in ("--gufo-schemas", "--base"):
        if flag in argv:
            at = argv.index(flag)
            if at + 1 >= len(argv):
                print(__doc__.strip(), file=sys.stderr)
                return 2
            options[flag] = argv[at + 1]
            del argv[at:at + 2]
    schemas_dir = options.get("--gufo-schemas")
    if "--base" in options and argv[1:2] != ["verify"]:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    if len(argv) >= 2 and argv[1] == "check" and len(argv) == 2:
        return check()
    if len(argv) == 2 and argv[1] == "index":
        INDEX.write_text(render(build_index()))
        return 0
    if len(argv) in (3, 4) and argv[1] == "verify":
        return verify(*argv[2:], schemas_dir=schemas_dir, base=options.get("--base"))
    if len(argv) == 5 and argv[1] == "benchmarks":
        return check_benchmarks(*argv[2:], schemas_dir=schemas_dir)
    if len(argv) == 3 and argv[1] == "digest":
        print(tree_digest(Path(argv[2]).resolve()))
        return 0
    print(__doc__.strip(), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
