#!/usr/bin/env python3
"""Prepare a gufo-extension registry pull request for source review.

  prepare.py PR OUT_DIR

Runs the mechanical checks and fetches every new release's source so the
review can start from the code:

- the PR changes only extensions/*.json and index.json;
- `tools/registry.py check` passes on the PR head;
- no already-merged release was edited or removed;
- each new release: the source at `revision` is fetched into
  OUT_DIR/<name>-<version> (Git only, LFS smudging off), its tree digest is
  compared with `digest`, its extension.json with the entry, and non-text
  files and Git LFS pointers are listed;
- the newest release's models each have a class in `classes` (STOP
  otherwise: the reviewer classifies them and pushes the entry), and the
  entry names its `labs`;
- each new release lists `benchmarks` (STOP otherwise: ask the author); each
  file is validated with gufo's benchmark validator from gufo main and the
  measured commit compared with the release (as `verify` does);
- when the extension already has a reviewed release, the previous release is
  fetched into the same repository and the diff stat since it is printed.

Nothing from a fetched tree is built, imported or executed. Python standard
library, Git and the GitHub CLI only. Exit status 1 means a stop condition.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[4]
GH_REPO = "gufo-org/gufo-extension"
sys.dont_write_bytecode = True  # leave no __pycache__ in tools/
sys.path.insert(0, str(REPO / "tools"))
from registry import benchmark_paths, classes_error, gufo_benchmarks, manifest_models, release_benchmarks_errors, tree_digest  # noqa: E402  (trusted copy from this checkout)

GIT = ["git", "-c", "maintenance.auto=false", "-c", "advice.detachedHead=false", "-c", "core.autocrlf=false",
       "-c", "core.hooksPath=/dev/null"]
ENV = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0")


def run(args, cwd=None, capture=True):
    result = subprocess.run(args, cwd=cwd, env=ENV, text=True,
                            capture_output=capture)
    if result.returncode != 0:
        raise SystemExit(f"command failed: {' '.join(args)}\n{result.stderr}")
    return result.stdout if capture else ""


def show(ref, path):
    result = subprocess.run(GIT + ["show", f"{ref}:{path}"], cwd=REPO, env=ENV,
                            text=True, capture_output=True)
    return json.loads(result.stdout) if result.returncode == 0 else None


def fetch_source(source, revisions, destination: Path):
    if destination.exists():
        raise SystemExit(f"{destination} exists; use a fresh OUT_DIR")
    run(GIT + ["init", "--quiet", str(destination)])
    run(GIT + ["-C", str(destination), "fetch", "--quiet", "--depth", "1", source]
        + revisions)
    run(GIT + ["-C", str(destination), "checkout", "--quiet", revisions[0]])
    head = run(GIT + ["-C", str(destination), "rev-parse", "HEAD"]).strip()
    if head != revisions[0]:
        raise SystemExit(f"fetched {head}, expected {revisions[0]}")


def non_text_files(root: Path):
    found = []
    for name in run(GIT + ["-C", str(root), "ls-files", "-z"]).split("\0"):
        if not name:
            continue
        path = root / name
        if not path.is_file():
            continue
        head = path.read_bytes()[:8192]
        if head.startswith(b"version https://git-lfs.github.com/spec"):
            found.append(f"{name} (Git LFS pointer: content not in the tree)")
        elif b"\0" in head:
            found.append(f"{name} ({path.stat().st_size} bytes, binary)")
    return found


def main(argv):
    if len(argv) != 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    number, out = argv[1], Path(argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    stops = []

    pr = json.loads(run(["gh", "pr", "view", number, "-R", GH_REPO, "--json",
                         "title,author,state,headRefOid,files,mergeable"]))
    print(f"PR #{number}: {pr['title']} by @{pr['author']['login']} "
          f"(head {pr['headRefOid'][:12]}, {pr['state']}, {pr['mergeable']})")
    files = [f["path"] for f in pr["files"]]
    outside = [p for p in files
               if p != "index.json" and not (p.startswith("extensions/") and p.endswith(".json"))]
    if outside:
        stops.append(f"changes files outside extensions/ and index.json: {outside}; "
                     "review those by hand and do not run the PR's tools")

    ref = f"refs/review/pr{number}"
    run(GIT + ["fetch", "--quiet", "--force", "origin", f"pull/{number}/head:{ref}"], cwd=REPO)
    run(GIT + ["fetch", "--quiet", "origin", "main"], cwd=REPO)
    head = run(GIT + ["rev-parse", ref], cwd=REPO).strip()
    # Compare with the main the PR branched from, so a PR that is already
    # merged, or behind main, still shows its own releases as new.
    base_ref = run(GIT + ["merge-base", "origin/main", ref], cwd=REPO).strip()
    if head != pr["headRefOid"]:
        stops.append(f"fetched PR head {head} differs from {pr['headRefOid']}")

    if not outside:
        worktree = out / "registry-head"
        run(GIT + ["worktree", "add", "--quiet", "--detach", str(worktree), ref], cwd=REPO)
        try:
            result = subprocess.run([sys.executable, "-I", "tools/registry.py", "check"],
                                    cwd=worktree, text=True, capture_output=True)
            print("registry check: " + (result.stdout.strip().splitlines() or ["(no output)"])[-1])
            if result.returncode != 0:
                stops.append("tools/registry.py check fails on the PR head:\n" + result.stdout)
        finally:
            run(GIT + ["worktree", "remove", "--force", str(worktree)], cwd=REPO)

    for path in files:
        if not (path.startswith("extensions/") and path.endswith(".json")):
            continue
        entry, base = show(ref, path), show(base_ref, path)
        if entry is None:
            stops.append(f"{path} is removed: a withdrawal, review it by hand")
            continue
        name = entry["name"]
        merged = {r["version"]: r for r in (base or {}).get("releases", [])}
        for version, release in merged.items():
            now = next((r for r in entry["releases"] if r["version"] == version), None)
            if now is None:
                stops.append(f"{name} {version}: merged release removed (withdrawal?)")
            elif now != release:
                stops.append(f"{name} {version}: merged release edited; releases are immutable")
        if base is not None and base.get("source") != entry["source"]:
            stops.append(f"{name}: source changed from {base.get('source')} to {entry['source']}")
        print(f"\n== {name}: {'update' if base else 'new extension'}; source {entry['source']}; "
              f"maintainers {', '.join(entry['maintainers'])}")

        releases = entry["releases"]
        if all(r["version"] in merged for r in releases):
            stops.append(f"{name}: no new release in this PR")
        for index, release in enumerate(releases):
            if release["version"] in merged:
                continue
            version, revision = release["version"], release["revision"]
            previous = next((r for r in releases[index + 1:] if r["version"] in merged), None)
            revisions = [revision] + ([previous["revision"]] if previous else [])
            tree = out / f"{name}-{version}"
            fetch_source(entry["source"], revisions, tree)
            print(f"-- {name} {version} at {revision}: {tree}")

            digest = tree_digest(tree)
            if digest == release["digest"]:
                print("   digest: match")
            else:
                stops.append(f"{name} {version}: digest {digest} != entry {release['digest']}")
            manifest_path = tree / "extension.json"
            manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
            mismatches = [f"{field}: manifest {manifest.get(field)!r}, entry {expected!r}"
                          for field, expected in (("name", name), ("version", version),
                                                  ("api_version", release["api_version"]),
                                                  ("platforms", release["platforms"]))
                          if manifest.get(field) != expected]
            if mismatches:
                stops.append(f"{name} {version}: " + "; ".join(mismatches))
            else:
                print("   manifest: match")
            if index == 0:
                # The reviewer classifies each model and pushes `classes` before approving.
                problem = classes_error(entry, manifest)
                if problem:
                    capability = {p.get("id"): p.get("capability") for p in manifest.get("providers", [])}
                    listed = [f"{m.get('id')} ({capability.get(m.get('provider'), '?')})"
                              for m in manifest.get("models", []) if isinstance(m, dict)]
                    listed = listed or manifest_models(manifest)
                    stops.append(f"{name} {version}: {problem}; models: {'; '.join(listed)}")
                else:
                    print(f"   classes: {entry['classes']}")
                if entry.get("labs"):
                    print(f"   labs: {entry['labs']}")
                else:
                    stops.append(f"{name}: labs is missing: name the labs that made the models")
            if not benchmark_paths(release):
                # Required of new releases: ask the author, never measure it here.
                stops.append(f"{name} {version}: lists no benchmarks; ask the author to publish them")
            else:
                # Self-reported numbers: check schema and provenance only.
                try:
                    problems = release_benchmarks_errors(entry, release, tree, gufo_benchmarks())
                except (SystemExit, Exception) as error:  # report, never crash the review
                    problems = [f"benchmarks check failed: {error}"]
                stops += [f"{name} {version}: {problem}" for problem in problems]
                if not problems:
                    for path in benchmark_paths(release):
                        print(f"   benchmarks: {path} valid (self-reported)")

            count = len([n for n in run(GIT + ["-C", str(tree), "ls-files", "-z"]).split("\0") if n])
            print(f"   files: {count}")
            for item in non_text_files(tree):
                print(f"   non-text: {item}")
            if previous:
                print(f"   previous reviewed release {previous['version']} "
                      f"({previous['revision']}); diff stat:")
                stat = run(GIT + ["-C", str(tree), "diff", "--stat", previous["revision"], revision])
                print("".join(f"     {line}\n" for line in stat.splitlines()), end="")
                print(f"   full diff: git -C {tree} diff {previous['revision']} {revision}")
            else:
                print("   no previous reviewed release: review the whole tree")

    print()
    if stops:
        for stop in stops:
            print(f"STOP: {stop}")
        return 1
    print("PASS: mechanical checks; source review next")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
