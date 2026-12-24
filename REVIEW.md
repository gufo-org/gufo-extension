# Review policy

A release enters the registry only after a Gufo maintainer reviews its source
at the listed commit and approves the pull request. The approval is the record
of the review. Keep the pull request discussion focused on that commit.

## Author checklist

The [pull request template](.github/pull_request_template.md) carries the
author checklist: release and commit, source license, model weight licenses,
maintainers, build platforms and gufo revision, evidence and, for an update,
the changes since the previous release.

## Reviewer checklist

The reviewer reads the whole diff since the previous reviewed release (the
whole tree for a new extension) and confirms:

- **No code beyond the stated purpose.** Nothing reaches the network,
  launches processes, reads or writes files outside the model, cache and the
  user's explicit paths, collects telemetry, or hides behavior. CMake runs at
  install time with the user's permissions: check `extension.cmake` and every
  file it includes.
- **No prebuilt binaries or downloads.** No vendored object files, libraries,
  generated blobs or build-time downloads that the review cannot read.
  Third-party sources are pinned and their licenses noted.
- **Public surface only.** Only `<gufo/ext/...>` headers and the public
  `gufo_ext_*` link targets, so the extension builds as a module. Every
  library it includes is declared (`packages`, imported targets); headers
  that happen to be on the include path don't count.
- **Truthful metadata.** `extension.json` providers, capabilities, keys and
  model IDs describe what the code serves; no claim on IDs owned by another
  extension.
- **Truthful catalogue fields.** `base_model`, `variant_of`, `quantization`,
  `drafting` and `image_input` match what the README and code serve.
- **Classified models.** Before approving, the reviewer adds `classes`, a class
  for every model of the newest release, and `labs`, and pushes them to the
  pull request.
- **License.** A source license that allows redistribution and use. Model
  weights are not bundled without the right to do so.
- **Accountability.** Listed maintainers are reachable.
- **Benchmarks, required.** A new release lists `benchmarks`; without them
  the review stops and asks the author to publish them. Each listed file passes
  `tools/registry.py verify`: gufo's benchmark validator accepts it and its `samples/`, its
  subject-engine runs name this extension and this release (or an earlier
  one, when the code is unchanged) and measured the released code, at least one measured result comes from them, and its hosts
  are gfx1151 with a known `platform`. The numbers are self-reported: the
  reviewer checks format and provenance, not the results, and does not rerun
  them. A file
  that claims results the extension cannot produce (an unsupported mode, a
  model it does not serve) is a truthful-metadata problem.
  A release with `benchmarks_carried_over` keeps numbers of an earlier release
  although the code changed. Read the files `verify` lists: accept the reason
  only when none of the changes can affect speed, memory or answers, and
  ask for new runs otherwise. When in doubt, one user at depth 0 for each
  format is a quick check.
  Otherwise the measured commit may differ from the release in `*.md` files, the
  `version` of `extension.json`, `artifacts/bench.json`, `artifacts/charts/*.svg` and
  `samples/` beside each file, and the pictures and recordings in
  `artifacts/examples/` of the extension's other models, which the tree
  comparison exempts. Check that the build does not read any of these files
  (CMake `include(x.md)`, `#include "x.md"`, generated sources); otherwise a
  change to one can hide a code change the review never sees.

`tools/registry.py verify` covers the mechanical checks: the commit exists
at `source`, the manifest fields match, every `speculative` id of the newest
release is listed in `drafting`, the digest matches, a new release lists
benchmarks, and each listed file is valid and measured the released code, or carries
numbers over with a reason. It does not
replace reading the code.

## Withdrawal

A release with a security or license problem is removed in its own pull
request that explains why. Users who installed it see that in the registry
history; gufo will warn about installed releases that are no longer listed.
