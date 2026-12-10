<!-- One extension per pull request. See REVIEW.md for what the review covers. -->

## Release

- Extension and version: <!-- e.g. lfm3 0.4.0 -->
- Commit: <!-- full 40-character revision -->
- Changes since the previous release: <!-- compare link, or "new extension" -->

## Checklist

- [ ] Source license (SPDX):
- [ ] Model weight licenses and how users obtain the weights:
- [ ] The maintainers listed in the entry agree to be contacted about it
- [ ] Builds with `gufo extension install <source>@<commit>` on: <!-- platforms and gufo revision -->
- [ ] `base_model`, `quantization`, `drafting`, `image_input` (and `variant_of`, if any) describe what this release serves
- [ ] Evidence: <!-- conformance results, quality report and benchmark settings, or links to them -->
- [ ] `index.json` regenerated with `tools/registry.py index`; `tools/registry.py check` passes
