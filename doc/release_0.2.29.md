# KG Doc Parser 0.2.29

Release tag: `v0.2.29`

## Release status

This patch release adopts `kogwistar==0.8.9`, which isolates persistent
Chroma collection counts in a disposable subprocess so a corrupt vector
segment can no longer abort engine startup with a native SIGSEGV. Parser
behavior is unchanged; the dependency pin and packaging metadata are
updated to the new core release.

`graph-knowledge-doc-parser==0.2.29` requires `kogwistar==0.8.9`.

## Included changes

- Pin `kogwistar` to `0.8.9` in `pyproject.toml` and regenerate
  `poetry.lock` (version, file hashes, and content-hash).
- Update the PyPy source-profile checkout in `ci.yml` to `v0.8.9`.
- Fix the stale packaging-version test assertions that still referenced
  `0.2.27`/`0.8.8` after the `0.2.28` release, so the version-agreement
  tests now match the current release metadata.
- Retain PyPy 3.11 and CPython 3.12-3.14 support.

## Verification

- `tests/test_packaging_imports.py` version and CI-pin assertions pass
  against the updated metadata.
- `poetry lock` regenerated cleanly with only the kogwistar entry and
  content-hash changed.
- The release workflow confirms 0.2.29 is not already published and
  matches tag v0.2.29.
