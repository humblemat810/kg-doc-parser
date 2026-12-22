# KG Doc Parser 0.2.30

Release tag: `v0.2.30`

## Release status

This patch release hardens host-side pointer span repair against the
downstream "ambiguous_exact" report for group documents composed of
multiple logical pages. Pointer repair is now strict and fail-closed:
ambiguous matches snap only to a slight offset, and the case-insensitive
relocation fallback is removed. No dependency pins changed; the release
stays on `kogwistar==0.8.9`.

`graph-knowledge-doc-parser==0.2.30` requires `kogwistar==0.8.9`.

## Included changes

- Make `_try_rebase_pointer_span` strict and case-sensitive:
  - a unique exact match still rebases unconditionally (unchanged);
  - ambiguous exact matches snap to the nearest occurrence (ties resolve
    to the earlier one) only when the current `start_char` is a slight
    offset, strictly less than half the verbatim length; single-character
    verbatim therefore snaps only at distance 0;
  - ambiguous matches without a valid anchor, or beyond the snap radius,
    fail closed and return the original pointer so downstream validation
    rejects and retries instead of silently guessing;
  - the case-insensitive relocation fallback is removed entirely.
- Add a frozen regression batch of 7 tests covering slight-offset snap,
  far-offset fail-closed, the strict half-length radius boundary,
  missing-anchor fail-closed, single-character snapping, valid/unmatched
  pass-through, and case-mismatch fail-closed.

## Verification

- Frozen batch: 9 selectors (7 new + 2 existing rebase tests) pass;
  baseline red before implementation (5 failed / 3 passed).
- `tests/test_workflow_ingest_layerwise_llm.py`: 46 passed.
- Related boundary/pointer batch (layerwise boundaries, layerwise parser,
  page-index pointer repair, pointer edge cases): 72 passed, 6 skipped.
- Full-project `pyright`: 0 errors, 0 warnings.
- CI: pypy311, cpython312/313/314, Rust port gates, durable OCR graph
  publication, and Linux recovery release gate all green on the fix PR.
- `tests/test_packaging_imports.py` version and CI-pin assertions pass
  against the updated metadata.
- The release workflow confirms 0.2.30 is not already published and
  matches tag v0.2.30.
