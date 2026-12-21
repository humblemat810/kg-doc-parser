# KG Doc Parser 0.2.27

Release tag: `v0.2.27`

## Release status

This patch release fixes page-local offset rebasing for multi-page (form-feed
joined) ingest in the `page_index` lane, and aligns parser-owned Python and
Rust dependency surfaces with the published Kogwistar 0.8.8 release.

`graph-knowledge-doc-parser==0.2.27` requires `kogwistar==0.8.8`.

## Included changes

- Rebase pointer page-local start_char/end_char to combined-document global
  offsets via source_cluster_id -> page_number -> page_start_offsets, fixing
  `ambiguous_exact` aborts on short repeated tokens across pages.
- Export actual page_number from parser_source_map instead of hardcoded 1.
- Bump pyright type annotations for page_number (cast int).
- Move the Python package, exported requirements, Poetry lock, PyPy source
  profile, and Rust git dependencies to Kogwistar 0.8.8.
- Preserve parser contracts, provenance evidence adapters, and runtime profiles.
- Retain PyPy 3.11 and CPython 3.12-3.14 support.

## Verification

- Packaging and PyPy dependency contract tests pass.
- Rust formatting, Clippy, and workspace tests pass against Kogwistar 0.8.8.
- The release workflow confirms 0.2.27 is not already published and matches
  tag v0.2.27.
