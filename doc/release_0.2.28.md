# KG Doc Parser 0.2.28

Release tag: `v0.2.28`

## Release status

This patch release completes the multi-page (form-feed joined) ingest fix for the
`page_index` lane by preserving trailing newlines when splitting pages, so
page-local `start_char`/`end_char` pointers rebase to correct combined-document
global offsets instead of landing on the inter-page form-feed.

`graph-knowledge-doc-parser==0.2.28` requires `kogwistar==0.8.8`.

## Included changes

- `page_index_source_text._split_pages` no longer strips trailing newlines from
  each page, so `len(page_text)` matches raw combined-document positions and
  `page_start_offsets` in `semantic_tree_to_kge_payload` rebase pointers
  correctly.
- Adds vendor regression test covering multi-page offset rebasing with trailing
  newlines, including a short repeated token across pages that previously
  aborted ingest with `ambiguous_exact`.
- Preserves parser contracts, provenance evidence adapters, and runtime profiles.
- Retains PyPy 3.11 and CPython 3.12-3.14 support.

## Verification

- New regression test fails on the unfixed `_split_pages` and passes with trailing
  newlines preserved.
- Existing multi-page offset rebasing and cross-language `page_index_split_pages`
  parity tests pass.
- The release workflow confirms 0.2.28 is not already published and matches tag
  v0.2.28.
