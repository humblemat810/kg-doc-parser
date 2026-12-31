# KG Doc Parser 0.2.33

Release tag: `v0.2.33`

## Release status

This is a dependency-alignment release: the parser adopts `kogwistar==0.8.14`,
the core release that completes the Chroma where-grammar fix chain:

- `0.8.13` (core PR #109) normalizes metadata `where` filters at the Chroma
  backend boundary. Kogwistar 0.8.12's namespace-scoped reads composed an
  `$and` wrapper around multi-key caller filters, which chromadb 1.5.9's
  `validate_where` rejects (every nested clause must carry exactly one
  top-level key); every Python-backend Chroma read raised `ValueError`, which
  failed the llm-wiki 0.7.27 MCP container smoke.
- `0.8.14` (core PR #110, ADR-022) promotes that boundary fix into a formal
  `WhereFilterBackend` protocol: a portable single-key where-DSL denominator
  grammar, per-backend `normalize_scoped_where` composition hooks implemented
  by the Chroma, PostgreSQL, and in-memory backends, and a fail-closed
  `require_where_filter_protocol` check. No Rust change was needed — the Rust
  stores scope natively and already emit the mandated single-key grammar.

No parser behavior changes.

`graph-knowledge-doc-parser==0.2.33` requires `kogwistar==0.8.14`.

## Included changes

- Pin `kogwistar` to `0.8.14` in `pyproject.toml`, `poetry.lock`, and the
  exported `req.txt`.
- Check out the `v0.8.14` source profile in the PyPy CI lane
  (`.github/workflows/ci.yml`).
- Update the version-pinning contract tests
  (`tests/test_packaging_imports.py`, `tests/test_pypy_ci_contract.py`) to
  the new declared release and parser version.

## Verification

- Frozen pin batch: `tests/test_packaging_imports.py` and
  `tests/test_pypy_ci_contract.py` pass against the updated metadata with
  `kogwistar==0.8.14` installed.
- `poetry lock` re-resolves only the `kogwistar` entry to `0.8.14`.
- The release workflow confirms 0.2.33 is not already published and matches
  tag v0.2.33.
