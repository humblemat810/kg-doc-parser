# KG Doc Parser 0.2.34

Release tag: `v0.2.34`

## Release status

This is a dependency-alignment release: the parser adopts `kogwistar==0.8.15`,
the core release that fixes lane message claims-only visibility under durable
namespaces (core PR #111):

- Since `e3294aec` (v0.8.12), durable `storage_ns` claims take first authority
  for lane namespace resolution and Python-backend reads compose namespace
  equality. But `LaneMessagingService._row_visible` still read the message
  node under the ambient/base namespace. Claims-only readers (no ambient
  scope — the contract used by llm-wiki's job dispatch) found the lane meta
  rows, then the visibility check found 0 nodes and silently dropped every
  row.
- `0.8.15` makes `_row_visible` wrap its `read.get_nodes` in
  `scoped_namespace`, mirroring the composition `find_messages` already
  applies. No data model, schema, wire format, or public API changes; no Rust
  change.

No parser behavior changes.

`graph-knowledge-doc-parser==0.2.34` requires `kogwistar==0.8.15`.

## Included changes

- Pin `kogwistar` to `0.8.15` in `pyproject.toml`, `poetry.lock`, and the
  exported `req.txt`.
- Check out the `v0.8.15` source profile in the PyPy CI lane
  (`.github/workflows/ci.yml`).
- Update the version-pinning contract tests
  (`tests/test_packaging_imports.py`, `tests/test_pypy_ci_contract.py`) to
  the new declared release and parser version.

## Verification

- Frozen pin batch: `tests/test_packaging_imports.py` and
  `tests/test_pypy_ci_contract.py` pass against the updated metadata with
  `kogwistar==0.8.15` installed.
- `poetry lock` re-resolves only the `kogwistar` entry to `0.8.15`.
- The release workflow confirms 0.2.34 is not already published and matches
  tag v0.2.34.
