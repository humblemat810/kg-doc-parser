# KG Doc Parser 0.2.32

Release tag: `v0.2.32`

## Release status

This is a dependency-alignment release: the parser adopts `kogwistar==0.8.12`,
the core release that scopes Python-backend reads and lane messaging by
namespace (core PR #108). No parser behavior changes; the previous release
`0.2.31` shipped on `kogwistar==0.8.9`, which left downstream hosts that
require `kogwistar>=0.8.12` (llm-wiki 0.7.26) unable to resolve the parser
from PyPI.

`graph-knowledge-doc-parser==0.2.32` requires `kogwistar==0.8.12`.

## Included changes

- Pin `kogwistar` to `0.8.12` in `pyproject.toml`, `poetry.lock`, and the
  exported `req.txt`.
- Check out the `v0.8.12` source profile in the PyPy CI lane
  (`.github/workflows/ci.yml`).
- Update the version-pinning contract tests
  (`tests/test_packaging_imports.py`, `tests/test_pypy_ci_contract.py`) to
  the new declared release and parser version.

## Verification

- Frozen pin batch: `tests/test_packaging_imports.py` and
  `tests/test_pypy_ci_contract.py` pass against the updated metadata with
  `kogwistar==0.8.12` installed.
- `poetry lock` re-resolves only the `kogwistar` entry to `0.8.12`.
- The release workflow confirms 0.2.32 is not already published and
  matches tag v0.2.32.
