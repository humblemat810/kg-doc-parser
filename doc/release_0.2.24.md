# KG Doc Parser 0.2.24

Release tag: `v0.2.24`

## Release status

This patch release publishes the provenance evidence adapters merged after
0.2.23 and aligns the Python, PyPy source-profile, exported requirements, and
Rust dependency surfaces with the released Kogwistar 0.8.4 package.

`graph-knowledge-doc-parser==0.2.24` requires `kogwistar==0.8.4`. This makes
the parser installable together with downstream applications that require the
same Core release; older parser releases pin incompatible Kogwistar versions.

## Included changes

- Add parser-owned provenance evidence adapters for exclusive Core references,
  source-map revision and digest pinning, unresolved revision mismatches, and
  typed multimodal source locators.
- Preserve the existing document URL shape while exposing the stronger Core
  reference and provenance contracts.
- Move the Python dependency, exported requirements, PyPy 3.11 CI checkout,
  Poetry lock, and Rust lock to Kogwistar 0.8.4.
- Retain the completed Rust parser-port surface and the existing known gaps;
  this release does not claim Python/Rust parity for Python-SDK-only OCR
  providers.

## Verification required before tagging

- Full parser CI passes on CPython 3.12-3.14 and PyPy 3.11.
- The release workflow confirms `0.2.24` is not already published and matches
  tag `v0.2.24`.
- Exactly one wheel and one source distribution build and pass `twine check`.
- Python package, lock, PyPy source-profile, and Rust runtime-smoke checks pass
  against Kogwistar 0.8.4.

This note records the intended release contents; publication is complete only
after the tag workflow and PyPI verification succeed.
