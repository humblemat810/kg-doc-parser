# KG Doc Parser 0.2.26

Release tag: `v0.2.26`

## Release status

This patch release aligns parser-owned Python and Rust dependency surfaces with
the published Kogwistar 0.8.6 release. It does not change parser behavior,
document contracts, provenance adapters, or supported runtime profiles.

`graph-knowledge-doc-parser==0.2.26` requires `kogwistar==0.8.6`. This adopts
the ACL scope-matching fix while keeping the parser and its downstream packages
on one exact Core release.

## Included changes

- Move the Python package, exported requirements, Poetry lock, PyPy source
  profile, and Rust git dependencies to Kogwistar 0.8.6.
- Preserve parser contracts, provenance evidence adapters, and runtime profiles.
- Retain PyPy 3.11 and CPython 3.12-3.14 support.

## Verification

- Packaging and PyPy dependency contract tests pass.
- Rust formatting, Clippy, and workspace tests pass against Kogwistar 0.8.6.
- The release workflow confirms `0.2.26` is not already published and matches
  tag `v0.2.26`.
