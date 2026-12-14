# KG Doc Parser 0.2.25

Release tag: `v0.2.25`

## Release status

This patch release aligns every parser-owned Core dependency surface with the
published Kogwistar 0.8.5 release. It does not change parser behavior,
document contracts, provenance adapters, or supported runtime profiles.

`graph-knowledge-doc-parser==0.2.25` requires `kogwistar==0.8.5`. This keeps
the parser, LLM-Wiki, and Obsidian Sink on one exact Core release instead of
leaving downstream dependency resolvers on conflicting Core pins.

## Included changes

- Move the Python package, exported requirements, Poetry lock, PyPy source
  profile, and Rust git dependencies to Kogwistar 0.8.5.
- Preserve the provenance evidence adapters and all existing parser contracts.
- Retain supported PyPy 3.11 and CPython 3.12-3.14 profiles.

## Verification required before tagging

- Packaging and PyPy dependency contract tests pass.
- Rust format, Clippy, and workspace tests pass against Kogwistar 0.8.5.
- Exactly one wheel and one source distribution build and pass `twine check`.
- The release workflow confirms `0.2.25` is not already published and matches
  tag `v0.2.25`.

This note records the intended release contents; publication is complete only
after the tag workflow and PyPI verification succeed.
