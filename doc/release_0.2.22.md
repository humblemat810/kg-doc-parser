# KG Doc Parser 0.2.22

Release tag: `v0.2.22`

## Release status

This patch release includes the Bonsai2 Rust ingestion integration smoke paths
merged in PR #58 and updates the parser's Python and Rust integrations to
Kogwistar 0.8.1. The Rust paths demonstrate selected cross-runtime and parsing
flows; they do not claim full production Rust parser support or full Python/Rust
feature parity. Do not tag or publish until the release CI, artifact build, and
compatibility checks pass.

## Included changes

- Add bounded Bonsai2 Rust ingestion smoke examples and the runtime smoke
  server path for validating mixed-runtime integration. These are prototype
  integration paths, not a general production parser service contract.
- Pin the Python package, PyPy source-profile checkout, and Rust Kogwistar
  crates to the released Kogwistar 0.8.1 version.
- Update packaging and CI contract tests to verify the 0.8.1 pins.
- Retain supported PyPy 3.11 and CPython 3.12-3.14 profiles.

## Verification required before tagging

- Full parser CI passes on CPython 3.12-3.14 and PyPy 3.11.
- Release artifacts build as exactly one wheel and one source distribution,
  and pass `twine check`.
- Python package, lock, PyPy source-profile, and Rust runtime-smoke checks pass
  against Kogwistar 0.8.1.
- The release workflow confirms `0.2.22` is not already published and matches
  tag `v0.2.22`.

This release note records the merged implementation and intended release
contents; it does not claim the release checks have passed yet.
