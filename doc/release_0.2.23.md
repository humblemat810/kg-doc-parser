# KG Doc Parser 0.2.23

Release tag: `v0.2.23`

## Release status

This patch release ships the completed Rust port tracklist (M-A through M-E) and
moves both the Python and Rust Kogwistar dependencies onto the released
Kogwistar 0.8.2 version. The Rust paths implement the parser-owned page-index
provider dispatch, real OCR provider runners, PDF rasterization and ingest
runtime orchestration; they do not claim a standalone production parser
service or full Python/Rust feature parity. Do not tag or publish until the
release CI, artifact build, and compatibility checks pass.

The `v0.2.23` tag was previously cut on a commit that still declared version
0.2.22, so its release workflow rejected the release and nothing was published
to PyPI under this version. This release reuses the number; the stale tag is
replaced by the tag for this release commit.

## Included changes

- Page-index provider dispatch in Rust across the fake, ollama, openai, azure,
  gemini, vertex and codex modes, with the assignment prompt and JSON contract
  decode, whole-page assignment validation, assembled-tree structure
  validation, bounded assignment retry, structure retry, branch-local salvage
  and deterministic fallback diagnostics.
- Real OCR provider runners in Rust for bonsai, openai, azure, ollama, gemini,
  vertex and anthropic chat-vision requests plus KServe v2 infer, with
  provider-default API-key environment resolution, structured OCR artifact
  normalization, and explicit errors for Python-SDK-only providers.
- Poppler `pdftoppm` PDF rasterization in Rust at fixed DPI, with a
  configuration fingerprint, numeric page ordering, and an explicit
  missing-backend error.
- Rust ingest runtime orchestration: the three default engines, the ingest
  workflow design, the step resolver, the durable run record, canonical graph
  persistence, and Chroma-backed persistence through the Kogwistar
  `ChromaStoreConfig`.
- Rust native-executor attestation recorded on ingest completion through the
  Kogwistar runtime and contracts crates.
- Twenty-one Python/Rust cross-language parity selectors covering source maps,
  page-index classification and assembly, pointer matching, OCR artifact
  schemas and quality, workflow design and service predicates, provider
  transports, PDF rasterizer configuration, and the demo summary contract.
- Kogwistar dependency moved to 0.8.2 on both surfaces: the published Python
  package, the PyPy source-profile checkout, the exported requirements, and
  the Rust crates. The Rust lock now resolves the moved `v0.8.2` tag, so the
  parser builds against the current core, including the Rust OCR batch runner
  and the OCR execution security hardening.
- Parser-owned runtime boundary made explicit in the OCR modules: Kogwistar
  core supplies reusable rendering and batching primitives, while OCR
  application models, provider-specific execution such as Gemini, and the
  provider dispatch path stay owned by the parser.
- Retain supported PyPy 3.11 and CPython 3.12-3.14 profiles.

## Known gaps

- The OCR provider registry is partial by design: Docling, RapidOCR and
  EasyOCR are Python-SDK-only and remain Python-only, as does the
  process-local custom provider registry.
- The Rust PDF rasterizer does not implement the content-addressed
  render-manifest cache.
- Live provider calls are excluded from CI because the suite runs without
  network access or provider credentials; the request shapes, response
  decoding and API-key resolution are covered instead.

## Verification required before tagging

- Full parser CI passes on CPython 3.12-3.14 and PyPy 3.11.
- Release artifacts build as exactly one wheel and one source distribution,
  and pass `twine check`.
- Python package, lock, PyPy source-profile, and Rust runtime-smoke checks pass
  against Kogwistar 0.8.2.
- The release workflow confirms `0.2.23` is not already published and matches
  tag `v0.2.23`.

This release note records the merged implementation and intended release
contents; it does not claim the release checks have passed yet.
