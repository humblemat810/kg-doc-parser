# Rust Port Coarse Worklist

| Item | Status | Gate |
| --- | --- | --- |
| ADR and tracklists | DONE | Review |
| Cargo workspace | DONE | `cargo test` |
| Semantic-node model | DONE | Stable ID test |
| Text/Markdown parser | DONE | Unit tests |
| JSON CLI seam | DONE | CLI smoke |
| Page-index parity | DONE | Provider-backed page-index path ships for every Python mode (fake/ollama/openai/azure/gemini/vertex/codex) with retry, salvage and fallback diagnostics; provider-backed golden fixture exists (page_index_provider_assignments lane) |
| Layerwise tree parity | DONE | Recursive provider, CUD, repair, commit-validation, dedupe and fallback tests |
| OCR provider parity | DONE | Real provider runners (chat vision bonsai/ollama/kserve) and the Poppler pdftoppm rasterizer ship in the CLI; provider-backed golden fixture exists (ocr_provider_artifacts lane) |
| Workflow artifacts parity | DONE | Artifact schema suite |
| Runtime orchestration | DONE | Engines, design, step resolver and the ingest driver are ported and tested; kogwistar-runtime/engine are ADR-015 recorded-transition reducers (not a general workflow runtime), so the Rust runtime owns parser-side orchestration by design |
| Demo harness | DONE | Rust demo executes the ingest and records run identity, status and canonical write; server transports (TestClient/SubprocessHttp/ExternalHttp) and ChromaStoreConfig-backed persistence wired in Rust |
| CI workflow | DONE | Parser CI runs 46416729493 and 46465978646 are green on every job |
