# Rust Port Coarse Worklist

| Item | Status | Gate |
| --- | --- | --- |
| ADR and tracklists | DONE | Review |
| Cargo workspace | DONE | `cargo test` |
| Semantic-node model | DONE | Stable ID test |
| Text/Markdown parser | DONE | Unit tests |
| JSON CLI seam | DONE | CLI smoke |
| Page-index parity | PARTIAL | Provider-backed page-index path ships for every Python mode with retry, salvage and fallback; provider-backed golden fixture exists (page_index_provider_assignments lane) |
| Layerwise tree parity | DONE | Recursive provider, CUD, repair, commit-validation, dedupe and fallback tests |
| OCR provider parity | PARTIAL | Real provider runners (chat vision + KServe) and the Poppler rasterizer ship in the CLI; provider-backed golden fixture exists (ocr_provider_artifacts lane) |
| Workflow artifacts parity | DONE | Artifact schema suite |
| Runtime orchestration | PARTIAL | Engines, design, step resolver and the ingest driver are ported and tested; the Kogwistar workflow runtime and its durable graph-engine wiring stay Python-only |
| Demo harness | PARTIAL | The Rust demo executes the ingest and records the run identity, status and canonical write; the Python server transports and Chroma-backed persistence stay Python-only |
| CI workflow | DONE | Parser CI runs 46416729493 and 46465978646 are green on every job |

