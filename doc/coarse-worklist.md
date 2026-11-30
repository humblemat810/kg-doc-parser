# Rust Port Coarse Worklist

| Item | Status | Gate |
| --- | --- | --- |
| ADR and tracklists | DONE | Review |
| Cargo workspace | DONE | `cargo test` |
| Semantic-node model | DONE | Stable ID test |
| Text/Markdown parser | DONE | Unit tests |
| JSON CLI seam | DONE | CLI smoke |
| Page-index parity | PARTIAL | Provider-backed page-index path ships for every Python mode with retry, salvage and fallback; a provider-backed golden fixture is still missing |
| Layerwise tree parity | DONE | Recursive provider, CUD, repair, commit-validation, dedupe and fallback tests |
| OCR provider parity | PARTIAL | Real provider runners (chat vision + KServe) and the Poppler rasterizer ship in the CLI; provider-backed golden fixtures are still missing |
| Workflow artifacts parity | DONE | Artifact schema suite |
| Runtime orchestration | PARTIAL | Engines, design, step resolver and the ingest driver are ported and tested; the Kogwistar workflow runtime and its durable graph-engine wiring stay Python-only |
| Demo harness | PARTIAL | The Rust demo executes the ingest and records the run identity, status and canonical write; the Python server transports and Chroma-backed persistence stay Python-only |
| CI workflow | PARTIAL | Packaging version test stale; CI run 46258332056 failed on CPython 3.12-3.14 and PyPy 3.11 |

