# Rust Port Coarse Worklist

| Item | Status | Gate |
| --- | --- | --- |
| ADR and tracklists | DONE | Review |
| Cargo workspace | DONE | `cargo test` |
| Semantic-node model | DONE | Stable ID test |
| Text/Markdown parser | DONE | Unit tests |
| JSON CLI seam | DONE | CLI smoke |
| Page-index parity | PARTIAL | Provider-backed page-index path ships with retry, salvage and fallback; Azure and Codex bridge transports and a provider-backed golden fixture are still missing |
| Layerwise tree parity | DONE | Recursive provider, CUD, repair, commit-validation, dedupe and fallback tests |
| OCR provider parity | PARTIAL | Real provider runners (chat vision + KServe) and the Poppler rasterizer ship in the CLI; provider-backed golden fixtures are still missing |
| Workflow artifacts parity | DONE | Artifact schema suite |
| CI workflow | PARTIAL | Packaging version test stale; CI run 46258332056 failed on CPython 3.12-3.14 and PyPy 3.11 |

