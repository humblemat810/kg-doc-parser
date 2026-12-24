# KG Doc Parser 0.2.31

Release tag: `v0.2.31`

## Release status

This feature release lands the parser side of the ADR curation-guideline
rollout: advisory provider guidance injection at the parse prompt seams
(llm-wiki ADR step 3). Guidance is plain data resolved by the host layer
with a `None` default; it biases extraction attention only and never
touches validation, grounding, span repair, or schemas (never-validate
rule). No dependency pins changed; the release stays on
`kogwistar==0.8.9`.

`graph-knowledge-doc-parser==0.2.31` requires `kogwistar==0.8.9`.

## Included changes

- Add `WorkflowProviderSettings.guidance` (default `None`; structured
  dto/backend/frontend/llm markers) and `apply_provider_guidance()` in
  `kg_doc_parser/workflow_ingest/providers.py`.
- Wire guidance into all seven prompt seams: layerwise child proposal,
  boundary proposal, and refine; strategy triage; page-index assignment;
  excerpt refinement; and summary refinement.
- `None` or blank guidance leaves system prompts byte-identical, so hosts
  that do not opt in observe no behavioral change.
- Add the frozen injection batch
  `tests/test_workflow_ingest_guidance_injection.py` (18 tests).

## Verification

- Frozen batch: `tests/test_workflow_ingest_guidance_injection.py`,
  18/18 passing.
- Regression recorded at the feature commit: 258 passed, 10 skipped; the
  single `[parser-openai]` failure is pre-existing environment credential
  drift (reproduces at baseline without these changes).
- `tests/test_packaging_imports.py` version and CI-pin assertions pass
  against the updated metadata.
- The release workflow confirms 0.2.31 is not already published and
  matches tag v0.2.31.
