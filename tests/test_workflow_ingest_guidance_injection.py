"""Frozen batch: advisory provider-guidance injection at every parser seam.

ADR curation-guideline step 3. Each prompt seam must satisfy two invariants:

1. With ``guidance=None`` (or blank) the system prompt is byte-identical to
   the pre-guidance baseline.
2. With guidance present the block is appended after a newline following the
   baseline system prompt, and nothing else changes.

The batch also pins the ``WorkflowProviderSettings.guidance`` contract:
default ``None`` and all four mode markers (dto/backend/frontend/llm).
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from layerwise_test_support import (
    _boundary_context,
    _boundary_cutpoint_payload,
    _parse_session,
    _parser_input_dict,
    _parser_source_map,
    _semantic_tree,
)
from page_index_provider_test_support import install_fake_page_index_chat

import kg_doc_parser.workflow_ingest.page_index as page_index_module
import kg_doc_parser.workflow_ingest.page_index_contracts as page_index_contracts_module
import kg_doc_parser.workflow_ingest.page_index_refinement as page_index_refinement_module
import kg_doc_parser.workflow_ingest.strategy as strategy_module
from kg_doc_parser.workflow_ingest import (
    BlockAssignment,
    BlockAssignmentBatch,
    ProviderEndpointConfig,
    WorkflowProviderSettings,
    parse_page_index_document,
)
from kg_doc_parser.workflow_ingest.layerwise_llm import build_layerwise_llm_callbacks
from kg_doc_parser.workflow_ingest.models import (
    CurrentLayerContext,
    CurrentLayerResult,
    LayerChildCandidate,
)
from kg_doc_parser.workflow_ingest.providers import apply_provider_guidance
from kg_doc_parser.workflow_ingest.semantics import HydratedTextPointer
from kg_doc_parser.workflow_ingest.strategy import (
    HARD_CODED_STRATEGY_PRIORITY,
    ParseStrategyAssessment,
    ParseStrategyTriage,
    build_llm_strategy_triage,
)

GUIDANCE = "Focus attention on concept entities and their relationships."

_CHILD_PROMPT = (
    "You are revising ONE semantic layer in an iterative document parsing workflow. "
    "Return only structured data matching CurrentLayerResult. "
    "Produce grounded immediate children for the supplied parents and preserve layerwise semantics."
)
_BOUNDARY_PROMPT = (
    "You are revising ONE semantic layer in an iterative document parsing workflow. "
    "Return only structured data matching LLMBoundaryProposalBatch. "
    "Propose grounded cutpoints only; the host will review and assemble the children. "
    "Each cutpoint must include cut_reason plus exact text_before_cut and text_after_cut anchors. "
    "Never omit either anchor; copy both from the selected legal candidate when candidate_id is used."
)
_REFINE_PROMPT = (
    "You are refining one ambiguous semantic cutpoint in a layered document parser. "
    "Return only structured data matching LLMBoundaryProposalBatch."
)
_TRIAGE_PROMPT = "You are a conservative parser-strategy triage classifier."
_ASSIGN_PROMPT = "You are a grounded page-index block assigner."
_EXCERPT_REFINE_PROMPT = "You are a grounded excerpt refiner."
_SUMMARY_PROMPT = "You are a conservative hierarchical summary editor."


def _layerwise_settings(guidance: str | None = None) -> WorkflowProviderSettings:
    return WorkflowProviderSettings(
        parser=ProviderEndpointConfig(provider="fake", model="fake-model"),
        guidance=guidance,
    )


def _page_index_settings(guidance: str | None = None) -> WorkflowProviderSettings:
    return WorkflowProviderSettings(
        parser=ProviderEndpointConfig(
            provider="ollama", model="fake", base_url="http://127.0.0.1:11434"
        ),
        guidance=guidance,
    )


def _expected(baseline: str, guidance: str | None) -> str:
    if guidance is None:
        return baseline
    return f"{baseline}\n{guidance.strip()}"


class _CapturingStructured:
    def __init__(self, owner: _CapturingChatModel) -> None:
        self._owner = owner

    def invoke(self, messages: Any) -> Any:
        self._owner.messages = messages
        response = self._owner.response
        if isinstance(response, Exception):
            raise response
        return response


class _CapturingChatModel:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.messages: Any = None

    def with_structured_output(self, schema: Any, include_raw: bool = True, **kwargs: Any) -> _CapturingStructured:
        del schema, include_raw, kwargs
        return _CapturingStructured(self)


def _install_layerwise_chat(monkeypatch: pytest.MonkeyPatch, response: Any) -> _CapturingChatModel:
    fake = _CapturingChatModel(response)
    monkeypatch.setattr(
        "kg_doc_parser.workflow_ingest.layerwise_llm.build_chat_model_for_role",
        lambda role, settings: fake,
    )
    return fake


def _child_response() -> CurrentLayerResult:
    return CurrentLayerResult(
        children=[
            LayerChildCandidate(
                node_id="doc|root|alpha",
                parent_node_id="doc|root",
                title="Alpha",
                node_type="TEXT_FLOW",
                total_content_pointers=[
                    HydratedTextPointer(
                        source_cluster_id="cluster-1",
                        start_char=0,
                        end_char=11,
                        verbatim_text="Alpha clause",
                    )
                ],
                expandable=False,
            ),
            LayerChildCandidate(
                node_id="doc|root|beta",
                parent_node_id="doc|root",
                title="Beta",
                node_type="TEXT_FLOW",
                total_content_pointers=[
                    HydratedTextPointer(
                        source_cluster_id="cluster-1",
                        start_char=14,
                        end_char=24,
                        verbatim_text="Beta clause",
                    )
                ],
                expandable=False,
            ),
        ],
        satisfied=True,
        reasoning_history=[],
    )


def _boundary_response() -> dict[str, Any]:
    return {
        "parsed": {
            "cutpoints": [
                _boundary_cutpoint_payload(
                    "Alpha clause. Beta clause.",
                    14,
                    boundary_kind="sentence",
                    confidence=0.92,
                    reason="sentence break",
                ),
            ],
            "satisfied": True,
            "reasoning_history": [],
            "review_rounds": 0,
        }
    }


def _ambiguous_boundary_response() -> dict[str, Any]:
    ambiguous_text = "Alpha clause. Beta clause. Alpha clause. Beta clause."
    return {
        "parsed": {
            "cutpoints": [
                _boundary_cutpoint_payload(
                    ambiguous_text,
                    13,
                    boundary_kind="semantic",
                    confidence=0.2,
                    reason="ambiguous start",
                ),
            ],
            "satisfied": True,
            "reasoning_history": [],
            "review_rounds": 0,
        }
    }


def _ambiguous_context() -> CurrentLayerContext:
    ambiguous_text = "Alpha clause. Beta clause. Alpha clause. Beta clause."
    return CurrentLayerContext(
        depth=0,
        parent_node_ids=["doc|root"],
        parent_titles=["Demo Doc"],
        parent_content_pointers_by_id={
            "doc|root": [
                HydratedTextPointer(
                    source_cluster_id="cluster-1",
                    start_char=0,
                    end_char=len(ambiguous_text) - 1,
                    verbatim_text=ambiguous_text,
                )
            ]
        },
        split_strategy="boundary_first",
        retry_count=0,
        max_retries=2,
    )


def _ambiguous_source_map() -> dict[str, dict[str, object]]:
    ambiguous_text = "Alpha clause. Beta clause. Alpha clause. Beta clause."
    return {
        "cluster-1": {
            "page_number": 1,
            "cluster_number": 1,
            "text": ambiguous_text,
        }
    }


def _run_child_seam(monkeypatch: pytest.MonkeyPatch, guidance: str | None) -> Any:
    fake = _install_layerwise_chat(monkeypatch, {"parsed": _child_response()})
    callbacks = build_layerwise_llm_callbacks(_layerwise_settings(guidance))
    result = callbacks["propose_layer_fn"](
        parser_source_map=_parser_source_map(),
        current_layer_context=_boundary_context(),
        semantic_tree=_semantic_tree(),
        split_strategy="excerpt_first",
        parser_input_dict=_parser_input_dict(),
        parse_session=_parse_session(),
    )
    assert result.metadata["proposal_source"] == "llm", result.metadata.get("proposal_failure_reason")
    return fake.messages


def _run_boundary_seam(monkeypatch: pytest.MonkeyPatch, guidance: str | None) -> Any:
    fake = _install_layerwise_chat(monkeypatch, _boundary_response())
    callbacks = build_layerwise_llm_callbacks(
        _layerwise_settings(guidance), proposal_mode="boundaries"
    )
    result = callbacks["propose_layer_fn"](
        parser_source_map=_parser_source_map(),
        current_layer_context=_boundary_context(),
        semantic_tree=_semantic_tree(),
        split_strategy="boundary_first",
        parser_input_dict=_parser_input_dict(),
        parse_session=_parse_session(),
    )
    assert result.metadata["proposal_mode"] == "boundaries"
    return fake.messages


def _run_refine_seam(monkeypatch: pytest.MonkeyPatch, guidance: str | None) -> Any:
    fake = _install_layerwise_chat(monkeypatch, _ambiguous_boundary_response())
    callbacks = build_layerwise_llm_callbacks(
        _layerwise_settings(guidance),
        proposal_mode="boundaries",
        boundary_refinement_rounds=1,
    )
    result = callbacks["propose_layer_fn"](
        parser_source_map=_ambiguous_source_map(),
        current_layer_context=_ambiguous_context(),
        semantic_tree=_semantic_tree(),
        split_strategy="boundary_first",
        parser_input_dict=_parser_input_dict(),
        parse_session=_parse_session(),
    )
    assert result.metadata["proposal_source"] == "fallback"
    return fake.messages


def _assessments() -> list[ParseStrategyAssessment]:
    return [
        ParseStrategyAssessment(
            strategy=strategy,
            advantages=[f"advantage of {strategy}"],
            limitations=[f"limitation of {strategy}"],
        )
        for strategy in HARD_CODED_STRATEGY_PRIORITY
    ]


def _run_triage_seam(monkeypatch: pytest.MonkeyPatch, guidance: str | None) -> list[Any]:
    captured: list[Any] = []

    class _Structured:
        def invoke(self, messages: Any) -> dict[str, Any]:
            captured.extend(messages)
            return {
                "parsed": ParseStrategyTriage(
                    selected_strategy="layer_excerpt",
                    confidence=0.9,
                    rationale="bounded evidence is available",
                    assessments=_assessments(),
                )
            }

    class _Chat:
        def with_structured_output(self, schema: Any, include_raw: bool = True) -> _Structured:
            del schema, include_raw
            return _Structured()

    monkeypatch.setattr(strategy_module, "build_chat_model_for_role", lambda *args, **kwargs: _Chat())
    triage = build_llm_strategy_triage(_layerwise_settings(guidance))
    decision = triage({"layer_depth": 2})
    assert decision.selected_strategy == "layer_excerpt"
    return captured


_PAGE_INDEX_RAW_TEXT = "# Root\n\nIntro paragraph.\n\n## Child\n\n- Term item\n"
_PAGE_INDEX_ASSIGNMENTS = BlockAssignmentBatch(
    assignments=[
        BlockAssignment(block_id="p0001-b001", parent_id=None, node_type="SECTION", title="Root"),
        BlockAssignment(block_id="p0001-b002", parent_id="p0001-b001", node_type="PARAGRAPH", title="Intro paragraph"),
        BlockAssignment(block_id="p0001-b003", parent_id="p0001-b001", node_type="SUBSECTION", title="Child"),
        BlockAssignment(block_id="p0001-b004", parent_id="p0001-b003", node_type="TERM", title="Term item"),
    ]
)


def _run_assignment_seam(monkeypatch: pytest.MonkeyPatch, guidance: str | None) -> list[Any]:
    captured: list[Any] = []
    install_fake_page_index_chat(
        monkeypatch,
        assignment_payload=_PAGE_INDEX_ASSIGNMENTS,
        capture_messages=captured,
    )
    result = parse_page_index_document(
        document_id="page-index-guidance-assignment",
        title="Page Index Document",
        raw_text=_PAGE_INDEX_RAW_TEXT,
        source_format="markdown",
        mode="ollama",
        provider_settings=_page_index_settings(guidance),
        refine_excerpts=False,
    )
    assert result.semantic_tree is not None
    return captured


def _block_specs() -> list[page_index_module.PageIndexBlockSpec]:
    return [
        page_index_module.PageIndexBlockSpec(
            title="Root",
            node_type="SECTION",
            excerpt="# Root",
            child_nodes=[
                page_index_module.PageIndexBlockSpec(
                    title="Intro paragraph",
                    node_type="PARAGRAPH",
                    excerpt="Intro paragraph.",
                    child_nodes=[],
                )
            ],
        )
    ]


def _run_excerpt_refine_seam(monkeypatch: pytest.MonkeyPatch, guidance: str | None) -> list[Any]:
    captured: list[Any] = []
    refinement = page_index_contracts_module.ExcerptRefinementBatch(
        suggestions=[
            page_index_contracts_module.ExcerptRefinementSuggestion(
                path_id="0.0", excerpt="Intro paragraph"
            ),
        ]
    )
    install_fake_page_index_chat(
        monkeypatch,
        assignment_payload=BlockAssignmentBatch(assignments=[]),
        refinement_payload=refinement,
        capture_messages=captured,
    )
    page_index_refinement_module.refine_page_index_block_excerpts(
        block_specs=_block_specs(),
        page_text=_PAGE_INDEX_RAW_TEXT,
        page_number=1,
        unit_id="page-1",
        provider_settings=_page_index_settings(guidance),
    )
    return captured


def _run_summary_seam(monkeypatch: pytest.MonkeyPatch, guidance: str | None) -> list[Any]:
    captured: list[Any] = []

    class _SummaryStructured:
        def invoke(self, messages: list[Any]) -> dict[str, Any]:
            captured.extend(messages)
            prompt = str(messages[-1].content)
            entries = json.loads(prompt.split("Blocks: ", 1)[1])
            return {
                "parsed": page_index_module.HierarchicalSummaryBatch(
                    assignments=[
                        page_index_module.HierarchicalSummaryAssignment(
                            path_id=str(entry["path_id"]),
                            summary=f"summary-{entry['path_id']}",
                        )
                        for entry in entries
                    ]
                )
            }

    class _SummaryChat:
        def with_structured_output(
            self, schema: Any, include_raw: bool = True, **kwargs: Any
        ) -> _SummaryStructured:
            del schema, include_raw, kwargs
            return _SummaryStructured()

    monkeypatch.setattr(
        page_index_refinement_module,
        "build_chat_model_for_role",
        lambda *args, **kwargs: _SummaryChat(),
    )
    page_index_refinement_module.refine_page_index_summaries_hierarchically(
        block_specs=_block_specs(),
        page_number=1,
        provider_settings=_page_index_settings(guidance),
    )
    return captured


# --- helper contract ---------------------------------------------------------


def test_apply_provider_guidance_none_is_byte_identical() -> None:
    assert apply_provider_guidance("baseline prompt", None) == "baseline prompt"


def test_apply_provider_guidance_blank_is_byte_identical() -> None:
    assert apply_provider_guidance("baseline prompt", "   \n  ") == "baseline prompt"


def test_apply_provider_guidance_appends_stripped_block_after_newline() -> None:
    assert (
        apply_provider_guidance("baseline prompt", f"  {GUIDANCE}  ")
        == f"baseline prompt\n{GUIDANCE}"
    )


# --- layerwise child-proposal seam -------------------------------------------


def test_layerwise_child_prompt_unchanged_without_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages = _run_child_seam(monkeypatch, None)
    assert messages[0][1] == _CHILD_PROMPT


def test_layerwise_child_prompt_appends_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages = _run_child_seam(monkeypatch, GUIDANCE)
    assert messages[0][1] == _expected(_CHILD_PROMPT, GUIDANCE)


# --- layerwise boundary-proposal seam ----------------------------------------


def test_layerwise_boundary_prompt_unchanged_without_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages = _run_boundary_seam(monkeypatch, None)
    assert messages[0][1] == _BOUNDARY_PROMPT


def test_layerwise_boundary_prompt_appends_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages = _run_boundary_seam(monkeypatch, GUIDANCE)
    assert messages[0][1] == _expected(_BOUNDARY_PROMPT, GUIDANCE)


# --- layerwise refinement seam ------------------------------------------------


def test_layerwise_refinement_prompt_unchanged_without_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages = _run_refine_seam(monkeypatch, None)
    assert messages[0][1] == _REFINE_PROMPT


def test_layerwise_refinement_prompt_appends_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages = _run_refine_seam(monkeypatch, GUIDANCE)
    assert messages[0][1] == _expected(_REFINE_PROMPT, GUIDANCE)


# --- strategy triage seam ------------------------------------------------------


def test_triage_prompt_unchanged_without_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _run_triage_seam(monkeypatch, None)
    assert captured[0].content == _TRIAGE_PROMPT


def test_triage_prompt_appends_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _run_triage_seam(monkeypatch, GUIDANCE)
    assert captured[0].content == _expected(_TRIAGE_PROMPT, GUIDANCE)


# --- page-index assignment seam ------------------------------------------------


def test_page_index_assignment_prompt_unchanged_without_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _run_assignment_seam(monkeypatch, None)
    assert captured[0].content == _ASSIGN_PROMPT


def test_page_index_assignment_prompt_appends_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _run_assignment_seam(monkeypatch, GUIDANCE)
    assert captured[0].content == _expected(_ASSIGN_PROMPT, GUIDANCE)


# --- page-index excerpt-refinement seam ---------------------------------------


def test_page_index_excerpt_refinement_prompt_unchanged_without_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _run_excerpt_refine_seam(monkeypatch, None)
    assert captured[0].content == _EXCERPT_REFINE_PROMPT


def test_page_index_excerpt_refinement_prompt_appends_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _run_excerpt_refine_seam(monkeypatch, GUIDANCE)
    assert captured[0].content == _expected(_EXCERPT_REFINE_PROMPT, GUIDANCE)


# --- page-index hierarchical-summary seam -------------------------------------


def test_page_index_summary_prompt_unchanged_without_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _run_summary_seam(monkeypatch, None)
    assert captured[0].content == _SUMMARY_PROMPT


def test_page_index_summary_prompt_appends_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _run_summary_seam(monkeypatch, GUIDANCE)
    assert captured[0].content == _expected(_SUMMARY_PROMPT, GUIDANCE)


# --- settings contract ---------------------------------------------------------


def test_guidance_field_defaults_none_and_carries_all_mode_markers() -> None:
    fields = WorkflowProviderSettings.model_fields
    assert "guidance" in fields
    assert fields["guidance"].default is None
    markers = [type(marker).__name__ for marker in fields["guidance"].metadata]
    assert markers == ["DtoField", "BackendField", "FrontendField", "LLMField"]
    assert _layerwise_settings().guidance is None
    assert _layerwise_settings(GUIDANCE).guidance == GUIDANCE
