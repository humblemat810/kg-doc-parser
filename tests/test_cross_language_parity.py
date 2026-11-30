from __future__ import annotations

import json
from pathlib import Path

import pytest
from kogwistar.runtime.contract import WorkflowEdgeInfo

from kg_doc_parser.semantic_document_splitting_layerwise_edits import (
    SemanticNode,
    semantic_tree_to_kge_payload,
)
from kg_doc_parser.semantic_indexing_contracts import (
    batch_nodes,
    default_token_estimate,
    json_compact,
    render_nodes_payload,
)
from kg_doc_parser.semantic_pointer_matching import (
    all_exact_occurrences,
    best_occurrence_by_proximity,
    safe_slice,
    soft_exact_positions,
    whitespace_collapse,
)
from kg_doc_parser.semantic_source_text import source_map_entry_text
from kg_doc_parser.workflow_ingest.design import build_ingest_workflow_design
from kg_doc_parser.workflow_ingest.document_grouping import (
    GroupProposal,
    group_node_id,
    grouping_policy_identity,
)
from kg_doc_parser.workflow_ingest.document_models import (
    AdaptiveGroupingPolicy,
    BoundingBox,
    SourceLocation,
)
from kg_doc_parser.workflow_ingest.ocr_artifacts import artifact_schema_error
from kg_doc_parser.workflow_ingest.ocr_page_runner import _coerce_ocr_response
from kg_doc_parser.workflow_ingest.ocr_pdf_rendering import (
    _builtin_pdf_rasterizer_configuration,
)
from kg_doc_parser.workflow_ingest.ocr_providers import list_ocr_provider_capabilities
from kg_doc_parser.workflow_ingest.ocr_quality_policy import ocr_artifact_quality_error
from kg_doc_parser.workflow_ingest.page_index import _heuristic_page_outline
from kg_doc_parser.workflow_ingest.page_index_candidates import (
    _assemble_page_index_blocks,
    _extract_candidate_blocks,
)
from kg_doc_parser.workflow_ingest.page_index_classification import _classify_block
from kg_doc_parser.workflow_ingest.page_index_contracts import BlockAssignment
from kg_doc_parser.workflow_ingest.page_index_source_text import _split_pages
from kg_doc_parser.workflow_ingest.page_index_tree import page_index_normalize_text
from kg_doc_parser.workflow_ingest.parser_core_session import source_map_fingerprint
from kg_doc_parser.workflow_ingest.service import workflow_predicates

pytestmark = pytest.mark.ci


FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "rust"
    / "crates"
    / "kg-doc-parser"
    / "tests"
    / "fixtures"
    / "semantic_contracts.json"
)


def test_source_map_entry_text_matches_rust() -> None:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for case in payload["source_map_entry_text"]:
        assert source_map_entry_text(case["entry"]) == case["expected"]


def test_page_index_split_pages_matches_rust() -> None:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for case in payload["page_index_split_pages"]:
        assert _split_pages(case["raw_text"]) == case["expected"]


def test_page_index_classify_blocks_matches_rust() -> None:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for case in payload["page_index_classify_blocks"]:
        options = case["options"]
        actual = _classify_block(
            case["text"],
            case["start_char"],
            case["end_char"],
            source_format=options["source_format"],
            is_first=options.get("is_first", False),
        )
        expected = case["expected"]
        assert actual.node_type == expected["node_type"]
        assert actual.title == expected["title"]
        assert actual.kind_hint == expected["kind_hint"]
        assert actual.heading_level == expected.get("heading_level")


def test_page_index_heuristic_outlines_match_rust() -> None:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for case in payload["page_index_outlines"]:
        specs, diagnostics = _heuristic_page_outline(
            case["page_text"],
            page_number=case["page_number"],
            source_format=case["source_format"],
        )
        assert [spec.model_dump(mode="json") for spec in specs] == case["expected_block_specs"]
        assert diagnostics == case["expected_diagnostics"]


def test_pointer_matching_contracts_match_rust() -> None:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))["pointer_matching"]
    for case in payload["safe_slice"]:
        assert safe_slice(case["text"], case["start"], case["end_inclusive"]) == case["expected"]
    for case in payload["all_exact_occurrences"]:
        assert [
            list(span)
            for span in all_exact_occurrences(case["haystack"], case["needle"])
        ] == case["expected"]
    for case in payload["best_occurrence_by_proximity"]:
        assert (
            list(
                best_occurrence_by_proximity(
                    [tuple(span) for span in case["occurrences"]],
                    case["proposed_start"],
                )
                or ()
            )
            == case["expected"]
        )
    for case in payload["whitespace_collapse"]:
        assert whitespace_collapse(case["text"]) == case["expected"]
    for case in payload["soft_exact_positions"]:
        spans, diagnostic = soft_exact_positions(
            case["source_text"],
            case["verbatim"],
            fuzzy_threshold=None,
        )
        assert [list(span) for span in spans] == case["expected"]
        assert diagnostic == case["diagnostic"]
    for case in payload["soft_exact_positions_fuzzy"]:
        spans, diagnostic = soft_exact_positions(
            case["source_text"],
            case["verbatim"],
            fuzzy_threshold=case["fuzzy_threshold"],
            fuzzy_len_stretch=case["fuzzy_len_stretch"],
            fuzzy_stride_frac=case["fuzzy_stride_frac"],
        )
        assert [list(span) for span in spans] == case["expected"]
        assert diagnostic == case["diagnostic"]


def test_ocr_artifact_schema_errors_match_rust() -> None:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for case in payload["ocr_artifact_schema"]:
        assert artifact_schema_error(case) == case["expected"]


def test_ocr_artifact_quality_errors_match_rust() -> None:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for case in payload["ocr_artifact_quality"]:
        assert ocr_artifact_quality_error(case["payload"]) == case["expected"]


def test_service_workflow_predicates_match_rust() -> None:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    predicates = workflow_predicates()
    for case in payload["service_workflow_predicates"]:
        assert predicates[case["name"]](
            WorkflowEdgeInfo(**case["edge"]),
            case["state"],
            None,
        ) == case["expected"]


def test_page_index_normalize_text_matches_rust() -> None:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for case in payload["page_index_normalize_text"]:
        assert page_index_normalize_text(case["text"]) == case["expected"]


def test_source_map_fingerprint_matches_rust() -> None:
    source_map = {
        "z": {"text": "second"},
        "a": {"text": "first"},
    }
    fingerprint = source_map_fingerprint(source_map)
    assert len(fingerprint) == 64
    assert fingerprint == source_map_fingerprint(
        {
            "a": {"text": "first"},
            "z": {"text": "second"},
        }
    )


def test_ocr_provider_inventory_shape_matches_rust() -> None:
    capabilities = list_ocr_provider_capabilities()
    assert len(capabilities) == 19
    assert capabilities[0].provider == "docling"
    assert capabilities[6].provider == "rapidocr"
    assert capabilities[8].provider == "bonsai"


def test_document_model_validation_matches_rust() -> None:
    bounding_box = BoundingBox(
        x0=0.0,
        y0=0.0,
        x1=1.0,
        y1=1.0,
        coordinate_system="relative",
    )
    assert bounding_box.x0 < bounding_box.x1
    assert bounding_box.y0 < bounding_box.y1
    assert all(0.0 <= value <= 1.0 for value in (bounding_box.x0, bounding_box.x1))
    source_location = SourceLocation(
        page_index=1,
        printed_page_label="1",
        bbox=bounding_box,
        accuracy="region",
    )
    assert source_location.page_index == 1
    assert source_location.bbox is not None
    assert source_location.accuracy == "region"


def test_document_grouping_identities_match_rust() -> None:
    policy = AdaptiveGroupingPolicy()
    proposal = GroupProposal(kind="section", members=("a", "b"))
    identity = grouping_policy_identity(
        policy_version="grouping-v1",
        policy=policy,
        proposer_fingerprint="proposer",
        summary_fingerprint="summary",
    )
    assert len(identity) == len("grouping-v1:adaptive-") + 16
    assert identity == grouping_policy_identity(
        policy_version="grouping-v1",
        policy=policy,
        proposer_fingerprint="proposer",
        summary_fingerprint="summary",
    )
    node_id = group_node_id(
        document_id="doc",
        grouping_policy_version="grouping-v1",
        proposal=proposal,
    )
    assert len(node_id) == len("merge:") + 24
    assert node_id == group_node_id(
        document_id="doc",
        grouping_policy_version="grouping-v1",
        proposal=proposal,
    )


def test_semantic_tree_kge_export_matches_rust() -> None:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for case in payload["semantic_tree_kge_export"]:
        tree = SemanticNode.model_validate(case["tree"])
        actual = semantic_tree_to_kge_payload(
            tree,
            parser_source_map=case["parser_source_map"],
            doc_id=case["doc_id"],
            insertion_method=case["insertion_method"],
        )
        assert actual == case["expected"]


def test_page_index_candidate_extraction_matches_rust() -> None:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for case in payload["page_index_candidates"]:
        candidates = _extract_candidate_blocks(
            case["page_text"],
            page_number=case["page_number"],
            source_format=case["source_format"],
        )
        assert [candidate.text for candidate in candidates] == case["expected_texts"]
        assert [candidate.kind_hint for candidate in candidates] == case["expected_kinds"]


def test_semantic_indexing_contracts_match_rust() -> None:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for case in payload["default_token_estimate"]:
        assert default_token_estimate(case["text"]) == case["expected"]
    for case in payload["render_nodes_payload"]:
        assert render_nodes_payload(case["nodes"]) == case["expected"]
    for case in payload["batch_nodes"]:
        assert (
            list(
                batch_nodes(
                    case["items"],
                    max_nodes=case["max_nodes"],
                    max_input_tokens=None,
                    base_prompt_tokens=case["base_prompt_tokens"],
                    per_node_overhead_tokens=case["per_node_overhead_tokens"],
                    render_item_for_estimate=json_compact,
                )
            )
            == case["expected"]
        )


def test_ocr_provider_artifacts_match_rust() -> None:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for case in payload["ocr_provider_artifacts"]:
        response = _coerce_ocr_response(case["artifact"])
        actual = {
            "clusters": [
                {
                    "text": cluster.text,
                    "cluster_number": cluster.cluster_number,
                }
                for cluster in response.OCR_text_clusters
            ],
            "non_text_objects": len(response.non_text_objects),
        }
        assert actual == case["expected"]


def test_page_index_provider_assignments_match_rust() -> None:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for case in payload["page_index_provider_assignments"]:
        candidates = _extract_candidate_blocks(
            case["page_text"],
            page_number=case["page_number"],
            source_format=case["source_format"],
        )
        assignments = [
            BlockAssignment.model_validate(item)
            for item in case["provider_response"]["assignments"]
        ]
        specs = _assemble_page_index_blocks(
            candidates=candidates,
            assignments=assignments,
        )
        actual = [
            {
                "title": spec.title,
                "node_type": spec.node_type,
                "excerpt": spec.excerpt,
                "summary": spec.summary,
                "child_count": len(spec.child_nodes),
            }
            for spec in specs
        ]
        assert actual == case["expected"]


def test_ingest_workflow_design_matches_rust() -> None:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    expected = payload["ingest_workflow_design"]
    nodes, edges = build_ingest_workflow_design("kg_doc_parser.ingest.v1")
    actual_nodes = [
        {
            "suffix": node.safe_get_id().split("|")[-1],
            "op": node.op,
            "start": bool(node.start),
            "terminal": bool(node.terminal),
        }
        for node in nodes
    ]
    actual_edges = [
        {
            "src": edge.source_ids[0].split("|")[-1],
            "dst": edge.target_ids[0].split("|")[-1],
            "predicate": edge.metadata.get("wf_predicate"),
        }
        for edge in edges
    ]
    assert actual_nodes == expected["nodes"]
    assert actual_edges == expected["edges"]


def test_pdf_rasterizer_configuration_matches_rust() -> None:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    expected = payload["pdf_rasterizer_configuration"]
    configuration = json.loads(_builtin_pdf_rasterizer_configuration())
    assert configuration["dpi"] == expected["dpi"]
    assert configuration["fmt"] == expected["fmt"]
    assert configuration["rotation"] == expected["rotation"]


def test_demo_summary_keys_match_rust() -> None:
    from kg_doc_parser.workflow_ingest.demo_harness import (
        DemoHarnessArtifacts,
        DemoHarnessConfig,
        demo_summary_payload,
    )

    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    expected = payload["demo_summary_keys"]["keys"]
    config = DemoHarnessConfig(output_dir=Path("demo"))
    artifacts = DemoHarnessArtifacts(
        output_dir=Path("demo"),
        probe_path=Path("demo/probe-events.jsonl"),
        summary_path=Path("demo/demo-summary.json"),
        cache_dir=Path("demo/llm-cache"),
        engine_dir=Path("demo/engines"),
        server_data_dir=Path("demo/server-data"),
        run_id="run-demo-doc-abc123",
        status="succeeded",
        canonical_write_confirmed=True,
        persistence_mode="single_stage",
        kg_authority="kg-doc-parser-rust-runtime",
    )
    summary = demo_summary_payload(
        artifacts=artifacts,
        config=config,
        proposal_mode="children",
    )
    assert sorted(summary) == expected
