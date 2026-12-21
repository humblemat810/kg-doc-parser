"""Graph projection contracts for hierarchical PageIndex trees."""

from __future__ import annotations

import pytest
from typing import cast

from kg_doc_parser.workflow_ingest.semantics import (
    HydratedTextPointer,
    SemanticNode,
    semantic_tree_to_kge_payload,
)

pytestmark = [pytest.mark.workflow, pytest.mark.ci]


def test_graph_export_consumes_hierarchy_for_identical_source_evidence() -> None:
    source_text = "alpha beta gamma delta"
    source_map = {"unit": {"text": source_text}}
    spans = {
        name: HydratedTextPointer(
            source_cluster_id="unit",
            start_char=start,
            end_char=end,
            verbatim_text=source_text[start : end + 1],
        )
        for name, start, end in (
            ("alpha", 0, 4),
            ("beta", 6, 9),
            ("gamma", 11, 15),
            ("delta", 17, 21),
        )
    }

    def _tree(first_group: tuple[str, str], second_group: tuple[str, str]) -> SemanticNode:
        leaves = {
            name: SemanticNode(
                node_id=name,
                parent_id="group-a" if name in first_group else "group-b",
                title=name,
                total_content_pointers=[spans[name]],
                level_from_root=2,
            )
            for name in spans
        }
        return SemanticNode(
            node_id="root",
            title="Root",
            node_type="DOCUMENT_ROOT",
            child_nodes=[
                SemanticNode(
                    node_id="group-a",
                    parent_id="root",
                    title="First group",
                    level_from_root=1,
                    child_nodes=[leaves[name] for name in first_group],
                ),
                SemanticNode(
                    node_id="group-b",
                    parent_id="root",
                    title="Second group",
                    level_from_root=1,
                    child_nodes=[leaves[name] for name in second_group],
                ),
            ],
        )

    first = semantic_tree_to_kge_payload(
        _tree(("alpha", "beta"), ("gamma", "delta")),
        doc_id="hierarchy-metamorphic",
        parser_source_map=source_map,
    )
    second = semantic_tree_to_kge_payload(
        _tree(("alpha", "gamma"), ("beta", "delta")),
        doc_id="hierarchy-metamorphic",
        parser_source_map=source_map,
    )

    def _parent_child_pairs(payload: dict[str, object]) -> set[tuple[str, str]]:
        edges = payload["edges"]
        assert isinstance(edges, list)
        return {
            (str(edge["source_ids"][0]), str(edge["target_ids"][0]))
            for edge in edges
            if isinstance(edge, dict)
        }

    first_pairs = _parent_child_pairs(first)
    second_pairs = _parent_child_pairs(second)
    assert first_pairs != second_pairs
    assert ("group-a", "alpha") in first_pairs
    assert ("group-a", "gamma") in second_pairs


def test_graph_export_preserves_mixed_multimodal_sibling_reading_order() -> None:
    source = "FIGURECAPTIONTABLEBODY"
    ordered_items = (
        ("figure", "FIGURE", 0, 6, "image_region"),
        ("caption", "CAPTION", 6, 13, "ocr_text"),
        ("table", "TABLE", 13, 18, "table"),
        ("body", "BODY", 18, 22, "ocr_text"),
    )
    children = [
        SemanticNode(
            node_id=node_id,
            parent_id="root",
            title=title,
            node_type="TEXT" if modality == "ocr_text" else "NON_TEXT",
            total_content_pointers=[
                HydratedTextPointer(
                    source_cluster_id="page-1",
                    start_char=start,
                    end_char=end - 1,
                    verbatim_text=source[start:end],
                )
            ],
            metadata={"modality": modality},
        )
        for node_id, title, start, end, modality in ordered_items
    ]
    root = SemanticNode(
        node_id="root",
        title="Document",
        node_type="DOCUMENT_ROOT",
        child_nodes=children,
    )

    payload = semantic_tree_to_kge_payload(
        root,
        doc_id="multimodal-order",
        parser_source_map={"page-1": {"text": source}},
    )

    edges = payload["edges"]
    nodes = payload["nodes"]
    assert isinstance(edges, list)
    assert isinstance(nodes, list)
    assert [edge["target_ids"][0] for edge in edges] == [
        "figure",
        "caption",
        "table",
        "body",
    ]
    assert [node["id"] for node in nodes] == [
        "root",
        "figure",
        "caption",
        "table",
        "body",
    ]


def test_graph_export_rebases_page_local_offsets_to_global_multi_page() -> None:
    """Regression test for ambiguous_exact on multi-page ingest:
    A short repeated token (e.g. "MagicCube") that is page-local offset 0
    on page 2 must be rebased to its combined-document global offset, so
    validate_span does not fail and repair_span does not report ambiguous_exact.
    Page 1: "Header content here" = 18 chars + \f = page 2 starts at global 19
    Page 2: "MagicCube is on page 2" -> "MagicCube" at page-local (0-8) -> global (19-27)
    Page 3: "More MagicCube text" -> "MagicCube" appears again on page 3
    """
    source_text = "Header content here\fMagicCube is on page 2\fMore MagicCube text"

    source_map = {
        "page-1": {"text": "Header content here", "page_number": 1},
        "page-2": {"text": "MagicCube is on page 2", "page_number": 2},
        "page-3": {"text": "More MagicCube text", "page_number": 3},
    }

    pointers = [
        HydratedTextPointer(
            source_cluster_id="page-2",
            start_char=0,
            end_char=8,
            verbatim_text="MagicCube",
        ),
        HydratedTextPointer(
            source_cluster_id="page-3",
            start_char=5,
            end_char=13,
            verbatim_text="MagicCube",
        ),
    ]

    leaves = {
        name: SemanticNode(
            node_id=name,
            parent_id="root",
            title=name,
            node_type="TEXT",
            total_content_pointers=[pointers[idx]],
            level_from_root=1,
        )
        for idx, name in enumerate(("page2-magic", "page3-magic"))
    }
    root = SemanticNode(
        node_id="root",
        title="Document",
        node_type="DOCUMENT_ROOT",
        child_nodes=[leaves["page2-magic"], leaves["page3-magic"]],
    )

    payload = semantic_tree_to_kge_payload(
        root,
        doc_id="multi-page-repro",
        parser_source_map=source_map,
    )

    nodes = payload["nodes"]
    assert isinstance(nodes, list)
    mentions = {}
    for node in nodes:
        if isinstance(node, dict):
            for mention in node.get("mentions", []):
                spans = mention.get("spans", [])
                if isinstance(spans, list):
                    for span in spans:
                        if isinstance(span, dict) and span.get("excerpt") == "MagicCube":
                            mentions[cast(int, span["page_number"])] = span

    # Page 2: page-local 0 -> global 19, page_number=2
    assert 2 in mentions, "page-2 MagicCube span missing"
    assert mentions[2]["start_char"] == 20, mentions[2]
    assert mentions[2]["end_char"] == 29, mentions[2]
    assert mentions[2]["page_number"] == 2, mentions[2]

    # Page 3: page-local 5 -> global 43 + 5 = 48, page_number=3
    assert 3 in mentions, "page-3 MagicCube span missing"
    assert mentions[3]["start_char"] == 48, mentions[3]
    assert mentions[3]["end_char"] == 57, mentions[3]
    assert mentions[3]["page_number"] == 3, mentions[3]
def test_graph_export_rebases_page_local_offsets_preserves_trailing_newlines() -> None:
    """Regression: _split_pages must preserve trailing newlines so page_start_offsets
    computed from len(page_text) match raw combined-document positions.

    Without the fix, stripped page lengths shift subsequent page offsets by one, so a
    page-2 token at page-local offset 0 rebases onto the inter-page form-feed instead
    of the token text. validate_span then fails and repair_span reports ambiguous_exact
    over the whole document.
    """
    raw_text = (
        "Annual Report\n"
        "Executive summary of operations.\n"
        "\f"
        "MagicCube\n"
        "MagicCube is a product line launched in Q1.\n"
        "\f"
        "MagicCube launch review\n"
        "The MagicCube launch was successful across regions.\n"
    )

    from kg_doc_parser.workflow_ingest.page_index_source_text import _split_pages

    pages = _split_pages(raw_text)
    assert len(pages) == 3
    assert pages[0].endswith("\n")
    assert pages[1].endswith("\n")
    assert pages[2].endswith("\n")

    source_map = {
        f"page-{i}": {"text": page, "page_number": i}
        for i, page in enumerate(pages, start=1)
    }

    pointers = [
        HydratedTextPointer(
            source_cluster_id="page-2",
            start_char=0,
            end_char=8,
            verbatim_text="MagicCube",
        ),
        HydratedTextPointer(
            source_cluster_id="page-3",
            start_char=0,
            end_char=8,
            verbatim_text="MagicCube",
        ),
    ]

    leaves = {
        name: SemanticNode(
            node_id=name,
            parent_id="root",
            title=name,
            node_type="TEXT",
            total_content_pointers=[pointers[idx]],
            level_from_root=1,
        )
        for idx, name in enumerate(("page2-magic", "page3-magic"))
    }
    root = SemanticNode(
        node_id="root",
        title="Document",
        node_type="DOCUMENT_ROOT",
        child_nodes=[leaves["page2-magic"], leaves["page3-magic"]],
    )

    payload = semantic_tree_to_kge_payload(
        root,
        doc_id="multi-page-trailing-newline",
        parser_source_map=source_map,
    )

    nodes = payload["nodes"]
    assert isinstance(nodes, list)
    mentions = {}
    for node in nodes:
        if isinstance(node, dict):
            for mention in node.get("mentions", []):
                spans = mention.get("spans", [])
                if isinstance(spans, list):
                    for span in spans:
                        if isinstance(span, dict) and span.get("excerpt") == "MagicCube":
                            mentions[int(span["page_number"])] = span

    assert 2 in mentions, "page-2 MagicCube span missing"
    assert mentions[2]["start_char"] == 48, mentions[2]
    assert mentions[2]["end_char"] == 57, mentions[2]
    assert mentions[2]["page_number"] == 2, mentions[2]

    assert 3 in mentions, "page-3 MagicCube span missing"
    assert mentions[3]["start_char"] == 103, mentions[3]
    assert mentions[3]["end_char"] == 112, mentions[3]
    assert mentions[3]["page_number"] == 3, mentions[3]
