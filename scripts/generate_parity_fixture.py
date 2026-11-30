"""Regenerate the shared Python/Rust parity fixtures from the Python reference.

The Rust port reads the same fixture file, so every golden value in it is
produced by the Python implementation. Run this after changing a contract
that both ports share:

    python scripts/generate_parity_fixture.py
"""

from __future__ import annotations

import json
from pathlib import Path

from kg_doc_parser.models import NonTextCluster, OCRClusterResponse, TextCluster
from kg_doc_parser.workflow_ingest.design import build_ingest_workflow_design
from kg_doc_parser.workflow_ingest.ocr_page_runner import _coerce_ocr_response
from kg_doc_parser.workflow_ingest.ocr_pdf_rendering import (
    _builtin_pdf_rasterizer_configuration,
)
from kg_doc_parser.workflow_ingest.page_index_candidates import (
    _assemble_page_index_blocks,
    _extract_candidate_blocks,
)
from kg_doc_parser.workflow_ingest.page_index_contracts import BlockAssignment

FIXTURE = (
    Path(__file__).resolve().parent.parent
    / "rust"
    / "crates"
    / "kg-doc-parser"
    / "tests"
    / "fixtures"
    / "semantic_contracts.json"
)


def _ocr_artifact(
    *,
    texts: list[str],
    page_number: int,
    non_text: list[dict] | None = None,
) -> dict:
    clusters = [
        TextCluster(
            text=text,
            bb_x_min=0.0,
            bb_x_max=100.0,
            bb_y_min=float(index * 20),
            bb_y_max=float(index * 20 + 15),
            cluster_number=index,
        )
        for index, text in enumerate(texts)
    ]
    objects = [
        NonTextCluster(
            description=item["description"],
            bb_x_min=0.0,
            bb_x_max=100.0,
            bb_y_min=0.0,
            bb_y_max=10.0,
            cluster_number=len(clusters) + index,
        )
        for index, item in enumerate(non_text or [])
    ]
    response = OCRClusterResponse(
        OCR_text_clusters=clusters,
        non_text_objects=objects,
        is_empty_page=False,
        printed_page_number=str(page_number),
        meaningful_ordering=[cluster.cluster_number for cluster in clusters]
        + [item.cluster_number for item in objects],
        page_x_min=0.0,
        page_x_max=100.0,
        page_y_min=0.0,
        page_y_max=100.0,
        estimated_rotation_degrees=0.0,
        incomplete_words_on_edge=False,
        incomplete_text=False,
        data_loss_likelihood=0.0,
        scan_quality="medium",
        contains_table=False,
        source_item_count=len(clusters) + len(objects),
        spatial_accuracy="page",
    )
    return response.model_dump()


def ocr_cases() -> list[dict]:
    artifacts = [
        {
            "provider": "bonsai",
            "model": "bonsai2",
            "page_number": 1,
            "artifact": _ocr_artifact(texts=["Alpha clause"], page_number=1),
        },
        {
            "provider": "openai",
            "model": "gpt-4.1-mini",
            "page_number": 2,
            "artifact": _ocr_artifact(
                texts=["First line", "Second line"],
                page_number=2,
                non_text=[{"description": "logo"}],
            ),
        },
        {
            "provider": "kserve",
            "model": "ocr-model",
            "page_number": 3,
            "artifact": _ocr_artifact(texts=["Served page"], page_number=3),
        },
    ]
    cases = []
    for case in artifacts:
        response = _coerce_ocr_response(case["artifact"])
        cases.append(
            {
                **case,
                "expected": {
                    "clusters": [
                        {
                            "text": cluster.text,
                            "cluster_number": cluster.cluster_number,
                        }
                        for cluster in response.OCR_text_clusters
                    ],
                    "non_text_objects": len(response.non_text_objects),
                },
            }
        )
    return cases


def page_index_cases() -> list[dict]:
    page_text = "Alpha paragraph.\n\nBeta paragraph."
    candidates = _extract_candidate_blocks(
        page_text, page_number=1, source_format="text"
    )
    assignments = [
        BlockAssignment(
            block_id=candidate.block_id,
            parent_id=None,
            node_type=candidate.node_type_hint,
            title=candidate.title_hint,
            summary=f"summary for {candidate.order}",
        )
        for candidate in candidates
    ]
    specs = _assemble_page_index_blocks(
        candidates=candidates, assignments=assignments
    )
    return [
        {
            "source_format": "text",
            "page_number": 1,
            "page_text": page_text,
            "provider_response": {
                "assignments": [
                    {
                        "block_id": assignment.block_id,
                        "parent_id": assignment.parent_id,
                        "node_type": assignment.node_type,
                        "title": assignment.title,
                        "summary": assignment.summary,
                    }
                    for assignment in assignments
                ]
            },
            "expected": [
                {
                    "title": spec.title,
                    "node_type": spec.node_type,
                    "excerpt": spec.excerpt,
                    "summary": spec.summary,
                    "child_count": len(spec.child_nodes),
                }
                for spec in specs
            ],
        }
    ]


def ingest_design_case() -> dict:
    nodes, edges = build_ingest_workflow_design("kg_doc_parser.ingest.v1")
    return {
        "nodes": [
            {
                "suffix": node.safe_get_id().split("|")[-1],
                "op": node.op,
                "start": bool(node.start),
                "terminal": bool(node.terminal),
            }
            for node in nodes
        ],
        "edges": [
            {
                "src": edge.source_ids[0].split("|")[-1],
                "dst": edge.target_ids[0].split("|")[-1],
                "predicate": edge.metadata.get("wf_predicate"),
            }
            for edge in edges
        ],
    }


def demo_summary_case() -> dict:
    from kg_doc_parser.workflow_ingest.demo_harness import (
        DemoHarnessArtifacts,
        DemoHarnessConfig,
        demo_summary_payload,
    )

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
    return {"keys": sorted(summary)}


def pdf_configuration_case() -> dict:
    configuration = json.loads(_builtin_pdf_rasterizer_configuration())
    return {
        "backend": "poppler",
        "dpi": configuration["dpi"],
        "fmt": configuration["fmt"],
        "rotation": configuration["rotation"],
    }


def main() -> None:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    payload["ocr_provider_artifacts"] = ocr_cases()
    payload["page_index_provider_assignments"] = page_index_cases()
    payload["ingest_workflow_design"] = ingest_design_case()
    payload["pdf_rasterizer_configuration"] = pdf_configuration_case()
    payload["demo_summary_keys"] = demo_summary_case()
    FIXTURE.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("fixture updated")


if __name__ == "__main__":
    main()
