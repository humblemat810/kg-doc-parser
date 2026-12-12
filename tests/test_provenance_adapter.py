from __future__ import annotations

import hashlib

from kogwistar.engine_core.multimodal import MultimodalSpan, TemporalIntervalLocator
from kogwistar.provenance import (
    ProvenancePrincipal,
    ProvenanceRecordV1,
    ProvenanceResolver,
    ProvenanceSnapshot,
    parse_provenance_reference,
)

from kg_doc_parser.provenance import (
    legacy_span_fields,
    multimodal_reference,
    parser_pointer_reference,
    source_map_documents,
)
from kg_doc_parser.workflow_ingest.semantics import HydratedTextPointer


def test_parser_pointer_becomes_exclusive_core_reference() -> None:
    reference = parser_pointer_reference(
        HydratedTextPointer(
            source_cluster_id="doc|p1_t0",
            start_char=0,
            end_char=4,
            verbatim_text="Alpha",
        ),
        document_id="doc-1",
    )

    assert reference.kind == "document"
    assert reference.source_cluster_id == "doc|p1_t0"
    assert reference.locator is not None
    assert reference.locator.end_char == 5
    assert reference.locator.excerpt == "Alpha"
    assert legacy_span_fields(reference)["document_page_url"] == "doc://doc-1#doc|p1_t0"


def test_parser_source_map_revision_and_digest_are_pinned() -> None:
    digest = hashlib.sha256(b"Alpha").hexdigest()
    reference = parser_pointer_reference(
        {"source_cluster_id": "doc|p1_t0", "start_char": 0, "end_char": 4},
        document_id="doc-1",
        source_revision_id="rev-1",
        revision_document_id="doc-1:rev-1",
        source_digest=digest,
    )
    documents = source_map_documents(
        {"doc|p1_t0": {"text": "Alpha"}},
        document_id="doc-1",
        source_revision_id="rev-1",
        revision_document_id="doc-1:rev-1",
        source_digest=digest,
    )
    snapshot = ProvenanceSnapshot(
        records=[
            ProvenanceRecordV1(
                reference=parse_provenance_reference("doc-1"),
                label="doc",
                metadata={"visibility": "public"},
            )
        ],
        documents=documents,
    )

    view = ProvenanceResolver(snapshot).resolve(reference, principal=ProvenancePrincipal("alice"))

    assert view.complete is True
    assert view.items[0].reference.source_revision_id == "rev-1"


def test_revision_mismatch_is_unresolved() -> None:
    reference = parser_pointer_reference(
        {"source_cluster_id": "doc|p1_t0", "start_char": 0, "end_char": 4},
        document_id="doc-1",
        source_revision_id="rev-1",
        revision_document_id="doc-1:rev-1",
        source_digest=hashlib.sha256(b"Alpha").hexdigest(),
    )
    documents = source_map_documents(
        {"doc|p1_t0": {"text": "Bob"}},
        document_id="doc-1",
        source_revision_id="rev-1",
        revision_document_id="doc-1:rev-1",
        source_digest=hashlib.sha256(b"Alpha").hexdigest(),
    )

    view = ProvenanceResolver(ProvenanceSnapshot(documents=documents)).resolve(
        reference, principal=ProvenancePrincipal("alice")
    )

    assert view.complete is False
    assert view.items[0].status == "unresolved"


def test_multimodal_span_becomes_typed_locator() -> None:
    span = MultimodalSpan(
        source_namespace="media",
        resource_id="https://media.test/a.mp3",
        resource_revision_id="rev-1",
        content_sha256=hashlib.sha256(b"audio").hexdigest(),
        modality="audio",
        locator=TemporalIntervalLocator(start_ms=0, end_ms=1250),
    )

    reference = multimodal_reference(span, workspace_id="ws")

    assert reference.kind == "external_resource"
    assert reference.source_revision_id == "rev-1"
    assert reference.source_digest == hashlib.sha256(b"audio").hexdigest()
    assert reference.locator.kind == "temporal_interval"
    assert reference.locator.end_ms == 1250


def test_existing_doc_url_shape_remains_compatible() -> None:
    reference = parser_pointer_reference(
        {"source_cluster_id": "cluster-7", "start_char": 0, "end_char": 4},
        document_id="doc-1",
    )

    fields = legacy_span_fields(reference)

    assert fields == {
        "collection_page_url": "doc://doc-1",
        "document_page_url": "doc://doc-1#cluster-7",
    }
