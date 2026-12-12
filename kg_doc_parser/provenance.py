"""Adapters from parser evidence contracts to read-side provenance DTOs."""

from __future__ import annotations

from collections.abc import Mapping

from kogwistar.engine_core.multimodal import (
    LegacyLocator,
    MultimodalSpan,
    SpatialRegionLocator,
    TemporalIntervalLocator,
    TextRangeLocator,
    VideoRegionTrackLocator,
)
from kogwistar.provenance import (
    CharacterSpanLocatorV1,
    OpaqueLocatorV1,
    PageRegionLocatorV1,
    ProvenanceDocumentV1,
    ProvenanceReferenceV1,
    StructuralPathLocatorV1,
    TemporalIntervalLocatorV1,
)
from kogwistar.provenance import (
    parser_pointer_reference as _parser_pointer_reference,
)

from .semantic_source_text import source_map_entry_text


def parser_pointer_reference(
    pointer: object,
    *,
    document_id: str,
    workspace_id: str | None = None,
    source_revision_id: str | None = None,
    revision_document_id: str | None = None,
    source_digest: str | None = None,
    end_inclusive: bool = True,
) -> ProvenanceReferenceV1:
    """Convert an inclusive parser pointer without changing its identity."""

    return _parser_pointer_reference(
        pointer,
        document_id=document_id,
        workspace_id=workspace_id,
        source_revision_id=source_revision_id,
        revision_document_id=revision_document_id,
        source_digest=source_digest,
        end_inclusive=end_inclusive,
    )


def source_map_documents(
    source_map: Mapping[str, object],
    *,
    document_id: str,
    workspace_id: str | None = None,
    source_revision_id: str | None = None,
    revision_document_id: str | None = None,
    source_digest: str | None = None,
) -> list[ProvenanceDocumentV1]:
    documents: list[ProvenanceDocumentV1] = []
    for cluster, entry in source_map.items():
        text = source_map_entry_text(entry)
        reference = parser_pointer_reference(
            {
                "source_cluster_id": cluster,
                "start_char": 0,
                "end_char": max(0, len(text) - 1),
                "verbatim_text": text,
            },
            document_id=document_id,
            workspace_id=workspace_id,
            source_revision_id=source_revision_id,
            revision_document_id=revision_document_id,
            source_digest=source_digest,
        )
        source_uri = entry.get("source_uri") if isinstance(entry, Mapping) else None
        documents.append(
            ProvenanceDocumentV1(
                reference=reference,
                text=text,
                source_uri=str(source_uri) if source_uri is not None else None,
            )
        )
    return documents


def multimodal_reference(span: MultimodalSpan, *, workspace_id: str | None = None) -> ProvenanceReferenceV1:
    locator = span.locator
    if isinstance(locator, TextRangeLocator):
        projected_locator = CharacterSpanLocatorV1(
            start_char=locator.start_char,
            end_char=locator.end_char,
            page_number=locator.page_number,
        )
    elif isinstance(locator, SpatialRegionLocator):
        projected_locator = PageRegionLocatorV1(
            page_number=locator.page_number or 1,
            bbox={
                "x": locator.x,
                "y": locator.y,
                "width": locator.width,
                "height": locator.height,
                "coordinate_system": locator.coordinate_system,
                "frame_index": locator.frame_index,
                "timestamp_ms": locator.timestamp_ms,
            },
        )
    elif isinstance(locator, TemporalIntervalLocator):
        projected_locator = TemporalIntervalLocatorV1(
            start_ms=locator.start_ms,
            end_ms=locator.end_ms,
        )
    elif isinstance(locator, VideoRegionTrackLocator):
        projected_locator = StructuralPathLocatorV1(path=locator.track_manifest_ref)
    elif isinstance(locator, LegacyLocator):
        projected_locator = OpaqueLocatorV1(payload=dict(locator.payload))
    else:
        raise TypeError(f"unsupported multimodal locator: {type(locator).__name__}")
    return ProvenanceReferenceV1(
        kind="external_resource",
        id=span.resource_id,
        workspace_id=workspace_id,
        graph_space=span.source_namespace,
        source_revision_id=span.resource_revision_id,
        source_digest=span.content_sha256,
        locator=projected_locator,
        raw_ref=span.resource_id,
    )


def legacy_span_fields(reference: ProvenanceReferenceV1) -> dict[str, str]:
    if reference.kind != "document":
        raise ValueError("legacy doc:// fields require a document reference")
    suffix = f"#{reference.source_cluster_id}" if reference.source_cluster_id else ""
    return {
        "collection_page_url": f"doc://{reference.id}",
        "document_page_url": f"doc://{reference.id}{suffix}",
    }


__all__ = [
    "legacy_span_fields",
    "multimodal_reference",
    "parser_pointer_reference",
    "source_map_documents",
]
