from __future__ import annotations

import pytest

from kg_doc_parser.workflow_ingest.providers import (
    EmbeddingProviderConfig,
    build_embedding_function,
)

pytestmark = pytest.mark.ci


def test_build_embedding_function_lexical_hash() -> None:
    spec = EmbeddingProviderConfig(provider="fake", dimension=384)
    embedding = build_embedding_function(spec)

    result = embedding(["sample document"])

    assert len(result) == 1
    assert len(result[0]) == 384


def test_build_embedding_function_defaults() -> None:
    embedding = build_embedding_function()

    result = embedding(["sample document"])

    assert len(result) == 1
    assert len(result[0]) == 2


def test_build_embedding_function_none_spec() -> None:
    embedding = build_embedding_function(None)

    result = embedding(["sample document"])

    assert len(result) == 1
    assert len(result[0]) == 2
