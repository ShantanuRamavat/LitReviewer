"""BM25 sparse encoding, hybrid filters, and answer-in-passage labelling."""

from __future__ import annotations

import pytest

from app.rag.retriever import _build_filter
from app.rag.schemas import RetrievalQuery
from app.rag.sparse import encode_document, encode_query, tokenize
from eval.retrieval import is_relevant, load_questions

# ---- BM25 ------------------------------------------------------------------


def test_tokenizer_drops_stopwords_and_stems() -> None:
    tokens = tokenize("The transformers are processing the sequences")
    assert "the" not in tokens and "are" not in tokens
    assert "transformer" in tokens  # plural stripped
    assert "process" in tokens  # -ing stripped
    assert "sequenc" in tokens or "sequence" in tokens


def test_tokenizer_keeps_short_and_numeric_tokens() -> None:
    assert tokenize("BM25 and RAG in 2024") == ["bm25", "rag", "2024"]


def test_same_term_shares_index_between_query_and_document() -> None:
    doc = encode_document("Reciprocal rank fusion merges ranked lists")
    query = encode_query("reciprocal rank fusion")
    assert set(query.indices) & set(doc.indices), "query terms must hit the document's indices"
    assert all(v == 1.0 for v in query.values), "query weights are 1.0; IDF is applied by Qdrant"


def test_term_frequency_saturates() -> None:
    once = encode_document("entanglement")
    many = encode_document("entanglement " * 20)
    idx = once.indices[0]
    w_once = once.values[once.indices.index(idx)]
    w_many = many.values[many.indices.index(idx)]
    assert w_many > w_once
    assert w_many < w_once * 20, "BM25 saturation must blunt term repetition"


def test_document_indices_are_sorted_and_unique() -> None:
    sparse = encode_document("surface code surface codes qubit lattice qubits")
    assert sparse.indices == sorted(sparse.indices)
    assert len(sparse.indices) == len(set(sparse.indices))


def test_empty_text_gives_empty_vector() -> None:
    sparse = encode_document("the and of")  # stop-words only
    assert sparse.indices == []


# ---- filters ---------------------------------------------------------------


def test_no_scope_means_no_filter() -> None:
    assert _build_filter(RetrievalQuery(text="x")) is None


def test_doc_type_filter_only() -> None:
    f = _build_filter(RetrievalQuery(text="x", doc_types=["web"]))
    assert f is not None and len(f.must) == 1


def test_session_and_source_urls_are_or_ed() -> None:
    f = _build_filter(
        RetrievalQuery(text="x", session_id="s1", source_urls=["https://a"], doc_types=["report"])
    )
    assert f is not None
    assert len(f.must) == 2  # (session OR urls) AND doc_type
    nested = f.must[0]
    assert getattr(nested, "should", None) is not None and len(nested.should) == 2


# ---- eval labelling --------------------------------------------------------


@pytest.mark.parametrize(
    ("passage", "aliases", "expected"),
    [
        ("The surface code is the leading candidate.", ["surface code"], True),
        (
            "Uses a hierarchical navigable small world graph.",
            ["hnsw", "hierarchical navigable small world"],
            True,
        ),
        ("Cost grows quadratically with length.", ["quadratic"], True),
        ("Retrieval-Augmented Generation (RAG) grounds answers.", ["rag"], True),
        ("We used a ragged array of floats.", ["rag"], False),
        ("Lithium ion cells dominate.", ["lithium-ion"], True),
        ("Nothing relevant here at all.", ["transformer"], False),
    ],
)
def test_answer_in_passage_labelling(passage: str, aliases: list[str], expected: bool) -> None:
    assert is_relevant(passage, aliases) is expected


def test_dataset_is_well_formed() -> None:
    questions = load_questions()
    assert len(questions) == 50
    assert len({q["id"] for q in questions}) == 50
    for q in questions:
        assert q["question"].endswith("?")
        assert q["answer_aliases"] and all(a.strip() for a in q["answer_aliases"])
        assert q["domain"]


# ---- Qdrant client construction --------------------------------------------


def test_client_is_built_with_the_configured_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 5s default (the library's) is too tight for a cold sparse index.

    Regression test: a hybrid query that the server completed in 5.6s was lost
    because the client had already given up.
    """
    import app.db.qdrant.client as qdrant_client_module
    from app.config import get_settings

    captured: dict[str, object] = {}

    class _FakeClient:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setenv("QDRANT_TIMEOUT_SECONDS", "42")
    get_settings.cache_clear()
    monkeypatch.setattr(qdrant_client_module, "AsyncQdrantClient", _FakeClient)
    monkeypatch.setattr(qdrant_client_module, "_client", None)

    qdrant_client_module.init_qdrant_client(get_settings())
    assert captured["timeout"] == 42
    monkeypatch.setattr(qdrant_client_module, "_client", None)


def test_timeout_default_is_well_above_the_library_default(settings) -> None:
    assert settings.qdrant_timeout_seconds >= 15
