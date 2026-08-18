"""Unit tests. Nothing here touches the network.

Each test injects a stub client, so a failure means this package is wrong rather than that
an API call flaked.
"""

from types import SimpleNamespace

import pytest

from langchain_blopus import BlopusFetch, BlopusRetriever, BlopusSearch
from langchain_blopus import _client as client_mod


def _hit(**kw):
    base = dict(
        title="T", url="https://example.com/a", snippet="S", domain="example.com",
        score=0.9, published_at=1700000000, language="en", content=None,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def _search_response(**kw):
    base = dict(
        query="q", results=[_hit()], count=1, offset=0, more_results=False,
        quota_clamped=False, requested_count=None, freshness_relaxed=False, note=None,
    )
    base.update(kw)
    return SimpleNamespace(**base)


class _StubClient:
    def __init__(self, response=None):
        self.response = response or _search_response()
        self.calls = []

    def search(self, query, **kw):
        self.calls.append((query, kw))
        return self.response

    def fetch(self, urls, **kw):
        self.calls.append((urls, kw))
        return self.response


@pytest.fixture
def stub(monkeypatch):
    c = _StubClient()
    monkeypatch.setattr(client_mod, "build_client", lambda *a, **k: c)
    monkeypatch.setattr("langchain_blopus.tools.build_client", lambda *a, **k: c)
    monkeypatch.setattr("langchain_blopus.retrievers.build_client", lambda *a, **k: c)
    return c


# --------------------------------------------------------------------------- interface
def test_tools_expose_the_names_langchain_will_show_the_model():
    assert BlopusSearch(api_key="k").name == "blopus_search"
    assert BlopusFetch(api_key="k").name == "blopus_fetch"


def test_search_args_schema_advertises_the_real_api_parameters():
    fields = set(BlopusSearch(api_key="k").args_schema.model_fields)
    assert {"query", "count", "freshness", "include_domains", "exclude_domains",
            "language", "news_only", "include_content"} <= fields


def test_description_carries_the_one_topic_rule():
    # This rule measurably changes result quality, so its absence is a real regression.
    assert "ONE TOPIC PER SEARCH" in BlopusSearch(api_key="k").description


def test_missing_api_key_says_what_to_do(monkeypatch):
    monkeypatch.delenv("BLOPUS_API_KEY", raising=False)
    with pytest.raises(ValueError) as e:
        client_mod.build_client(None)
    assert "BLOPUS_API_KEY" in str(e.value)


def test_api_key_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("BLOPUS_API_KEY", "blp_live_fromenv")
    assert client_mod._resolve_key(None) == "blp_live_fromenv"


# --------------------------------------------------------------------------- search
def test_search_returns_flattened_results(stub):
    out = BlopusSearch(api_key="k").invoke({"query": "postgres replication"})
    assert out["query"] == "q"
    assert out["results"][0]["url"] == "https://example.com/a"
    assert out["results"][0]["title"] == "T"


def test_search_forwards_its_arguments(stub):
    BlopusSearch(api_key="k").invoke(
        {"query": "x", "count": 20, "freshness": "pw", "news_only": True}
    )
    _, kw = stub.calls[0]
    assert kw["count"] == 20 and kw["freshness"] == "pw" and kw["news_only"] is True


def test_none_valued_arguments_are_not_forwarded(stub):
    # Sending language=None would be rejected by the API's strict model.
    BlopusSearch(api_key="k").invoke({"query": "x"})
    _, kw = stub.calls[0]
    assert "language" not in kw and "include_domains" not in kw


def test_quota_clamping_is_surfaced_not_swallowed(monkeypatch):
    c = _StubClient(_search_response(quota_clamped=True, requested_count=50))
    monkeypatch.setattr("langchain_blopus.tools.build_client", lambda *a, **k: c)
    out = BlopusSearch(api_key="k").invoke({"query": "x", "count": 50})
    # Without this an agent cannot tell "quota cut me short" from "that is all there is".
    assert out["quota_clamped"] is True
    assert out["requested_count"] == 50


def test_multi_topic_note_is_passed_through(monkeypatch):
    c = _StubClient(_search_response(note="you merged several topics"))
    monkeypatch.setattr("langchain_blopus.tools.build_client", lambda *a, **k: c)
    out = BlopusSearch(api_key="k").invoke({"query": "a, b, c"})
    assert "merged several topics" in out["note"]


def test_inline_content_is_kept_when_present(monkeypatch):
    c = _StubClient(_search_response(results=[_hit(content="full body")]))
    monkeypatch.setattr("langchain_blopus.tools.build_client", lambda *a, **k: c)
    out = BlopusSearch(api_key="k").invoke({"query": "x", "include_content": True})
    assert out["results"][0]["content"] == "full body"


# --------------------------------------------------------------------------- fetch
def test_fetch_normalises_a_single_result_to_the_batch_shape(monkeypatch):
    single = SimpleNamespace(url="https://a/b", title="T", content="body",
                             domain="a", published_at=1, language="en", found=True)
    c = _StubClient(single)
    monkeypatch.setattr("langchain_blopus.tools.build_client", lambda *a, **k: c)
    out = BlopusFetch(api_key="k").invoke({"urls": ["https://a/b"]})
    assert out["results"][0]["content"] == "body"
    assert out["failed_urls"] == []


def test_fetch_reports_urls_that_were_not_found(monkeypatch):
    batch = SimpleNamespace(
        results=[SimpleNamespace(url="https://a/b", title="T", content="body", domain="a",
                                 published_at=1, language="en", found=True)],
        failed_results=[SimpleNamespace(url="https://missing/x", found=False)],
        count=1,
    )
    c = _StubClient(batch)
    monkeypatch.setattr("langchain_blopus.tools.build_client", lambda *a, **k: c)
    out = BlopusFetch(api_key="k").invoke({"urls": ["https://a/b", "https://missing/x"]})
    assert out["failed_urls"] == ["https://missing/x"]


# --------------------------------------------------------------------------- retriever
def test_retriever_returns_documents_with_source_metadata(stub):
    docs = BlopusRetriever(api_key="k").invoke("postgres replication")
    assert len(docs) == 1
    assert docs[0].metadata["source"] == "https://example.com/a"
    assert docs[0].metadata["title"] == "T"


def test_retriever_prefers_full_content_over_the_snippet(monkeypatch):
    c = _StubClient(_search_response(results=[_hit(content="the whole article")]))
    monkeypatch.setattr("langchain_blopus.retrievers.build_client", lambda *a, **k: c)
    docs = BlopusRetriever(api_key="k").invoke("x")
    assert docs[0].page_content == "the whole article"


def test_retriever_asks_for_content_by_default(stub):
    BlopusRetriever(api_key="k").invoke("x")
    _, kw = stub.calls[0]
    # A Document whose page_content is a two-line snippet is useless for RAG.
    assert kw["include_content"] is True


def test_retriever_drops_empty_documents(monkeypatch):
    c = _StubClient(_search_response(results=[_hit(title="", snippet="", content="")]))
    monkeypatch.setattr("langchain_blopus.retrievers.build_client", lambda *a, **k: c)
    assert BlopusRetriever(api_key="k").invoke("x") == []


def test_retriever_k_is_passed_as_count(stub):
    BlopusRetriever(api_key="k", k=30).invoke("x")
    _, kw = stub.calls[0]
    assert kw["count"] == 30


# --------------------------------------------------------------- constructor defaults
# 0.1.0 accepted BlopusSearch(freshness="pw") and then silently searched with "all".
# The call succeeded, so nothing looked wrong. These pin the behaviour.
def test_constructor_default_reaches_the_api(stub):
    BlopusSearch(api_key="k", freshness="pw").invoke({"query": "x"})
    _, kw = stub.calls[0]
    assert kw["freshness"] == "pw"


def test_per_call_argument_overrides_the_constructor_default(stub):
    BlopusSearch(api_key="k", freshness="pw").invoke({"query": "x", "freshness": "pd"})
    _, kw = stub.calls[0]
    assert kw["freshness"] == "pd"


def test_all_constructor_defaults_are_honoured(stub):
    BlopusSearch(api_key="k", count=30, news_only=True, include_content=True,
                 language="pt", exclude_domains=["a.com"]).invoke({"query": "x"})
    _, kw = stub.calls[0]
    assert kw["count"] == 30 and kw["news_only"] is True
    assert kw["include_content"] is True and kw["language"] == "pt"
    assert kw["exclude_domains"] == ["a.com"]


def test_unset_optional_filters_still_are_not_sent(stub):
    BlopusSearch(api_key="k").invoke({"query": "x"})
    _, kw = stub.calls[0]
    assert "language" not in kw and "include_domains" not in kw


# ------------------------------------------------------------------ the k contract
# Results are sold in blocks of 10 and the API rounds `count` up, so BlopusRetriever(k=3)
# used to return 10 documents. In a RAG chain that silently triples the context.
def test_retriever_returns_exactly_k_documents(monkeypatch):
    c = _StubClient(_search_response(results=[_hit(url="https://e/%d" % i) for i in range(10)]))
    monkeypatch.setattr("langchain_blopus.retrievers.build_client", lambda *a, **k: c)
    assert len(BlopusRetriever(api_key="k", k=3).invoke("x")) == 3


def test_retriever_still_requests_a_whole_block(monkeypatch):
    c = _StubClient(_search_response(results=[_hit(url="https://e/%d" % i) for i in range(10)]))
    monkeypatch.setattr("langchain_blopus.retrievers.build_client", lambda *a, **k: c)
    BlopusRetriever(api_key="k", k=3).invoke("x")
    # asking for 3 would be billed as a block of 10 anyway, so request the whole block
    assert c.calls[0][1]["count"] == 10


def test_retriever_k_can_be_overridden_per_call(monkeypatch):
    c = _StubClient(_search_response(results=[_hit(url="https://e/%d" % i) for i in range(10)]))
    monkeypatch.setattr("langchain_blopus.retrievers.build_client", lambda *a, **k: c)
    assert len(BlopusRetriever(api_key="k", k=10).invoke("x", k=2)) == 2


def test_api_key_is_a_secret(monkeypatch):
    # the key must not leak into reprs, logs or LangSmith traces
    t = BlopusSearch(api_key="blp_live_supersecret")
    assert "supersecret" not in repr(t)


# ------------------------------------------------------------------- min_words
def test_min_words_is_forwarded(stub):
    BlopusSearch(api_key="k").invoke({"query": "x", "min_words": 120})
    _, kw = stub.calls[0]
    assert kw["min_words"] == 120


def test_min_words_constructor_default_applies(stub):
    BlopusSearch(api_key="k", min_words=250).invoke({"query": "x"})
    _, kw = stub.calls[0]
    assert kw["min_words"] == 250


def test_min_words_absent_when_unset(stub):
    BlopusSearch(api_key="k").invoke({"query": "x"})
    _, kw = stub.calls[0]
    assert "min_words" not in kw


def test_retriever_forwards_min_words(stub):
    BlopusRetriever(api_key="k", min_words=200).invoke("x")
    _, kw = stub.calls[0]
    assert kw["min_words"] == 200
