"""LangChain tools for the Blopus search and fetch API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Type

from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool
from langchain_core.utils import secret_from_env
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, SecretStr

from ._client import build_async_client, build_client

# The tool description is the entire interface an LLM sees, so it carries the two rules that
# measurably change result quality. "One topic per search" is not padding: a real model was
# asked for news on "Economy, sports, Iran, Trump", put all four in one query and got nothing
# useful, because no document is about all four at once.
_SEARCH_DESCRIPTION = (
    "Search the live web and return ranked results with snippets.\n"
    "\n"
    "ONE TOPIC PER SEARCH. If you need economy, sports and Iran, that is three searches, "
    "not one. Never join topics with commas, 'and' or '&'. Keep each query short and "
    "keyword-like, roughly 2-8 words.\n"
    "\n"
    "Snippets are for triage. When you need the full text of a page, call the fetch tool on "
    "the URLs worth reading, or set include_content=true to get the text inline in one call.\n"
    "\n"
    "Use freshness for anything time sensitive ('pd' past day, 'pw' past week, 'pm' past "
    "month, 'p3m', 'p1y', 'all'), otherwise a highly relevant but old page can outrank "
    "today's news."
)

_FETCH_DESCRIPTION = (
    "Retrieve the full cleaned text of one or more web pages by URL. Use this after a search "
    "to read the pages worth reading, rather than relying on snippets alone. Pass up to 50 "
    "URLs at once; a batch is far cheaper than one call per URL."
)


class BlopusSearchInput(BaseModel):
    """Arguments the model may set on a Blopus search.

    Every field defaults to ``None``, meaning "not specified by the model". The tool then
    falls back to whatever default was configured on the tool itself. Giving these real
    defaults here instead would silently override a developer's configuration on every call,
    which is a bug you cannot see: the code runs and the setting is simply ignored.
    """

    query: str = Field(
        description="A single-topic search query, roughly 2-8 keyword-like words."
    )
    count: Optional[int] = Field(
        default=None,
        description=(
            "How many results to return. Billed and served in blocks of 10, so values "
            "round up to the next 10. Maximum 50. Defaults to 10."
        ),
    )
    freshness: Optional[str] = Field(
        default=None,
        description="Date filter: 'pd', 'pw', 'pm', 'p3m', 'p1y' or 'all'. Defaults to 'all'.",
    )
    include_domains: Optional[List[str]] = Field(
        default=None, description="Only return results from these domains."
    )
    exclude_domains: Optional[List[str]] = Field(
        default=None, description="Never return results from these domains."
    )
    language: Optional[str] = Field(
        default=None,
        description=(
            "Two or three letter language code. This is a strict filter and not every page "
            "is labelled, so leave it unset unless the caller asked for one language."
        ),
    )
    news_only: Optional[bool] = Field(
        default=None,
        description=(
            "Restrict to newsroom sources. Served from a smaller dedicated index, so it is "
            "faster rather than slower."
        ),
    )
    min_words: Optional[int] = Field(
        default=None,
        description=(
            "Only return pages with at least this many words. Set 120 when the user "
            "wants something to READ: analysis, background, a comparison, 'explain', "
            "'how does'. Roughly 10-17% of the index is tag listings and stubs that "
            "rank on keywords without answering anything. Leave unset for breaking "
            "news, where a two-line wire story is a legitimate answer."
        ),
    )
    include_content: Optional[bool] = Field(
        default=None,
        description="Return the cleaned page text inline, avoiding a second fetch call.",
    )
    topics: Optional[List[str]] = Field(
        default=None,
        description=(
            "Only return results from publications covering these topics, e.g. ['cybersecurity']. IMPORTANT: a topic describes what a PUBLICATION covers, not what an individual article is about - ['ai'] means 'pages from AI-focused sites', which is broader and coarser than 'pages about AI'. Values are matched exactly and unknown topics match nothing, so use the published vocabulary rather than guessing. Use it to scope or de-noise a search, never as a substitute for putting the subject in the query."
        ),
    )
    exclude_topics: Optional[List[str]] = Field(
        default=None,
        description="Drop results from publications covering these topics, e.g. ['sports'].",
    )
    include_images: Optional[bool] = Field(
        default=None,
        description=(
            "Set true ONLY when the user actually asked to see a picture. Adds a hero "
            "image URL to each result and costs roughly 295 extra tokens per 10 "
            "results. Image support is in BETA and coverage is partial, so treat a "
            "missing image as normal rather than an error, and never promise the user "
            "a picture before you have a non-null URL in hand."
        ),
    )


class BlopusFetchInput(BaseModel):
    """Arguments the model may set on a Blopus fetch."""

    urls: List[str] = Field(
        description="The URLs to retrieve, up to 50 in a single call."
    )


class _BlopusToolBase(BaseTool):
    """Shared credential handling and lazily built clients.

    The clients are private attributes rather than fields so that a tool remains picklable
    and so LangChain never tries to serialise an open HTTP connection into a trace.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # SecretStr keeps the key out of reprs, logs and LangSmith traces, and the default_factory
    # reads BLOPUS_API_KEY at construction so the value is inspectable rather than resolved
    # somewhere deep in a later call.
    api_key: Optional[SecretStr] = Field(
        default_factory=secret_from_env("BLOPUS_API_KEY", default=None),
        description="Blopus API key. Falls back to the BLOPUS_API_KEY environment variable.",
    )
    base_url: Optional[str] = Field(default=None)
    timeout: Optional[float] = Field(default=None)

    _client: Any = PrivateAttr(default=None)
    _aclient: Any = PrivateAttr(default=None)

    def _key(self) -> Optional[str]:
        return self.api_key.get_secret_value() if self.api_key else None

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = build_client(self._key(), self.base_url, self.timeout)
        return self._client

    @property
    def aclient(self) -> Any:
        if self._aclient is None:
            self._aclient = build_async_client(self._key(), self.base_url, self.timeout)
        return self._aclient


def _result_to_dict(r: Any) -> Dict[str, Any]:
    """One search hit, flattened to the fields an agent can act on."""
    out = {
        "title": r.title,
        "url": r.url,
        "snippet": r.snippet,
        "domain": r.domain,
        "score": r.score,
        "published_at": r.published_at,
        "language": r.language,
        # Always present. Lets an agent see that a hit is a 40-word stub before it
        # spends a fetch call reading it.
        "word_count": getattr(r, "word_count", None),
    }
    if getattr(r, "content", None):
        out["content"] = r.content
    # Only when include_images was requested AND the page actually has one.
    if getattr(r, "image", None):
        out["image"] = r.image
        if getattr(r, "image_w", None):
            out["image_w"], out["image_h"] = r.image_w, r.image_h
    return out


class BlopusSearch(_BlopusToolBase):
    """Search the web with Blopus.

    Example:
        .. code-block:: python

            from langchain_blopus import BlopusSearch

            tool = BlopusSearch(api_key="blp_live_...")
            tool.invoke({"query": "postgres logical replication", "freshness": "pw"})
    """

    name: str = "blopus_search"
    description: str = _SEARCH_DESCRIPTION
    args_schema: Type[BaseModel] = BlopusSearchInput
    response_format: str = "content"

    # Defaults applied to every search this tool makes. A per-call argument from the model
    # overrides them; anything the model leaves unset falls back to these.
    count: int = 10
    freshness: str = "all"
    news_only: bool = False
    include_content: bool = False
    min_words: Optional[int] = None
    include_images: bool = False
    topics: Optional[List[str]] = None
    exclude_topics: Optional[List[str]] = None
    include_domains: Optional[List[str]] = None
    exclude_domains: Optional[List[str]] = None
    language: Optional[str] = None

    def _resolve(self, **kw: Any) -> Dict[str, Any]:
        """Per-call argument wins; None means the model did not specify, so use our default."""
        out: Dict[str, Any] = {}
        for k, v in kw.items():
            v = getattr(self, k) if v is None else v
            if v is not None:
                out[k] = v
        return out

    def _run(
        self,
        query: str,
        count: Optional[int] = None,
        freshness: Optional[str] = None,
        include_domains: Optional[List[str]] = None,
        exclude_domains: Optional[List[str]] = None,
        language: Optional[str] = None,
        news_only: Optional[bool] = None,
        include_content: Optional[bool] = None,
        min_words: Optional[int] = None,
        include_images: Optional[bool] = None,
        topics: Optional[List[str]] = None,
        exclude_topics: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> Dict[str, Any]:
        resp = self.client.search(
            query,
            **self._resolve(
                count=count,
                freshness=freshness,
                include_domains=include_domains,
                exclude_domains=exclude_domains,
                language=language,
                news_only=news_only,
                include_content=include_content,
                min_words=min_words,
                include_images=include_images,
                topics=topics,
                exclude_topics=exclude_topics,
            ),
        )
        return self._shape(resp)

    async def _arun(
        self,
        query: str,
        count: Optional[int] = None,
        freshness: Optional[str] = None,
        include_domains: Optional[List[str]] = None,
        exclude_domains: Optional[List[str]] = None,
        language: Optional[str] = None,
        news_only: Optional[bool] = None,
        include_content: Optional[bool] = None,
        min_words: Optional[int] = None,
        include_images: Optional[bool] = None,
        topics: Optional[List[str]] = None,
        exclude_topics: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Dict[str, Any]:
        resp = await self.aclient.search(
            query,
            **self._resolve(
                count=count,
                freshness=freshness,
                include_domains=include_domains,
                exclude_domains=exclude_domains,
                language=language,
                news_only=news_only,
                include_content=include_content,
                min_words=min_words,
                include_images=include_images,
                topics=topics,
                exclude_topics=exclude_topics,
            ),
        )
        return self._shape(resp)

    @staticmethod
    def _shape(resp: Any) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "query": resp.query,
            "results": [_result_to_dict(r) for r in resp.results],
        }
        # Surface the two disclosures the API makes about its own answer. An agent that
        # cannot tell "quota clamped me to 20 results" from "only 20 results exist" will
        # draw the wrong conclusion and stop looking.
        if getattr(resp, "quota_clamped", False):
            out["quota_clamped"] = True
            out["requested_count"] = getattr(resp, "requested_count", None)
        if getattr(resp, "freshness_relaxed", False):
            out["freshness_relaxed"] = True
        note = getattr(resp, "note", None)
        if note:
            out["note"] = note
        return out


class BlopusFetch(_BlopusToolBase):
    """Retrieve full page text with Blopus.

    Example:
        .. code-block:: python

            from langchain_blopus import BlopusFetch

            tool = BlopusFetch(api_key="blp_live_...")
            tool.invoke({"urls": ["https://example.com/article"]})
    """

    name: str = "blopus_fetch"
    description: str = _FETCH_DESCRIPTION
    args_schema: Type[BaseModel] = BlopusFetchInput
    response_format: str = "content"

    def _run(
        self,
        urls: Sequence[str],
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> Dict[str, Any]:
        return self._shape(self.client.fetch(list(urls)))

    async def _arun(
        self,
        urls: Sequence[str],
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Dict[str, Any]:
        return self._shape(await self.aclient.fetch(list(urls)))

    @staticmethod
    def _shape(resp: Any) -> Dict[str, Any]:
        # fetch() returns a single result for one URL and a batch object for many. Always
        # hand the model the same shape, so its own code path does not have to branch.
        results = getattr(resp, "results", None)
        if results is None:
            results, failed = [resp], []
        else:
            failed = list(getattr(resp, "failed_results", []) or [])
        return {
            "results": [
                {
                    "url": r.url,
                    "title": r.title,
                    "content": r.content,
                    "domain": r.domain,
                    "published_at": r.published_at,
                    "language": r.language,
                }
                for r in results
                if getattr(r, "found", True)
            ],
            "failed_urls": [f.url for f in failed],
        }
