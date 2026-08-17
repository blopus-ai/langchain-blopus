"""A LangChain retriever backed by Blopus web search.

Why this exists alongside the tools: a Tool is something an *agent* decides to call, while a
Retriever is the plumbing interface every RAG chain and template is written against. Shipping
one means an existing chain can swap a vector store for live web results by changing a single
line.
"""

from __future__ import annotations

from typing import Any, List, Optional

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field, PrivateAttr

from ._client import build_async_client, build_client


class BlopusRetriever(BaseRetriever):
    """Retrieve live web pages from Blopus as LangChain Documents.

    Example:
        .. code-block:: python

            from langchain_blopus import BlopusRetriever

            retriever = BlopusRetriever(api_key="blp_live_...", k=10)
            docs = retriever.invoke("postgres logical replication")
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    api_key: Optional[str] = None
    base_url: Optional[str] = None
    timeout: Optional[float] = None

    k: int = Field(
        default=10,
        description="How many documents to return. Rounds up to a multiple of 10.",
    )
    freshness: str = Field(default="all")
    news_only: bool = Field(default=False)
    include_domains: Optional[List[str]] = None
    exclude_domains: Optional[List[str]] = None
    language: Optional[str] = None
    include_content: bool = Field(
        default=True,
        description=(
            "Fetch the cleaned page text rather than only the snippet. On by default here, "
            "unlike the search tool: a Document whose page_content is a two-line snippet is "
            "close to useless for RAG."
        ),
    )

    _client: Any = PrivateAttr(default=None)
    _aclient: Any = PrivateAttr(default=None)

    def _search_kwargs(self) -> dict:
        return {
            "count": self.k,
            "freshness": self.freshness,
            "news_only": self.news_only,
            "include_domains": self.include_domains,
            "exclude_domains": self.exclude_domains,
            "language": self.language,
            "include_content": self.include_content,
        }

    @staticmethod
    def _to_documents(resp: Any) -> List[Document]:
        docs: List[Document] = []
        for r in resp.results:
            # Prefer the full text, fall back to the snippet. Never emit an empty Document:
            # a downstream splitter would silently drop it and the chain would look like it
            # simply found nothing.
            body = (getattr(r, "content", None) or r.snippet or r.title or "").strip()
            if not body:
                continue
            docs.append(
                Document(
                    page_content=body,
                    metadata={
                        "source": r.url,
                        "title": r.title,
                        "domain": r.domain,
                        "score": r.score,
                        "published_at": r.published_at,
                        "language": r.language,
                    },
                )
            )
        return docs

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        if self._client is None:
            self._client = build_client(self.api_key, self.base_url, self.timeout)
        return self._to_documents(self._client.search(query, **self._search_kwargs()))

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> List[Document]:
        if self._aclient is None:
            self._aclient = build_async_client(self.api_key, self.base_url, self.timeout)
        resp = await self._aclient.search(query, **self._search_kwargs())
        return self._to_documents(resp)
