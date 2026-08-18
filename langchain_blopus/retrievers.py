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
from langchain_core.utils import secret_from_env
from pydantic import ConfigDict, Field, PrivateAttr, SecretStr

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

    api_key: Optional[SecretStr] = Field(
        default_factory=secret_from_env("BLOPUS_API_KEY", default=None),
        description="Blopus API key. Falls back to the BLOPUS_API_KEY environment variable.",
    )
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
    min_words: Optional[int] = Field(
        default=None,
        description=(
            "Only retrieve pages with at least this many words. Worth setting for RAG: "
            "a 60-word stub adds noise to the context and answers nothing."
        ),
    )
    topics: Optional[List[str]] = Field(
        default=None,
        description=(
            "Restrict retrieval to publications covering these topics. Source-level, "
            "so it scopes the corpus rather than classifying individual documents."
        ),
    )
    exclude_topics: Optional[List[str]] = None
    include_images: bool = Field(
        default=False,
        description=(
            "Attach a hero image URL to each Document's metadata. Off by default: "
            "most RAG chains do not use images and it costs tokens."
        ),
    )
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

    def _search_kwargs(self, k: int) -> dict:
        # Results are sold in blocks of ten and the API rounds `count` up, so asking for 3
        # returns 10. Ask for the block we are billed for anyway, then hand back exactly k:
        # a retriever that silently returns 10 documents when the chain asked for 3 blows up
        # the context window and the caller never sees why.
        return {
            "count": max(10, ((k + 9) // 10) * 10),
            "freshness": self.freshness,
            "news_only": self.news_only,
            "include_domains": self.include_domains,
            "exclude_domains": self.exclude_domains,
            "language": self.language,
            "include_content": self.include_content,
            "min_words": self.min_words,
            "include_images": self.include_images,
            "topics": self.topics,
            "exclude_topics": self.exclude_topics,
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
                        # Surfaced so a chain can weigh or drop thin documents without
                        # re-querying: a 40-word stub is noise in a context window.
                        "word_count": getattr(r, "word_count", None),
                        **({"image": r.image} if getattr(r, "image", None) else {}),
                    },
                )
            )
        return docs

    def _key(self) -> Optional[str]:
        return self.api_key.get_secret_value() if self.api_key else None

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
        k: Optional[int] = None,
        **kwargs: Any,
    ) -> List[Document]:
        n = k if k is not None else self.k
        if self._client is None:
            self._client = build_client(self._key(), self.base_url, self.timeout)
        resp = self._client.search(query, **self._search_kwargs(n))
        return self._to_documents(resp)[:n]

    async def _aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: AsyncCallbackManagerForRetrieverRun,
        k: Optional[int] = None,
        **kwargs: Any,
    ) -> List[Document]:
        n = k if k is not None else self.k
        if self._aclient is None:
            self._aclient = build_async_client(self._key(), self.base_url, self.timeout)
        resp = await self._aclient.search(query, **self._search_kwargs(n))
        return self._to_documents(resp)[:n]
