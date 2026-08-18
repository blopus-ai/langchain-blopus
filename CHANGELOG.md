# Changelog

## 0.3.0

### Added
- `topics` / `exclude_topics` on `BlopusSearch` and `BlopusRetriever`. The tool description
  tells the model that a topic is what a PUBLICATION covers, not what an article is about,
  and that unknown topics match nothing so it should not guess.

### Changed
- **Requires `blopus>=0.5.0`** for the topic filters.


## 0.2.0

### Added
- `include_images` on `BlopusSearch` and `BlopusRetriever`. The tool description tells the
  model to set it only when the user actually asked for a picture, and to treat a missing
  image as normal rather than an error.
- `word_count` on every search result and in retriever `Document.metadata`, so a chain can
  weigh or drop thin documents without re-querying.

### Changed
- **Requires `blopus>=0.4.0`.** `include_images` does not exist in earlier clients and
  passing it raises `TypeError`.


## 0.1.3

- Add `min_words` to the search tool, its args schema and the retriever. Only return pages with
  at least that many words. Measured: 10.2% of the news index and 17.3% of the rest index are
  under 120 words, and they rank on keywords without answering anything.

## 0.1.2

- Add the LangChain standard test suite (`langchain-tests`): unit tests for both tools and
  integration tests for the tools and the retriever.
- **Fix: the retriever ignored `k`.** Results are sold in blocks of ten and the API rounds
  `count` up, so `BlopusRetriever(k=3)` returned ten documents. It now requests the block it
  is billed for and returns exactly `k`, and `k` can be overridden per call.
- `api_key` is now a `SecretStr` populated from `BLOPUS_API_KEY`, so it stays out of reprs,
  logs and traces.

## 0.1.1

- **Fix: constructor defaults were silently ignored.** `BlopusSearch(freshness="pw")` was
  accepted and then every search ran with `freshness="all"`. The call succeeded, so nothing
  looked wrong. Arguments set on the tool now apply to each search, and a per-call argument
  from the model still overrides them.

## 0.1.0

- `BlopusSearch` and `BlopusFetch` tools, with typed argument schemas and async support.
- `BlopusRetriever` for use in RAG chains in place of a vector store.
- Passes through `quota_clamped` and the multi-topic note, so an agent can distinguish a
  quota-shortened answer from an exhausted result set.
