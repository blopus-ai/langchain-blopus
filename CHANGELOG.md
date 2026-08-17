# Changelog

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
