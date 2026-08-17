# Changelog

## 0.1.0

- `BlopusSearch` and `BlopusFetch` tools, with typed argument schemas and async support.
- `BlopusRetriever` for use in RAG chains in place of a vector store.
- Passes through `quota_clamped` and the multi-topic note, so an agent can distinguish a
  quota-shortened answer from an exhausted result set.
