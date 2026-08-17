"""LangChain standard tests, integration tier.

These call the live Blopus API, so they are skipped unless BLOPUS_API_KEY is set. That is the
usual arrangement for a partner package: unit tests run everywhere, integration tests run where
credentials exist.

    BLOPUS_API_KEY=blp_live_... pytest tests/integration_tests
"""

import os
from typing import Type

import pytest
from langchain_core.tools import BaseTool
from langchain_tests.integration_tests import (
    RetrieversIntegrationTests,
    ToolsIntegrationTests,
)

from langchain_blopus import BlopusFetch, BlopusRetriever, BlopusSearch

pytestmark = pytest.mark.skipif(
    not os.environ.get("BLOPUS_API_KEY"),
    reason="BLOPUS_API_KEY is not set; integration tests need a live key",
)


class TestBlopusSearchIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> Type[BaseTool]:
        return BlopusSearch

    @property
    def tool_constructor_params(self) -> dict:
        return {}

    @property
    def tool_invoke_params_example(self) -> dict:
        return {"query": "postgres logical replication", "count": 10}


class TestBlopusFetchIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> Type[BaseTool]:
        return BlopusFetch

    @property
    def tool_constructor_params(self) -> dict:
        return {}

    @property
    def tool_invoke_params_example(self) -> dict:
        # A URL that is certain to be in any general web index.
        return {"urls": ["https://www.python.org/"]}


class TestBlopusRetrieverIntegration(RetrieversIntegrationTests):
    @property
    def retriever_constructor(self) -> Type[BlopusRetriever]:
        return BlopusRetriever

    @property
    def retriever_constructor_params(self) -> dict:
        return {"k": 10}

    @property
    def retriever_query_example(self) -> str:
        return "postgres logical replication"

    @property
    def num_results_arg_name(self) -> str:
        """Blopus sells results in blocks of ten, so `k` is the knob and it rounds up."""
        return "k"
