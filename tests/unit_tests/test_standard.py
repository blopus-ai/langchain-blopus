"""LangChain standard tests, unit tier.

These come from `langchain-tests` and are what LangChain expects a partner package to pass
before it is listed in their integration docs. They check the contract every tool in the
ecosystem is assumed to honour: it has a name, it has an input schema, that schema matches
what `_run` actually accepts, and it can be constructed from environment variables.

Nothing here touches the network.
"""

from typing import Tuple, Type

from langchain_core.tools import BaseTool
from langchain_tests.unit_tests import ToolsUnitTests

from langchain_blopus import BlopusFetch, BlopusSearch


class TestBlopusSearchUnit(ToolsUnitTests):
    @property
    def tool_constructor(self) -> Type[BaseTool]:
        return BlopusSearch

    @property
    def tool_constructor_params(self) -> dict:
        return {"api_key": "blp_live_unit_test"}

    @property
    def tool_invoke_params_example(self) -> dict:
        """An example of the args a model would pass in a tool call."""
        return {"query": "postgres logical replication"}

    @property
    def init_from_env_params(self) -> Tuple[dict, dict, dict]:
        """(env vars, constructor kwargs, attributes expected on the result)."""
        return (
            {"BLOPUS_API_KEY": "blp_live_from_env"},
            {},
            {"api_key": "blp_live_from_env"},
        )


class TestBlopusFetchUnit(ToolsUnitTests):
    @property
    def tool_constructor(self) -> Type[BaseTool]:
        return BlopusFetch

    @property
    def tool_constructor_params(self) -> dict:
        return {"api_key": "blp_live_unit_test"}

    @property
    def tool_invoke_params_example(self) -> dict:
        return {"urls": ["https://example.com/article"]}

    @property
    def init_from_env_params(self) -> Tuple[dict, dict, dict]:
        return (
            {"BLOPUS_API_KEY": "blp_live_from_env"},
            {},
            {"api_key": "blp_live_from_env"},
        )
