from typing import Any

from langchain_core.tools import BaseTool
from langchain_tests.unit_tests import ToolsUnitTests

from langchain_seltz import SeltzAnswer, SeltzFetch, SeltzSearch

_ENV: tuple[dict[str, str], dict[str, Any], dict[str, Any]] = (
    {"SELTZ_API_KEY": "test-key"},
    {},
    {"seltz_api_key": "test-key"},
)


class TestSeltzSearchUnit(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return SeltzSearch

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"seltz_api_key": "test-key"}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"query": "latest developments in AI reasoning", "max_results": 3}

    @property
    def init_from_env_params(
        self,
    ) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        return _ENV


class TestSeltzFetchUnit(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return SeltzFetch

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"seltz_api_key": "test-key"}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"urls": ["https://www.langchain.com/"]}

    @property
    def init_from_env_params(
        self,
    ) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        return _ENV


class TestSeltzAnswerUnit(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return SeltzAnswer

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"seltz_api_key": "test-key"}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"query": "What is LangChain?"}

    @property
    def init_from_env_params(
        self,
    ) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        return _ENV
