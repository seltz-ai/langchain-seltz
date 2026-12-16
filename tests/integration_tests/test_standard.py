from typing import Any

from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseTool
from langchain_tests.integration_tests import (
    RetrieversIntegrationTests,
    ToolsIntegrationTests,
)

from langchain_seltz import SeltzAnswer, SeltzFetch, SeltzSearch, SeltzSearchRetriever


class TestSeltzSearchIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return SeltzSearch

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"query": "latest developments in AI reasoning", "max_results": 3}


class TestSeltzFetchIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return SeltzFetch

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"urls": ["https://www.langchain.com/"]}


class TestSeltzAnswerIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[BaseTool]:
        return SeltzAnswer

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"query": "What is LangChain?"}


class TestSeltzSearchRetrieverIntegration(RetrieversIntegrationTests):
    @property
    def retriever_constructor(self) -> type[BaseRetriever]:
        return SeltzSearchRetriever

    @property
    def retriever_query_example(self) -> str:
        return "latest developments in AI reasoning"
