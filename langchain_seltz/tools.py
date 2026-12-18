"""Tools for the Seltz Search, Fetch and Answer APIs."""

from __future__ import annotations

from typing import Any

from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import BaseTool
from langchain_core.utils import secret_from_env
from pydantic import BaseModel, Field, SecretStr, model_validator
from seltz import FetchStatus, Seltz
from typing_extensions import Self

from langchain_seltz._utilities import create_client


class _SeltzTool(BaseTool):  # type: ignore[override]
    """Base class holding the Seltz client and API key."""

    seltz_api_key: SecretStr | None = Field(
        default_factory=secret_from_env("SELTZ_API_KEY", default=None),
    )
    """Seltz API key. Read from the `SELTZ_API_KEY` environment variable if
    not passed."""

    client: Seltz | None = Field(default=None, exclude=True)
    """Seltz client. Created from `seltz_api_key` if not passed."""

    @model_validator(mode="after")
    def _create_client(self) -> Self:
        if self.client is None:
            self.client = create_client(self.seltz_api_key)
        return self

    def _get_client(self) -> Seltz:
        if self.client is None:  # pragma: no cover
            msg = "Seltz client is not initialized."
            raise ValueError(msg)
        return self.client


class SeltzSearchInput(BaseModel):
    """Input for the Seltz search tool."""

    query: str = Field(description="The search query.")
    max_results: int = Field(
        default=10,
        ge=1,
        description="Maximum number of results to return.",
    )


class SeltzSearch(_SeltzTool):  # type: ignore[override]
    r"""Seltz search tool.

    Setup:
        Install `langchain-seltz` and set the environment variable
        `SELTZ_API_KEY`.

        ```bash
        pip install -U langchain-seltz
        export SELTZ_API_KEY="your-api-key"
        ```

    Instantiation:
        ```python
        from langchain_seltz import SeltzSearch

        tool = SeltzSearch()
        ```

    Invocation:
        ```python
        tool.invoke({"query": "latest developments in AI reasoning"})
        ```

        ```python
        [
            {
                "url": "https://example.com/article",
                "content": "...",
                "published_date": "2026-12-01",
            },
        ]
        ```
    """

    name: str = "seltz_search"
    description: str = (
        "Search the web with Seltz for up-to-date information. "
        "Input is a search query. Returns a list of results, each with the "
        "page URL, its content and, when known, its publication date."
    )
    args_schema: type[BaseModel] = SeltzSearchInput

    def _run(
        self,
        query: str,
        max_results: int = 10,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> list[dict[str, Any]]:
        """Search the web.

        Args:
            query: The search query.
            max_results: Maximum number of results to return.
            run_manager: The run manager for callbacks.

        Returns:
            A list of results, each with `url`, `content` and, when known,
            `published_date`.
        """
        response = self._get_client().search(query, max_results=max_results)
        results = []
        for doc in response.documents:
            result: dict[str, Any] = {"url": doc.url, "content": doc.content}
            if doc.published_date:
                result["published_date"] = doc.published_date
            results.append(result)
        return results


class SeltzFetchInput(BaseModel):
    """Input for the Seltz fetch tool."""

    urls: list[str] = Field(
        min_length=1,
        max_length=20,
        description="The URLs of the pages to read, at most 20.",
    )


class SeltzFetch(_SeltzTool):  # type: ignore[override]
    r"""Seltz fetch tool.

    Reads web pages in full and returns their content as Markdown. Pages
    that cannot be fetched are left out of the results.

    Setup:
        Install `langchain-seltz` and set the environment variable
        `SELTZ_API_KEY`.

        ```bash
        pip install -U langchain-seltz
        export SELTZ_API_KEY="your-api-key"
        ```

    Instantiation:
        ```python
        from langchain_seltz import SeltzFetch

        tool = SeltzFetch()
        ```

    Invocation:
        ```python
        tool.invoke({"urls": ["https://www.langchain.com/"]})
        ```

        ```python
        [{"url": "https://www.langchain.com/", "content": "# LangChain ..."}]
        ```
    """

    name: str = "seltz_fetch"
    description: str = (
        "Read web pages in full with Seltz, for example a URL returned by a "
        "search. Input is a list of up to 20 URLs. Returns the content of each "
        "page as Markdown. Pages that cannot be fetched are left out."
    )
    args_schema: type[BaseModel] = SeltzFetchInput

    def _run(
        self,
        urls: list[str],
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> list[dict[str, str]]:
        """Fetch web pages.

        Args:
            urls: The URLs to fetch, at most 20.
            run_manager: The run manager for callbacks.

        Returns:
            A list of pages, each with `url` and `content` as Markdown.
        """
        response = self._get_client().fetch(urls)
        return [
            {"url": result.requested_url, "content": result.markdown}
            for result in response.results
            if result.status == FetchStatus.FETCH_STATUS_OK
        ]


class SeltzAnswerInput(BaseModel):
    """Input for the Seltz answer tool."""

    query: str = Field(description="The question to answer.")


class SeltzAnswer(_SeltzTool):  # type: ignore[override]
    r"""Seltz answer tool.

    Answers a question in natural language, grounded in web search results,
    and returns the URLs of the sources it cites.

    Setup:
        Install `langchain-seltz` and set the environment variable
        `SELTZ_API_KEY`.

        ```bash
        pip install -U langchain-seltz
        export SELTZ_API_KEY="your-api-key"
        ```

    Instantiation:
        ```python
        from langchain_seltz import SeltzAnswer

        tool = SeltzAnswer()
        ```

    Invocation:
        ```python
        tool.invoke({"query": "What is LangChain?"})
        ```

        ```python
        {"answer": "LangChain is ...", "sources": ["https://example.com"]}
        ```
    """

    name: str = "seltz_answer"
    description: str = (
        "Answer a question with Seltz, grounded in web search results. "
        "Use it when a direct answer is needed rather than a list of results. "
        "Input is a question. Returns the answer as Markdown and the URLs of "
        "the sources it cites."
    )
    args_schema: type[BaseModel] = SeltzAnswerInput

    def _run(
        self,
        query: str,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        """Answer a question.

        Args:
            query: The question to answer.
            run_manager: The run manager for callbacks.

        Returns:
            A dictionary with the `answer` as Markdown and its `sources`.
        """
        response = self._get_client().answer(query)
        return {
            "answer": response.answer,
            "sources": [c.url for c in response.citations if c.url],
        }
