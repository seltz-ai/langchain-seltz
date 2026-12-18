"""Retriever for the Seltz Search API."""

from __future__ import annotations

from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.utils import secret_from_env
from pydantic import Field, SecretStr, model_validator
from seltz import Seltz
from typing_extensions import Self

from langchain_seltz._utilities import create_client


class SeltzSearchRetriever(BaseRetriever):
    """Seltz search retriever.

    Setup:
        Install `langchain-seltz` and set the environment variable
        `SELTZ_API_KEY`.

        ```bash
        pip install -U langchain-seltz
        export SELTZ_API_KEY="your-api-key"
        ```

    Instantiation:
        ```python
        from langchain_seltz import SeltzSearchRetriever

        retriever = SeltzSearchRetriever(k=5)
        ```

    Usage:
        ```python
        docs = retriever.invoke("latest developments in AI reasoning")
        for doc in docs:
            print(doc.metadata["url"])
            print(doc.page_content[:200])
        ```
    """

    k: int = Field(default=10, ge=1)
    """Number of documents to return. Can be overridden per call with
    `invoke(query, k=...)`."""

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

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
        **kwargs: Any,
    ) -> list[Document]:
        """Search the web and return the results as documents.

        Args:
            query: The search query.
            run_manager: The run manager for callbacks.
            **kwargs: Accepts `k` to override the number of documents.

        Returns:
            A list of documents with the page content and, in the metadata,
            the `url` and, when known, the `published_date`.
        """
        if self.client is None:  # pragma: no cover
            msg = "Seltz client is not initialized."
            raise ValueError(msg)
        k = kwargs.get("k", self.k)
        response = self.client.search(query, max_results=k)
        documents = []
        for doc in response.documents:
            metadata: dict[str, Any] = {"url": doc.url}
            if doc.published_date:
                metadata["published_date"] = doc.published_date
            documents.append(Document(page_content=doc.content, metadata=metadata))
        return documents
