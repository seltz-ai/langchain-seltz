from unittest.mock import Mock

from langchain_core.documents import Document
from seltz import Seltz

from langchain_seltz import SeltzSearchRetriever


def _doc(url: str, content: str, published_date: str = "") -> Mock:
    doc = Mock()
    doc.url = url
    doc.content = content
    doc.published_date = published_date
    return doc


def test_retriever() -> None:
    client = Mock(spec=Seltz)
    client.search.return_value = Mock(
        documents=[
            _doc("https://example1.com", "Content 1", "2026-12-01"),
            _doc("https://example2.com", "Content 2"),
        ]
    )
    retriever = SeltzSearchRetriever(k=2, client=client)

    docs = retriever.invoke("test query")

    client.search.assert_called_once_with("test query", max_results=2)
    assert docs == [
        Document(
            page_content="Content 1",
            metadata={"url": "https://example1.com", "published_date": "2026-12-01"},
        ),
        Document(page_content="Content 2", metadata={"url": "https://example2.com"}),
    ]


def test_retriever_k_at_invoke() -> None:
    client = Mock(spec=Seltz)
    client.search.return_value = Mock(documents=[])
    retriever = SeltzSearchRetriever(client=client)

    retriever.invoke("test query", k=3)

    client.search.assert_called_once_with("test query", max_results=3)


async def test_retriever_async() -> None:
    client = Mock(spec=Seltz)
    client.search.return_value = Mock(documents=[_doc("https://example.com", "C")])
    retriever = SeltzSearchRetriever(client=client)

    docs = await retriever.ainvoke("test query")

    assert len(docs) == 1
    assert docs[0].metadata["url"] == "https://example.com"
