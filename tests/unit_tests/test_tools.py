from unittest.mock import Mock

import pytest
from pydantic import SecretStr
from seltz import FetchStatus, Seltz, SeltzConfigurationError

from langchain_seltz import SeltzAnswer, SeltzFetch, SeltzSearch


def _doc(url: str, content: str, published_date: str = "") -> Mock:
    doc = Mock()
    doc.url = url
    doc.content = content
    doc.published_date = published_date
    return doc


def test_search() -> None:
    client = Mock(spec=Seltz)
    client.search.return_value = Mock(
        documents=[
            _doc("https://example1.com", "Content 1", "2026-12-01"),
            _doc("https://example2.com", "Content 2"),
        ]
    )
    tool = SeltzSearch(client=client)

    result = tool.invoke({"query": "test query", "max_results": 2})

    client.search.assert_called_once_with("test query", max_results=2)
    assert result == [
        {
            "url": "https://example1.com",
            "content": "Content 1",
            "published_date": "2026-12-01",
        },
        {"url": "https://example2.com", "content": "Content 2"},
    ]


def test_search_default_max_results() -> None:
    client = Mock(spec=Seltz)
    client.search.return_value = Mock(documents=[])
    tool = SeltzSearch(client=client)

    assert tool.invoke({"query": "test query"}) == []
    client.search.assert_called_once_with("test query", max_results=10)


def test_fetch_leaves_out_failed_pages() -> None:
    ok = Mock(
        status=FetchStatus.FETCH_STATUS_OK,
        requested_url="https://example1.com",
        markdown="# Page 1",
    )
    failed = Mock(
        status=FetchStatus.FETCH_STATUS_ERROR,
        requested_url="https://example2.com",
        markdown="",
    )
    client = Mock(spec=Seltz)
    client.fetch.return_value = Mock(results=[ok, failed])
    tool = SeltzFetch(client=client)

    result = tool.invoke({"urls": ["https://example1.com", "https://example2.com"]})

    client.fetch.assert_called_once_with(
        ["https://example1.com", "https://example2.com"]
    )
    assert result == [{"url": "https://example1.com", "content": "# Page 1"}]


def test_fetch_rejects_more_than_20_urls() -> None:
    tool = SeltzFetch(client=Mock(spec=Seltz))
    urls = [f"https://example.com/{i}" for i in range(21)]

    with pytest.raises(ValueError, match="20"):
        tool.invoke({"urls": urls})


def test_answer() -> None:
    client = Mock(spec=Seltz)
    client.answer.return_value = Mock(
        answer="LangChain is a framework.",
        citations=[Mock(url="https://example1.com"), Mock(url="")],
    )
    tool = SeltzAnswer(client=client)

    result = tool.invoke({"query": "What is LangChain?"})

    client.answer.assert_called_once_with("What is LangChain?")
    assert result == {
        "answer": "LangChain is a framework.",
        "sources": ["https://example1.com"],
    }


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SELTZ_API_KEY", "env-key")
    tool = SeltzSearch()

    assert tool.seltz_api_key is not None
    assert tool.seltz_api_key.get_secret_value() == "env-key"
    assert tool.client is not None


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SELTZ_API_KEY", raising=False)

    with pytest.raises(SeltzConfigurationError):
        SeltzSearch()


def test_api_key_is_not_serialized() -> None:
    tool = SeltzSearch(seltz_api_key=SecretStr("secret-key"))

    assert "secret-key" not in str(tool.model_dump())
    assert "client" not in tool.model_dump()
