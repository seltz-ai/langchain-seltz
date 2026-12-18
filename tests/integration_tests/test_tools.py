from langchain_seltz import SeltzAnswer, SeltzFetch, SeltzSearch


def test_search_returns_results() -> None:
    results = SeltzSearch().invoke({"query": "what is LangChain", "max_results": 3})

    assert 0 < len(results) <= 3
    assert all(r["url"] and r["content"] for r in results)


def test_fetch_returns_markdown() -> None:
    pages = SeltzFetch().invoke({"urls": ["https://www.langchain.com/"]})

    assert len(pages) == 1
    assert pages[0]["url"] == "https://www.langchain.com/"
    assert pages[0]["content"]


def test_answer_returns_answer_and_sources() -> None:
    result = SeltzAnswer().invoke({"query": "What is LangChain?"})

    assert result["answer"]
    assert isinstance(result["sources"], list)
