# langchain-seltz

[![PyPI - Version](https://img.shields.io/pypi/v/langchain-seltz?label=%20)](https://pypi.org/project/langchain-seltz/#history)
[![PyPI - License](https://img.shields.io/pypi/l/langchain-seltz)](https://opensource.org/licenses/MIT)

This package connects [Seltz](https://seltz.ai?utm_source=langchain&utm_medium=integration&utm_campaign=marketplace), the web search API for AI agents, to [LangChain](https://www.langchain.com/). It gives your agents and RAG pipelines four components:

| Component | Type | What it does |
|-----------|------|--------------|
| `SeltzSearch` | Tool | Searches the web and returns each result's URL, content and publication date |
| `SeltzFetch` | Tool | Reads up to 20 pages in full and returns their content as Markdown |
| `SeltzAnswer` | Tool | Answers a question, grounded in web search, with the URLs it cites |
| `SeltzSearchRetriever` | Retriever | Returns web search results as LangChain `Document` objects |

## Installation

```bash
pip install -U langchain-seltz
```

Get an API key from the [Seltz Console](https://console.seltz.ai?utm_source=langchain&utm_medium=integration&utm_campaign=marketplace) and set it as an environment variable:

```bash
export SELTZ_API_KEY="your-api-key"
```

You can also pass it directly, for example `SeltzSearch(seltz_api_key="your-api-key")`.

## Tools

```python
from langchain_seltz import SeltzAnswer, SeltzFetch, SeltzSearch

search = SeltzSearch()
results = search.invoke({"query": "latest developments in AI reasoning", "max_results": 5})
# [{"url": "...", "content": "...", "published_date": "..."}, ...]

fetch = SeltzFetch()
pages = fetch.invoke({"urls": [results[0]["url"]]})
# [{"url": "...", "content": "# Page title ..."}]

answer = SeltzAnswer()
response = answer.invoke({"query": "What is LangChain?"})
# {"answer": "LangChain is ...", "sources": ["https://..."]}
```

`SeltzFetch` leaves out pages it could not fetch.

### With an agent

```python
from langchain.agents import create_agent
from langchain_seltz import SeltzAnswer, SeltzFetch, SeltzSearch

agent = create_agent(
    model="openai:gpt-5.2",
    tools=[SeltzSearch(), SeltzFetch(), SeltzAnswer()],
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "What are the latest developments in AI reasoning?"}]}
)
print(result["messages"][-1].content)
```

## Retriever

```python
from langchain_seltz import SeltzSearchRetriever

retriever = SeltzSearchRetriever(k=5)
docs = retriever.invoke("latest developments in AI reasoning")

for doc in docs:
    print(doc.metadata["url"])
    print(doc.page_content[:200])
```

Each `Document` carries the page content in `page_content` and the `url` (and, when known, the `published_date`) in its metadata. Pass `k` to `invoke` to change the number of results for one call.

## Development

```bash
uv run --group test pytest tests/unit_tests
SELTZ_API_KEY="your-api-key" uv run --group test pytest tests/integration_tests
uv run --group lint ruff check . && uv run --group lint ruff format --check .
uv run --group typing --group test mypy langchain_seltz tests
```

## License

MIT
