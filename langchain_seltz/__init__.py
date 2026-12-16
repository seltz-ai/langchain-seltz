"""LangChain integration for Seltz."""

from importlib import metadata

from langchain_seltz.retrievers import SeltzSearchRetriever
from langchain_seltz.tools import SeltzAnswer, SeltzFetch, SeltzSearch

try:
    __version__ = metadata.version(__package__ or "langchain-seltz")
except metadata.PackageNotFoundError:  # pragma: no cover
    __version__ = ""

__all__ = [
    "SeltzAnswer",
    "SeltzFetch",
    "SeltzSearch",
    "SeltzSearchRetriever",
    "__version__",
]
