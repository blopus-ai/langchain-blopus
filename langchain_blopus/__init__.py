"""Blopus integration for LangChain.

Blopus is a web search and fetch API backed by its own crawler and index.

    from langchain_blopus import BlopusSearch, BlopusFetch, BlopusRetriever
"""

from langchain_blopus.retrievers import BlopusRetriever
from langchain_blopus.tools import BlopusFetch, BlopusSearch

__all__ = ["BlopusSearch", "BlopusFetch", "BlopusRetriever", "__version__"]

__version__ = "0.1.0"
