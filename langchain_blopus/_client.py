"""Client construction, shared by the tools and the retriever.

Everything HTTP lives in the `blopus` package. This module only decides which credentials
to use and turns a missing key into an error a developer can act on, rather than a 401 from
somewhere deep in a chain.
"""

from __future__ import annotations

import os
from typing import Any, Optional

_MISSING_KEY = (
    "No Blopus API key. Pass api_key=... or set the BLOPUS_API_KEY environment variable. "
    "Create a key at https://blopus.ai/app"
)


def _resolve_key(api_key: Optional[str]) -> str:
    key = api_key or os.environ.get("BLOPUS_API_KEY")
    if not key:
        raise ValueError(_MISSING_KEY)
    return key


def _kwargs(base_url: Optional[str], timeout: Optional[float]) -> dict:
    out: dict = {}
    if base_url:
        out["base_url"] = base_url
    if timeout is not None:
        out["timeout"] = timeout
    return out


def build_client(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: Optional[float] = None,
) -> Any:
    from blopus import Blopus

    return Blopus(api_key=_resolve_key(api_key), **_kwargs(base_url, timeout))


def build_async_client(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: Optional[float] = None,
) -> Any:
    from blopus import AsyncBlopus

    return AsyncBlopus(api_key=_resolve_key(api_key), **_kwargs(base_url, timeout))
