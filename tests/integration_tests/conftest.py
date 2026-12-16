import os
from pathlib import Path

import pytest

_HERE = Path(__file__).parent


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if os.environ.get("SELTZ_API_KEY"):
        return
    skip = pytest.mark.skip(reason="SELTZ_API_KEY not set")
    for item in items:
        if _HERE in item.path.parents and "compile" not in item.keywords:
            item.add_marker(skip)
