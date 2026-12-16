"""Shared helpers for the Seltz integration."""

from __future__ import annotations

from pydantic import SecretStr
from seltz import Seltz


def create_client(api_key: SecretStr | None) -> Seltz:
    """Create a Seltz client.

    Args:
        api_key: The Seltz API key. When `None`, the client reads the
            `SELTZ_API_KEY` environment variable.

    Returns:
        A Seltz client.
    """
    return Seltz(api_key=api_key.get_secret_value() if api_key else None)
