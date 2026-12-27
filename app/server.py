"""Compatibility imports for the original server.py entrypoint."""

from api.application import (
    create_app,
)

__all__ = ["create_app"]
