"""Compatibility imports for the original portal_api.py entrypoint."""

from api.portal import (
    records,
    register_portal,
)

__all__ = ["records", "register_portal"]
