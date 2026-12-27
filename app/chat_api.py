"""Compatibility imports for the original chat_api.py entrypoint."""

from api.chat import (
    NoRedirect,
    local_request,
    status,
    register_chat,
)

__all__ = ["NoRedirect", "local_request", "status", "register_chat"]
