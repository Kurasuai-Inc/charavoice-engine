"""Request correlation shared with speech preprocessing workers."""

from contextvars import ContextVar

speech_request_id: ContextVar[str | None] = ContextVar("speech_request_id", default=None)
