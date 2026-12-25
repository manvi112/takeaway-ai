"""The meeting header that goes in front of a chunk before a model judges it.

Only the bare chunk is stored, so what the answering model is later asked to quote from
stays clean.
"""

from datetime import date


def with_meeting_context(title: str | None, meeting_date: date, text: str) -> str:
    """Put the meeting and its date above the chunk."""
    return f"{title or 'Meeting'} ({meeting_date.isoformat()})\n{text}"
