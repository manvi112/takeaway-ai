"""Small helpers for reading JSON that a language model produced.

Both the extraction pipeline and the question answering have to do the same two things to a
model's reply, so they live here rather than being written twice.
"""

import re

from pydantic import ValidationError

_CODE_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n?(.*?)\n?```\s*$", re.DOTALL)


def strip_code_fences(text: str) -> str:
    """Models sometimes wrap JSON in ```json fences even when told not to."""
    match = _CODE_FENCE.match(text)
    return match.group(1) if match else text


def describe_errors(error: ValidationError) -> str:
    """Short, readable error text. str(error) repeats the whole input, which is too noisy."""
    return "\n".join(
        f"- {'.'.join(str(part) for part in item['loc']) or 'response'}: {item['msg']}"
        for item in error.errors()
    )
