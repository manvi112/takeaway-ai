"""Splitting a transcript into pieces small enough to search.

This is not the same job as app/extraction/chunking.py. That one makes pieces big enough for
the model to find action items in (thousands of characters). These pieces each become one
vector, so they have to be small and about one thing: a vector of a whole meeting is the
average of everything said in it, which is close to nothing in particular.
"""

MAX_CHARS = 900  # roughly 200 tokens, well inside the embedding model's 512-token limit
OVERLAP_TURNS = 1


def _length(turns: list[str]) -> int:
    """How long these turns are once joined by newlines."""
    return sum(len(turn) + 1 for turn in turns)


def _split_long_turn(turn: str, max_chars: int) -> list[str]:
    """Break one very long turn on word boundaries, so no piece is over the limit."""
    pieces: list[str] = []
    current = ""
    for word in turn.split():
        candidate = f"{current} {word}".strip()
        if current and len(candidate) > max_chars:
            pieces.append(current)
            current = word
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def split_into_chunks(
    transcript: str,
    *,
    max_chars: int = MAX_CHARS,
    overlap_turns: int = OVERLAP_TURNS,
) -> list[str]:
    """Group whole speaker turns into chunks of at most `max_chars`.

    Turns are kept whole so a chunk never starts or ends mid-sentence. Each chunk repeats the
    last `overlap_turns` turns of the one before it, so a commitment is never separated from
    the question that prompted it.
    """
    turns: list[str] = []
    for line in transcript.splitlines():
        line = line.strip()
        if not line:
            continue
        if len(line) > max_chars:
            turns.extend(_split_long_turn(line, max_chars))
        else:
            turns.append(line)

    chunks: list[str] = []
    current: list[str] = []
    carried = 0  # how many turns at the start of `current` were repeated from the last chunk

    for turn in turns:
        if current and _length(current) + len(turn) > max_chars:
            chunks.append("\n".join(current))
            carry = current[-overlap_turns:] if overlap_turns else []
            if _length(carry) > max_chars // 2:
                carry = []  # an overlap that big would leave no room for new content
            current = list(carry)
            carried = len(carry)
        current.append(turn)

    if len(current) > carried:  # the leftover is more than just repeated turns
        chunks.append("\n".join(current))
    return chunks
