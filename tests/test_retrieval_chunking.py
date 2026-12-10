from app.retrieval.chunking import split_into_chunks

TRANSCRIPT = "\n".join(
    [
        "Nikhil: Good morning everyone.",
        "Shreya: I will finish the designs by Wednesday.",
        "Aarav: I will start the API on Monday.",
        "Ritu: I will update the playbook once it is live.",
    ]
)


def test_a_short_transcript_is_one_chunk():
    assert split_into_chunks(TRANSCRIPT) == [TRANSCRIPT]


def test_an_empty_transcript_has_no_chunks():
    assert split_into_chunks("   \n\n  ") == []


def test_turns_are_grouped_up_to_the_limit():
    chunks = split_into_chunks(TRANSCRIPT, max_chars=80, overlap_turns=0)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 80


def test_no_turn_is_cut_in_half():
    chunks = split_into_chunks(TRANSCRIPT, max_chars=80, overlap_turns=0)

    returned = "\n".join(chunks).splitlines()
    assert returned == TRANSCRIPT.splitlines()  


def test_each_chunk_repeats_the_last_turn_of_the_one_before():
    chunks = split_into_chunks(TRANSCRIPT, max_chars=120, overlap_turns=1)

    assert len(chunks) > 1
    for earlier, later in zip(chunks, chunks[1:], strict=False):
        assert later.splitlines()[0] == earlier.splitlines()[-1]


def test_blank_lines_are_dropped():
    chunks = split_into_chunks("Aarav: one.\n\n\nRitu: two.")

    assert chunks == ["Aarav: one.\nRitu: two."]


def test_a_turn_longer_than_the_limit_is_broken_on_word_boundaries():
    long_turn = "Devansh: " + " ".join(["word"] * 200)

    chunks = split_into_chunks(long_turn, max_chars=100, overlap_turns=0)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 100
    assert "".join(chunks).count("word") == 200 


def test_the_last_chunk_is_never_only_repeated_turns():
    chunks = split_into_chunks(TRANSCRIPT, max_chars=120, overlap_turns=1)

    last = chunks[-1].splitlines()
    assert len(last) > 1 


def test_an_overlap_that_would_crowd_out_new_content_is_dropped():

    chunks = split_into_chunks(TRANSCRIPT, max_chars=90, overlap_turns=1)

    assert chunks[1].splitlines()[0] != chunks[0].splitlines()[-1]
