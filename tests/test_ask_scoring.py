from scripts.ask_scoring import contains_any, normalise, score_answer

RIGHT = "retrieval:billing_checkpoint"
TRAP = "retrieval:billing_kickoff"
OTHER = "retrieval:hiring_planning"


def test_wording_is_matched_loosely():
    assert contains_any("We moved it to 10 December.", ["10 december"])
    assert contains_any("Moved to  the\n tenth of December", ["tenth of december"])
    assert not contains_any("We moved it to November.", ["10 december"])


def test_any_accepted_wording_counts():
    assert contains_any("The bonus is 50,000.", ["fifty thousand", "50,000"])
    assert contains_any("The bonus is fifty thousand.", ["fifty thousand", "50,000"])


def test_normalise_flattens_case_and_spacing():
    assert normalise("  Ten   December\n ") == "ten december"


def test_citing_the_right_meeting_and_saying_the_fact():
    score = score_answer(
        "You moved to 10 December.", [RIGHT], [RIGHT], answer_contains=["10 december"]
    )

    assert score.cited_correct
    assert score.key_fact_found
    assert not score.cited_stale
    assert not score.declined


def test_citing_the_right_meeting_but_getting_the_fact_wrong():
    # The dangerous case: it found the right passage and still answered wrongly.
    score = score_answer(
        "You are going live on 15 November.", [RIGHT], [RIGHT], answer_contains=["10 december"]
    )

    assert score.cited_correct
    assert not score.key_fact_found


def test_citing_the_stale_meeting_is_recorded():
    score = score_answer("Hosted checkout.", [TRAP], [RIGHT], trap=TRAP)

    assert not score.cited_correct
    assert score.cited_stale


def test_citing_several_meetings_counts_if_one_is_right():
    score = score_answer("...", [OTHER, RIGHT], [RIGHT])

    assert score.cited_correct


def test_citing_nothing_is_a_decline():
    score = score_answer("The meetings do not mention it.", [], [])

    assert score.declined
    assert not score.cited_correct


def test_a_question_with_no_key_fact_is_not_scored_on_wording():
    score = score_answer("Anything at all.", [RIGHT], [RIGHT])

    assert score.key_fact_found is None


def test_citing_the_stale_meeting_beside_the_right_one_is_not_a_fault():
    # Explaining a reversal needs both meetings: the original decision and the one that
    # overturned it. That is a good answer, not a stale one.
    score = score_answer(
        "Originally hosted, but later reversed to a custom page.",
        [TRAP, RIGHT],
        [RIGHT],
        trap=TRAP,
    )

    assert score.cited_correct
    assert not score.cited_stale


def test_citing_only_the_stale_meeting_is_still_a_fault():
    score = score_answer("Hosted checkout.", [TRAP], [RIGHT], trap=TRAP)

    assert not score.cited_correct
    assert score.cited_stale
