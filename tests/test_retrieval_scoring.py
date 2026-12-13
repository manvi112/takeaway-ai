from scripts.retrieval_scoring import distinct_in_order, score_question

RIGHT = "retrieval:billing_checkpoint"
TRAP = "retrieval:billing_kickoff"
OTHER = "retrieval:hiring_planning"


def test_several_chunks_of_one_meeting_count_once():
    assert distinct_in_order([RIGHT, RIGHT, OTHER, RIGHT]) == [RIGHT, OTHER]


def test_the_right_meeting_first_is_a_perfect_score():
    score = score_question([RIGHT, OTHER], [RIGHT])

    assert score.hit
    assert score.rank == 1
    assert score.reciprocal_rank == 1.0
    assert score.recall == 1.0


def test_rank_counts_meetings_not_chunks():
    # Three chunks of the wrong meeting, then the right one: that is rank 2, not rank 4.
    score = score_question([OTHER, OTHER, OTHER, RIGHT], [RIGHT])

    assert score.rank == 2
    assert score.reciprocal_rank == 0.5


def test_a_miss_scores_zero():
    score = score_question([OTHER, TRAP], [RIGHT])

    assert not score.hit
    assert score.rank is None
    assert score.reciprocal_rank == 0.0
    assert score.recall == 0.0


def test_finding_one_of_two_sources_is_half_recall():
    score = score_question([RIGHT, OTHER], [RIGHT, TRAP])

    assert score.hit  # it found something correct
    assert score.recall == 0.5  # but only half of what the question needed


def test_the_stale_meeting_coming_first_is_recorded():
    score = score_question([TRAP, RIGHT], [RIGHT], trap=TRAP)

    assert score.hit  # the right answer was there
    assert score.rank == 2
    assert score.trap_outranked_answer  # but the stale one was shown first


def test_a_trap_below_the_answer_is_not_held_against_it():
    score = score_question([RIGHT, TRAP], [RIGHT], trap=TRAP)

    assert not score.trap_outranked_answer


def test_a_trap_retrieved_when_nothing_correct_was_counts_against_it():
    score = score_question([TRAP, OTHER], [RIGHT], trap=TRAP)

    assert not score.hit
    assert score.trap_outranked_answer
