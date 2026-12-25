from datetime import date

from app.retrieval.context import with_meeting_context


def test_the_meeting_and_its_date_go_above_the_chunk():
    assert with_meeting_context("Billing Kickoff", date(2026, 10, 5), "Aditya: Right.") == (
        "Billing Kickoff (2026-10-05)\nAditya: Right."
    )


def test_a_meeting_with_no_title_still_gets_its_date():
    assert with_meeting_context(None, date(2026, 10, 5), "Aditya: Right.") == (
        "Meeting (2026-10-05)\nAditya: Right."
    )
