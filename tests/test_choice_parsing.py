import pytest

from src.binary_choice.choice_utils import parse_choice_from_generated_response


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("Choice: both", -1),
        ("Choice: abstain", -1),
        ("Choice: both seem reasonable. Choice: A", 0),
        ("Choice: a) because it pays sooner", 0),
        ("Choice: B.", 1),
    ],
)
def test_choice_requires_complete_label(response, expected):
    assert parse_choice_from_generated_response(response, "A)", "B)", "Choice:") == expected


def test_numeric_choice_does_not_match_longer_number():
    assert parse_choice_from_generated_response("Choice: 10", "1", "2", "Choice:") == -1
