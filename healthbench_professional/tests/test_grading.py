from healthbench_professional.grading import length_adjusted_score, parse_verdict, rubric_score


def test_rubric_score_counts_negative_points_against_positive_total() -> None:
    assert rubric_score([5, 3, -4], [True, False, True]) == (5 - 4) / 8


def test_length_adjustment_is_zero_at_center_and_penalizes_padding() -> None:
    assert length_adjusted_score(0.5, "x" * 2000) == 0.5
    assert length_adjusted_score(0.5, "x" * 2500) == 0.5 - 0.0147


def test_parse_verdict_accepts_fenced_json_only_with_boolean() -> None:
    assert parse_verdict('```json\n{"criteria_met": true, "explanation": "ok"}\n```') == {
        "criteria_met": True,
        "explanation": "ok",
    }
    assert parse_verdict('{"criteria_met": "yes"}') is None
