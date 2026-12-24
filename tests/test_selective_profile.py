"""The four Selective tests count equally, except in reports already made."""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from selective_profile import profile_score


def saved(score, *percents):
    names = ("reading_percent", "maths_percent", "thinking_percent", "writing_percent")
    return SimpleNamespace(profile_score=score, **dict(zip(names, percents)))


def test_new_reports_count_the_four_tests_equally():
    assert profile_score(80, 80, 80, 40) == 70
    assert profile_score(80, 80, 80, 40, saved(None, None, None, None, None)) == 70


def test_a_report_already_made_keeps_its_weights():
    assert profile_score(80, 80, 80, 40, saved(74, 80, 80, 80, 40)) == 74
    # Also when a mark in it changed.
    assert profile_score(80, 80, 80, 60, saved(74, 80, 80, 80, 40)) == 77


def test_a_report_made_with_equal_weights_keeps_them():
    assert profile_score(80, 80, 80, 40, saved(70, 80, 80, 80, 40)) == 70
