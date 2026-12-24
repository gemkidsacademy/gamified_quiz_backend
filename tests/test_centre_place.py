"""Quizzes and AI-written questions fit the country and state of the centre."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from centre_place import centre_place, place_rule  # noqa: E402


@pytest.mark.parametrize("time_zone,address,expected", [
    ("Australia/Sydney", "G05/320 Annangrove Road, Rouse Hill NSW 2155", ("Australia", "New South Wales")),
    ("Australia/Melbourne", "3 Scanlan Street, Bentleigh East VIC 3165", ("Australia", "Victoria")),
    # Time zone left at the default: the address still gives the right state.
    ("Australia/Sydney", "3 Scanlan Street, Bentleigh East, Victoria", ("Australia", "Victoria")),
    ("Australia/Sydney", "12 Victoria Road, Parramatta NSW 2150", ("Australia", "New South Wales")),
    ("Australia/Melbourne", None, ("Australia", "Victoria")),
    ("America/Chicago", "Site #203, 13113 Main St, Frisco, TX 75035", ("United States", "Texas")),
    ("America/Chicago", "1 Virginia Pkwy, McKinney, texas", ("United States", "Texas")),
    ("America/Los_Angeles", "1 Pike St, Seattle, WA 98101", ("United States", "Washington")),
    # Central time covers many states, so none is guessed.
    ("America/Chicago", "13113 Main St", ("United States", "")),
    ("Pacific/Auckland", "1 Queen St", ("New Zealand", "")),
])
def test_place_of_a_centre(time_zone, address, expected):
    assert centre_place(time_zone, address) == expected


@pytest.mark.parametrize("time_zone", [None, "", "Not/AZone"])
def test_an_unknown_time_zone_gives_no_place(time_zone):
    assert centre_place(time_zone, "Frisco, TX 75035") is None


def test_place_rule():
    assert "in Texas, United States." in place_rule("United States", "Texas")
    assert "in New Zealand." in place_rule("New Zealand", "")
