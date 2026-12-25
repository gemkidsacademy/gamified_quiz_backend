"""The Profile Score on Selective readiness reports.

The Department counts the four tests of the Selective High School Placement
Test equally (placement procedures PD-2002-0006-06). Reports made before
Gem AI did the same keep the weights they were made with.
"""
SUBJECTS = ("reading", "maths", "thinking", "writing")
WEIGHTS = (0.25, 0.25, 0.25, 0.25)
EARLIER_WEIGHTS = (0.30, 0.30, 0.25, 0.15)


def _weighted(percents, weights):
    return round(sum(percent * weight for percent, weight in zip(percents, weights)), 2)


def _made_with_earlier_weights(row):
    if row is None or row.profile_score is None:
        return False
    saved = [getattr(row, f"{subject}_percent") or 0 for subject in SUBJECTS]
    matches = [abs(_weighted(saved, weights) - row.profile_score) < 0.02
               for weights in (EARLIER_WEIGHTS, WEIGHTS)]
    return matches == [True, False]


def profile_score(reading, maths, thinking, writing, row=None):
    """All four are percentages. row is the report already saved, if there is one.

    Call this before changing the row: opening a report works it out again.
    """
    weights = EARLIER_WEIGHTS if _made_with_earlier_weights(row) else WEIGHTS
    return _weighted((reading, maths, thinking, writing), weights)
