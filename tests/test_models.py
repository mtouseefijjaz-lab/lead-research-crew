import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pytest
from pydantic import ValidationError

from models import LeadAnalysis, LeadResult, OutreachPackage


def _analysis(score):
    return dict(pain_points=["a"], why_our_offer_fits="x", fit_score=score, reasoning="r", best_outreach_angle="b")


def test_score_bounds():
    assert LeadAnalysis(**_analysis(7)).fit_score == 7
    for bad in (0, 11):
        with pytest.raises(ValidationError):
            LeadAnalysis(**_analysis(bad))


def test_empty_pain_points_rejected():
    data = _analysis(5) | {"pain_points": []}
    with pytest.raises(ValidationError):
        LeadAnalysis(**data)


def test_outreach_is_trimmed_not_rejected():
    o = OutreachPackage(subject_line="word " * 30, email_body="hi", linkedin_note="word " * 100)
    assert len(o.subject_line) <= 60
    assert len(o.linkedin_note) < 280


def test_export_row_uses_edited_email():
    o = OutreachPackage(subject_line="s", email_body="old", linkedin_note="n")
    row = LeadResult(target="x", outreach=o).export_row(email_override="edited")
    assert row["email_body"] == "edited"
