"""Headless UI smoke test: runs the real Streamlit script with the crew stubbed out."""
import pathlib

from streamlit.testing.v1 import AppTest

import crew
from models import CompanyResearch, LeadAnalysis, LeadResult, OutreachPackage

APP = str(pathlib.Path(__file__).resolve().parents[1] / "app.py")


def fake_result(target, *args, **kwargs):
    return LeadResult(
        target=target,
        research=CompanyResearch(company_name="Notion", website="https://notion.so", overview="Workspace.",
                                 core_products=["Docs"], decision_maker_roles=["VP Support"]),
        analysis=LeadAnalysis(pain_points=["Growing tickets"], why_our_offer_fits="Fits.", fit_score=9,
                              reasoning="Strong.", best_outreach_angle="Deflection"),
        outreach=OutreachPackage(subject_line="Hello Notion", email_body="Hi team", linkedin_note="Hi!"),
    )


def test_sample_run_renders_cards_and_exports(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "sk-test-not-real")
    monkeypatch.setattr(crew, "run_crew_for_target", fake_result)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    next(b for b in at.button if "sample" in b.label).click().run()
    assert len(at.session_state["targets_text"].splitlines()) == 3
    next(b for b in at.button if "Run Crew" in b.label).click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.session_state["results"]) == 3
    assert any("HOT" in m.value for m in at.markdown)


def test_missing_key_blocks_run(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_area(key="targets_text").set_value("Acme").run()
    next(b for b in at.button if "Run Crew" in b.label).click().run()
    assert any("API key" in e.value for e in at.error)


def test_second_run_never_shows_first_runs_email(monkeypatch):
    """Regression: widgets keyed only by index kept the previous run's email text."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-not-real")

    def result_for(name):
        def fake(target, *args, **kwargs):
            r = fake_result(target)
            r.research.company_name = name
            r.outreach.email_body = f"Email written for {name}"
            return r
        return fake

    monkeypatch.setattr(crew, "run_crew_for_target", result_for("Linear"))
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_area(key="targets_text").set_value("linear.app").run()
    next(b for b in at.button if "Run Crew" in b.label).click().run()
    assert at.text_area(key=f"email_{at.session_state['run_id']}_0").value == "Email written for Linear"

    monkeypatch.setattr(crew, "run_crew_for_target", result_for("Google"))
    at.text_area(key="targets_text").set_value("google.com").run()
    next(b for b in at.button if "Run Crew" in b.label).click().run()
    assert not at.exception
    assert at.text_area(key=f"email_{at.session_state['run_id']}_0").value == "Email written for Google"
