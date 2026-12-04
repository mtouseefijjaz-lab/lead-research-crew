"""models.py - Pydantic v2 schemas for every structured agent output.

Each CrewAI task binds one of these models through `output_pydantic`, so the
LLM is asked for JSON matching the schema and the result is validated before
it reaches the next agent or the UI.
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


def _trim(text: str, limit: int) -> str:
    """Trim on a word boundary so a slightly long LLM answer never fails the run."""
    text = text.strip()
    if len(text) <= limit:
        return text
    cut = text[: limit - 1].rsplit(" ", 1)[0].rstrip(",.;:- ")
    return cut + "…"


# ── Mode B: discovery ────────────────────────────────────────────────────────
class DiscoveredCompany(BaseModel):
    company_name: str = Field(description="Real company name.")
    website: str = Field(description="Official website URL starting with https://")


class DiscoveredCompanies(BaseModel):
    """Companies found for a niche/location query (Mode B)."""

    companies: List[DiscoveredCompany] = Field(
        description="Real companies matching the niche. Never invent companies."
    )


# ── Agent 1 ──────────────────────────────────────────────────────────────────
class CompanyResearch(BaseModel):
    """Structured web-research result for a single target company."""

    company_name: str = Field(description="Official company name.")
    website: Optional[str] = Field(default=None, description="Primary website URL or null.")
    overview: str = Field(description="2-3 sentence overview: what they do, size, market.")
    core_products: List[str] = Field(default_factory=list, description="Main products or services.")
    recent_news: Optional[str] = Field(
        default=None, description="One recent launch, hiring push or funding event, or null."
    )
    tech_stack: List[str] = Field(
        default_factory=list, description="Technologies or integrations detected or mentioned."
    )
    decision_maker_roles: List[str] = Field(
        default_factory=list, description="Likely buyer job titles, e.g. 'VP of Operations'."
    )
    raw_notes: str = Field(default="", description="Other useful facts found during research.")


# ── Agent 2 ──────────────────────────────────────────────────────────────────
class LeadAnalysis(BaseModel):
    """Pain-point analysis and qualification of a researched lead."""

    pain_points: List[str] = Field(
        description="2-3 specific, evidence-based business bottlenecks tied to the research."
    )
    why_our_offer_fits: str = Field(description="One paragraph mapping the offer to the pain points.")
    fit_score: int = Field(description="Lead Fit Score from 1 (poor) to 10 (perfect). Be strict.")
    reasoning: str = Field(description="2-3 sentence justification of the score.")
    best_outreach_angle: str = Field(description="The single strongest hook for outreach.")

    @field_validator("fit_score")
    @classmethod
    def _score_range(cls, v: int) -> int:
        if not 1 <= v <= 10:
            raise ValueError(f"fit_score must be between 1 and 10, got {v}")
        return v

    @field_validator("pain_points")
    @classmethod
    def _has_pain_points(cls, v: List[str]) -> List[str]:
        if not v:
            raise ValueError("pain_points must contain at least one item")
        return v


# ── Agent 3 ──────────────────────────────────────────────────────────────────
class OutreachPackage(BaseModel):
    """Final deliverable: one cold email and one LinkedIn note per lead."""

    subject_line: str = Field(description="Specific, curiosity-driven subject, max 60 characters.")
    email_body: str = Field(
        description=(
            "Plain-text cold email under 180 words: personalised hook with a real company "
            "detail, value proposition tied to the pain points, low-friction CTA."
        )
    )
    linkedin_note: str = Field(description="LinkedIn connection note, under 280 characters.")

    @field_validator("subject_line")
    @classmethod
    def _subject(cls, v: str) -> str:
        return _trim(v, 60)

    @field_validator("linkedin_note")
    @classmethod
    def _note(cls, v: str) -> str:
        return _trim(v, 279)


# ── Pipeline result container (what the UI stores and exports) ───────────────
class LeadResult(BaseModel):
    target: str
    research: Optional[CompanyResearch] = None
    analysis: Optional[LeadAnalysis] = None
    outreach: Optional[OutreachPackage] = None
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.research is not None

    def export_row(self, email_override: Optional[str] = None) -> dict:
        r, a, o = self.research, self.analysis, self.outreach
        return {
            "company_name": r.company_name if r else self.target,
            "website": (r.website if r else "") or "",
            "overview": r.overview if r else "",
            "core_products": "; ".join(r.core_products) if r else "",
            "recent_news": (r.recent_news if r else "") or "",
            "tech_stack": "; ".join(r.tech_stack) if r else "",
            "decision_maker_roles": "; ".join(r.decision_maker_roles) if r else "",
            "pain_points": " | ".join(a.pain_points) if a else "",
            "fit_score": a.fit_score if a else None,
            "score_reasoning": a.reasoning if a else "",
            "best_outreach_angle": a.best_outreach_angle if a else "",
            "subject_line": o.subject_line if o else "",
            "email_body": (email_override or (o.email_body if o else "")),
            "linkedin_note": o.linkedin_note if o else "",
            "error": self.error or "",
        }
