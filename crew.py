"""crew.py - CrewAI agents, tasks and the execution pipeline.

Per lead (sequential crew):
    Researcher --CompanyResearch--> Analyst --LeadAnalysis--> Copywriter --OutreachPackage--> UI

Mode B adds a one-agent discovery crew that turns "SaaS startups in Austin"
into a list of real companies before the main pipeline runs.
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import date
from typing import Callable, List, Optional, Type, TypeVar

from crewai import LLM, Agent, Crew, Process, Task
from dotenv import load_dotenv
from pydantic import BaseModel

from models import (
    CompanyResearch,
    DiscoveredCompanies,
    LeadAnalysis,
    LeadResult,
    OutreachPackage,
)
from tools import scrape_website_tool, web_search_tool

load_dotenv()

T = TypeVar("T", bound=BaseModel)
ProgressFn = Callable[[str, str], None]  # (stage, message)

PROVIDERS = {
    # Groq retired llama-3.3-70b-versatile on 2026-08-16; override with GROQ_MODEL if this changes.
    "groq": {"model": "groq/openai/gpt-oss-120b", "model_env": "GROQ_MODEL", "env": "GROQ_API_KEY"},
}

TONE_GUIDE = {
    "Professional": "Polished, respectful and concise. No slang, no exclamation marks.",
    "Direct & Casual": "Short sentences, conversational, like a note to a peer. Get to the point fast.",
    "Consultative": "Curious and advisory. Lead with an observation or question, not a pitch.",
}


# ── LLM ──────────────────────────────────────────────────────────────────────
class GroqLLM(LLM):
    """LiteLLM-backed Groq model that keeps native tool calling but never uses Instructor.

    Two gpt-oss-on-Groq quirks shape this class:
      1. Agent tools must be sent as real API tools. In text-only ReAct mode gpt-oss still emits
         native tool calls and Groq rejects them ("Tool choice is none, but model called a tool").
         So we keep CrewAI's default native function calling for tools.
      2. When a call carries `response_model`, CrewAI's LiteLLM path routes it through Instructor
         (forced tool call). gpt-oss answers with a tool named 'json' and Groq rejects it
         ("tool_use_failed"). So we drop `response_model` below.
    """

    # CrewAI's LiteLLM path answers any call that carries `response_model` through Instructor
    # (tool calling). We drop it: the task prompt already contains the JSON schema (see
    # `_json_contract`) and CrewAI validates the returned text against the Pydantic model.
    def call(self, messages, *args, response_model=None, **kwargs):
        return super().call(messages, *args, **kwargs)

    async def acall(self, messages, *args, response_model=None, **kwargs):
        return await super().acall(messages, *args, **kwargs)


def has_api_key(provider: str, api_key: Optional[str]) -> bool:
    return bool(api_key or os.getenv(PROVIDERS[provider]["env"]))


def build_llm(provider: str, api_key: Optional[str] = None) -> LLM:
    cfg = PROVIDERS[provider]
    model = os.getenv(cfg["model_env"], cfg["model"])
    if provider == "groq" and not model.startswith("groq/"):
        model = f"groq/{model}"  # LiteLLM routing prefix
    extra = {"reasoning_effort": "low"} if "gpt-oss" in model else {}  # reasoning models are slow by default
    return GroqLLM(model=model, api_key=api_key or os.getenv(cfg["env"]), temperature=0.3, **extra)


# ── Agents ───────────────────────────────────────────────────────────────────
def build_agents(llm: LLM) -> List[Agent]:
    common = dict(llm=llm, verbose=False, allow_delegation=False)

    researcher = Agent(
        role="Senior Lead Researcher",
        goal=(
            "Collect accurate, verifiable facts about the target company with web search "
            "and website scraping: overview, core products, recent news, tech signals and "
            "likely decision-maker roles."
        ),
        backstory=(
            "A meticulous B2B research analyst with 10 years of experience qualifying leads. "
            "You never invent facts; missing data is reported as null or an empty list."
        ),
        tools=[web_search_tool, scrape_website_tool],
        max_iter=5,
        **common,
    )
    analyst = Agent(
        role="B2B Strategy & Pain-Point Analyst",
        goal=(
            "Turn research into a qualification decision: 2-3 specific pain points, how the "
            "user's offer addresses them, and a strict 1-10 Lead Fit Score."
        ),
        backstory=(
            "A former management consultant. Skeptical by nature: 9-10 is rare and needs "
            "strong evidence; generic observations lower the score."
        ),
        max_iter=4,
        **common,
    )
    copywriter = Agent(
        role="Hyper-Personalized Cold Email Copywriter",
        goal=(
            "Write one short, tailored, non-spammy cold email and one LinkedIn connection "
            "note grounded in the research and pain points."
        ),
        backstory=(
            "A B2B outbound copywriter who knows one specific, verifiable detail beats ten "
            "flattering adjectives, and that a CTA must feel effortless to accept."
        ),
        max_iter=4,
        **common,
    )
    return [researcher, analyst, copywriter]


NO_INVENTION_RULE = (
    "TRUTHFULNESS RULES (strict): use ONLY facts from the research and from the user's offer. Never "
    "invent customers, case studies, pilots, statistics or percentages that the offer does not state. "
    "Present inferences about the company as questions or observations, not as facts.\n"
)


def _json_contract(model: Type[BaseModel]) -> str:
    """Explicit JSON schema appended to prompts so any model returns parseable output."""
    schema = json.dumps(model.model_json_schema(), separators=(",", ":"))
    return (
        "\n\nRESPONSE FORMAT: reply with ONLY one JSON object that validates against this JSON Schema. "
        f"No markdown fences, no commentary.\nSCHEMA: {schema}"
    )


# ── Tasks ────────────────────────────────────────────────────────────────────
def build_tasks(
    target: str,
    user_offer: str,
    tone: str,
    agents: List[Agent],
    on_progress: Optional[ProgressFn] = None,
    sender: str = "",
) -> List[Task]:
    researcher, analyst, copywriter = agents
    notify = on_progress or (lambda stage, msg: None)

    t_research = Task(
        description=(
            f"Research this company: {target}\n"
            f"Today's date is {date.today():%B %d, %Y}. Only call something 'recent news' if it happened "
            "within the last 12 months and state its month and year; otherwise set recent_news to null.\n\n"
            "1. Use the Web Search Tool to find the official website plus facts on products, "
            "recent news, tech stack signals and decision-maker roles.\n"
            "2. Use the Website Scraper Tool on the homepage (and /about if useful) to verify them.\n"
            "3. Fill every field of the schema. Use null or an empty list when data is unavailable. "
            "Never invent facts."
            + _json_contract(CompanyResearch)
        ),
        expected_output="ONLY a JSON object matching CompanyResearch. No markdown fences, no extra text.",
        agent=researcher,
        output_pydantic=CompanyResearch,
        callback=lambda out: notify("research_done", "Research complete"),
    )
    t_analyze = Task(
        description=(
            f'The user sells: "{user_offer}"\n\n'
            "Using the research, (1) list 2-3 SPECIFIC pain points, each tied to something concrete "
            "in the research; (2) explain in one paragraph why the offer fits; (3) give a strict "
            "Lead Fit Score 1-10 with reasoning (9-10 only for exceptional, evidence-backed fits); "
            "(4) name the single strongest outreach angle.\n"
            + NO_INVENTION_RULE
            + _json_contract(LeadAnalysis)
        ),
        expected_output="ONLY a JSON object matching LeadAnalysis. No markdown fences, no extra text.",
        agent=analyst,
        output_pydantic=LeadAnalysis,
        context=[t_research],
        callback=lambda out: notify("analysis_done", "Pain points identified and lead scored"),
    )
    signoff = (
        f"- Sign off with exactly this name: {sender}.\n" if sender
        else "- Do not add a signature or any placeholder like [Your Name]; end after the CTA.\n"
    )
    t_outreach = Task(
        description=(
            f'The user sells: "{user_offer}"\n'
            f"Tone: {tone}. {TONE_GUIDE.get(tone, '')}\n\n"
            "- Subject line: max 60 characters, specific, no clickbait.\n"
            "- Email: max 180 words, plain text. Open with ONE concrete detail from the research, "
            "connect it to a pain point, state the value in 1-2 sentences, end with a low-friction CTA.\n"
            "- LinkedIn note: under 280 characters, warm and specific.\n"
            "- No buzzword stuffing, no fake flattery, no ALL-CAPS.\n"
            f"{signoff}"
            f"{NO_INVENTION_RULE}"
            + _json_contract(OutreachPackage)
        ),
        expected_output="ONLY a JSON object matching OutreachPackage. No markdown fences, no extra text.",
        agent=copywriter,
        output_pydantic=OutreachPackage,
        context=[t_research, t_analyze],
        callback=lambda out: notify("outreach_done", "Outreach drafted"),
    )
    return [t_research, t_analyze, t_outreach]


# ── Helpers ──────────────────────────────────────────────────────────────────
def _extract(task_output, model: Type[T]) -> Optional[T]:
    """Prefer CrewAI's validated object; fall back to parsing the raw text as JSON."""
    parsed = getattr(task_output, "pydantic", None)
    if isinstance(parsed, model):
        return parsed
    raw = getattr(task_output, "raw", "") or ""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            return model.model_validate(json.loads(match.group(0)))
        except Exception:
            return None
    return None


_PLACEHOLDER = re.compile(r"\[(?:your |my )?(?:full )?(?:name|company|title|position|contact)[^\]]*\]", re.I)


def _strip_placeholders(pkg: Optional[OutreachPackage], sender: str) -> Optional[OutreachPackage]:
    """Safety net: models sometimes leave '[Your Name]' behind despite instructions."""
    if pkg is None:
        return None
    fix = lambda text: _PLACEHOLDER.sub(sender, text).rstrip()  # noqa: E731
    return pkg.model_copy(update={"email_body": fix(pkg.email_body), "linkedin_note": fix(pkg.linkedin_note)})


def _normalise_url(url: str) -> str:
    url = url.strip()
    return url if url.startswith(("http://", "https://")) else f"https://{url}"


# ── Mode B: discovery ────────────────────────────────────────────────────────
def discover_companies(
    niche: str, limit: int, provider: str, api_key: Optional[str] = None
) -> List[str]:
    """Return up to `limit` company website URLs for a niche + location query."""
    llm = build_llm(provider, api_key)
    scout = Agent(
        role="Market Discovery Specialist",
        goal="Find real, currently operating companies that match a niche and location.",
        backstory="You build prospect lists for B2B agencies and only list companies you verified in search results.",
        tools=[web_search_tool],
        llm=llm,
        verbose=False,
        allow_delegation=False,
        max_iter=5,
    )
    task = Task(
        description=(
            f'Find {limit} real companies for this niche/location: "{niche}".\n'
            "Search the web (try 2-3 different queries), skip directories, listicles and news sites, "
            "and return only each company's own official website."
            + _json_contract(DiscoveredCompanies)
        ),
        expected_output=f"A JSON object listing up to {limit} real companies with official websites.",
        agent=scout,
        output_pydantic=DiscoveredCompanies,
    )
    out = Crew(agents=[scout], tasks=[task], process=Process.sequential, verbose=False).kickoff()
    found = _extract(out.tasks_output[0], DiscoveredCompanies)
    if not found:
        return []
    seen, urls = set(), []
    for c in found.companies:
        url = _normalise_url(c.website)
        if url not in seen:
            seen.add(url)
            urls.append(url)
    return urls[:limit]


# ── Main pipeline ────────────────────────────────────────────────────────────
def run_crew_for_target(
    target: str,
    user_offer: str,
    tone: str,
    provider: str,
    api_key: Optional[str] = None,
    on_progress: Optional[ProgressFn] = None,
    max_rpm: Optional[int] = None,
    retries: int = 1,
    sender: str = "",
) -> LeadResult:
    """Run the 3-agent crew for ONE company; never raises."""
    result = LeadResult(target=target)
    for attempt in range(retries + 1):
        try:
            llm = build_llm(provider, api_key)
            agents = build_agents(llm)
            tasks = build_tasks(target, user_offer, tone, agents, on_progress, sender)
            crew = Crew(
                agents=agents,
                tasks=tasks,
                process=Process.sequential,
                verbose=False,
                max_rpm=max_rpm,
            )
            outputs = crew.kickoff().tasks_output
            result.research = _extract(outputs[0], CompanyResearch)
            result.analysis = _extract(outputs[1], LeadAnalysis)
            result.outreach = _strip_placeholders(_extract(outputs[2], OutreachPackage), sender)
            result.error = None if result.research else "The researcher returned no usable data."
            return result
        except Exception as exc:
            result.error = f"{type(exc).__name__}: {exc}"
            rate_limited = "rate" in str(exc).lower() or "429" in str(exc)
            if attempt < retries:
                time.sleep(20 if rate_limited else 3)
    return result
