"""Runs the REAL CrewAI pipeline end to end with a scripted LLM (no API key, no network)."""
import json

import pytest
from crewai import BaseLLM

import crew
import models as models_mod
from models import LeadResult

RESEARCH = dict(company_name="Notion", website="https://www.notion.so", overview="Workspace software.",
                core_products=["Docs", "Projects"], recent_news=None, tech_stack=["React"],
                decision_maker_roles=["VP Support"], raw_notes="")
ANALYSIS = dict(pain_points=["Support volume growing"], why_our_offer_fits="AI agents deflect tickets.",
                fit_score=8, reasoning="Strong fit.", best_outreach_angle="Ticket deflection")
OUTREACH = dict(subject_line="Notion support, 60% faster", email_body="Hi - saw Notion Projects launch...",
                linkedin_note="Hi! Loved Notion Projects. Would love to connect.")


class ScriptedLLM(BaseLLM):
    """Answers each agent according to its role; the researcher calls a tool first."""
    model: str = "scripted"
    calls: list = []

    def call(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None,
             from_agent=None, response_model=None):
        text = messages if isinstance(messages, str) else json.dumps(messages)
        self.calls.append(text)
        if "Lead Researcher" in text and "Observation" not in text:
            return ('Thought: I should search.\nAction: Web Search Tool\n'
                    'Action Input: {"query": "Notion official website"}')
        payload = (RESEARCH if "Lead Researcher" in text else
                   ANALYSIS if "Pain-Point Analyst" in text else OUTREACH)
        return f"Thought: I now know the final answer\nFinal Answer: {json.dumps(payload)}"

    def supports_function_calling(self) -> bool:
        return False


def test_full_pipeline_returns_validated_models(monkeypatch):
    stages = []
    monkeypatch.setattr(crew, "build_llm", lambda provider, key=None: ScriptedLLM(model="scripted"))
    res = crew.run_crew_for_target("Notion", "We sell AI agents", "Professional", "groq",
                                   on_progress=lambda s, m: stages.append(s), retries=0)
    assert isinstance(res, LeadResult) and res.error is None, res.error
    assert res.research.company_name == "Notion"
    assert res.analysis.fit_score == 8
    assert res.outreach.subject_line.startswith("Notion")
    assert stages == ["research_done", "analysis_done", "outreach_done"]


def test_pipeline_failure_is_captured_not_raised(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no key")
    monkeypatch.setattr(crew, "build_llm", boom)
    res = crew.run_crew_for_target("X", "o", "Professional", "groq", retries=0)
    assert res.error and "no key" in res.error and not res.ok


def test_niche_discovery_returns_normalised_unique_urls(monkeypatch):
    class Scout(ScriptedLLM):
        def call(self, messages, *a, **k):
            data = {"companies": [{"company_name": "A", "website": "acme.io"},
                                  {"company_name": "A again", "website": "https://acme.io"},
                                  {"company_name": "B", "website": "https://beta.dev"}]}
            return f"Thought: done\nFinal Answer: {json.dumps(data)}"
    monkeypatch.setattr(crew, "build_llm", lambda provider, key=None: Scout(model="scripted"))
    assert crew.discover_companies("SaaS in Austin", 5, "groq") == ["https://acme.io", "https://beta.dev"]


def test_groq_llm_keeps_native_tool_calling():
    """Regression: text-only ReAct makes gpt-oss emit native tool calls that Groq rejects."""
    llm = crew.build_llm("groq", "k" * 20)
    assert llm.supports_function_calling() is True
    assert llm.model == "groq/openai/gpt-oss-120b"


def test_prose_answer_is_converted_without_tool_calling(monkeypatch):
    """Copywriter answers in prose first; the plain-text converter must still produce OutreachPackage."""
    class ProseFirst(ScriptedLLM):
        def call(self, messages, *a, response_model=None, **k):  # mirrors GroqLLM: ignores response_model
            text = messages if isinstance(messages, str) else json.dumps(messages)
            if "Copywriter" in text and "Final Answer" not in text and "convert" not in text.lower():
                return "Thought: done\nFinal Answer: Subject: Hello Notion\n\nHi team, loved Projects. Open to a call?"
            return super().call(messages, *a, **k)
    monkeypatch.setattr(crew, "build_llm", lambda provider, key=None: ProseFirst(model="scripted"))
    res = crew.run_crew_for_target("Notion", "We sell AI agents", "Professional", "groq", retries=0)
    assert res.error is None, res.error
    assert res.outreach is not None and res.outreach.subject_line


def test_groq_llm_drops_response_model_so_instructor_is_never_used(monkeypatch):
    seen = {}

    def recorder(self, messages, *args, **kwargs):
        seen.update(kwargs)
        return "{}"
    monkeypatch.setattr(crew.LLM, "call", recorder)
    llm = crew.build_llm("groq", "k" * 20)
    llm.call([{"role": "user", "content": "hi"}], response_model=models_mod.LeadAnalysis)
    assert "response_model" not in seen


def test_every_task_prompt_embeds_the_json_schema():
    tasks = crew.build_tasks("X", "offer", "Professional", crew.build_agents(crew.build_llm("groq", "k" * 20)))
    for task, field in zip(tasks, ("overview", "fit_score", "linkedin_note")):
        assert "RESPONSE FORMAT" in task.description and field in task.description


def test_real_groqllm_through_litellm_mock(monkeypatch):
    """End to end through the real LiteLLM code path (mock_response, no network or key needed)."""
    union = {**RESEARCH, **ANALYSIS, **OUTREACH}  # extra fields are ignored by each model
    reply = "Thought: I now know the final answer\nFinal Answer: " + json.dumps(union)
    real_build = crew.build_llm

    def build(provider, key=None):
        llm = real_build(provider, key or "k" * 20)
        llm.additional_params = {**(getattr(llm, "additional_params", None) or {}), "mock_response": reply}
        return llm
    monkeypatch.setattr(crew, "build_llm", build)
    res = crew.run_crew_for_target("Notion", "We sell AI agents", "Professional", "groq", retries=0)
    assert res.error is None, res.error
    assert res.analysis.fit_score == 8 and res.outreach.subject_line.startswith("Notion")


def test_researcher_sends_real_tools_to_the_api_and_no_response_format(monkeypatch):
    """Mocks litellm.completion and inspects what would actually be sent to Groq."""
    import litellm
    union = {**RESEARCH, **ANALYSIS, **OUTREACH}
    sent = []

    def fake_completion(**params):
        sent.append(params)
        has_tool_result = any(m.get("role") == "tool" for m in params["messages"])
        if params.get("tools") and not has_tool_result:
            call = litellm.ChatCompletionMessageToolCall(
                id="c1", type="function",
                function=litellm.utils.Function(name="web_search_tool", arguments='{"query": "Notion"}'))
            msg = litellm.Message(role="assistant", content=None, tool_calls=[call])
        else:
            msg = litellm.Message(role="assistant", content=json.dumps(union))
        return litellm.ModelResponse(choices=[litellm.Choices(message=msg, finish_reason="stop", index=0)])

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(crew, "build_llm", lambda provider, key=None: crew.GroqLLM(
        model="groq/openai/gpt-oss-120b", api_key="k" * 20))
    res = crew.run_crew_for_target("Notion", "We sell AI agents", "Professional", "groq", retries=0)
    assert res.error is None, res.error
    assert res.outreach is not None and res.analysis.fit_score == 8
    assert any(p.get("tools") for p in sent), "researcher must receive real API tools"
    assert not any(p.get("response_model") or p.get("response_format") for p in sent)


def test_prompts_forbid_invented_facts_and_handle_signature():
    agents = crew.build_agents(crew.build_llm("groq", "k" * 20))
    with_name = crew.build_tasks("X", "offer", "Professional", agents, sender="Ali Khan, Acme AI")
    without = crew.build_tasks("X", "offer", "Professional", agents)
    for tasks in (with_name, without):
        assert "Never invent customers, case studies, pilots" in tasks[1].description
        assert "Never invent customers, case studies, pilots" in tasks[2].description
        assert "Subject line: max 60 characters" in tasks[2].description   # nothing lost by the signature logic
    assert "Sign off with exactly this name: Ali Khan, Acme AI" in with_name[2].description
    assert "Do not add a signature" in without[2].description


def test_leftover_placeholders_are_cleaned():
    from models import OutreachPackage
    pkg = OutreachPackage(subject_line="s", email_body="Hi,\n\nCall?\n\nBest regards,\n[Your Name]",
                          linkedin_note="Hi! - [Your Name]")
    assert crew._strip_placeholders(pkg, "Ali Khan").email_body.endswith("Best regards,\nAli Khan")
    assert crew._strip_placeholders(pkg, "").email_body.endswith("Best regards,")
    assert crew._strip_placeholders(None, "x") is None
