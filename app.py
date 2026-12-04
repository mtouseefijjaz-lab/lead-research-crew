"""app.py - Autonomous B2B Lead Research & Outreach Crew (Streamlit UI).

Run:  streamlit run app.py
"""

from __future__ import annotations

import html
import io
import time

import pandas as pd
import streamlit as st

from crew import PROVIDERS, discover_companies, has_api_key, run_crew_for_target
from models import LeadResult

st.set_page_config(page_title="B2B Lead Research Crew", page_icon="🎯", layout="wide")

SAMPLE_COMPANIES = ["https://www.notion.so", "https://zapier.com", "https://linear.app"]
DEFAULT_OFFER = "We build custom AI agents that automate customer support and cut response times by 60%."

# ── Styling ──────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {background: linear-gradient(135deg,#4f46e5 0%,#7c3aed 55%,#db2777 100%);
       padding: 2rem 2.2rem; border-radius: 18px; color: #fff; margin-bottom: 1.4rem;}
.hero h1 {margin: 0 0 .4rem 0; font-size: 2rem; color: #fff;}
.hero p {margin: 0; opacity: .92; font-size: 1.02rem;}
.chips span {display:inline-block; background: rgba(255,255,255,.18); border-radius: 999px;
             padding: .2rem .75rem; margin: .8rem .4rem 0 0; font-size: .8rem;}
.pill {display:inline-block; padding:.25rem .8rem; border-radius:999px; font-weight:700; font-size:.85rem; color:#fff;}
.pill.hot {background:#16a34a;} .pill.warm {background:#d97706;} .pill.cold {background:#dc2626;}
.lead-title {font-size:1.25rem; font-weight:700; margin-right:.6rem;}
.tag {display:inline-block; background: rgba(124,58,237,.12); color:#7c3aed; border-radius:8px;
      padding:.1rem .55rem; margin:.15rem .25rem .15rem 0; font-size:.8rem;}
.muted {opacity:.7; font-size:.85rem;}
div[data-testid="stMetric"] {background: rgba(124,58,237,.07); border-radius:14px; padding:.8rem 1rem;}
</style>
""",
    unsafe_allow_html=True,
)

# ── State ────────────────────────────────────────────────────────────────────
st.session_state.setdefault("results", [])
st.session_state.setdefault("targets_text", "")


def load_sample() -> None:
    st.session_state["targets_text"] = "\n".join(SAMPLE_COMPANIES)


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎯 Lead Outreach Crew")
    st.caption("CrewAI · Pydantic v2 · Streamlit")

    st.markdown("### 🤖 LLM")
    provider = "groq"
    st.caption(f"Groq · {PROVIDERS[provider]['model'].split('/', 1)[1]}")
    api_key = st.text_input("Groq API key (optional if set in .env)", type="password", placeholder="gsk_...")

    st.markdown("### 💼 Your Offer")
    user_offer = st.text_area("What do you sell?", value=DEFAULT_OFFER, height=110)
    sender = st.text_input("Your name & company (email signature)", placeholder="Ali Khan, Acme AI").strip()

    st.markdown("### ✍️ Tone")
    tone = st.selectbox("Email tone", ["Professional", "Direct & Casual", "Consultative"])

    st.markdown("### ⏱️ Rate limits")
    delay_seconds = st.slider("Delay between leads (s)", 0, 30, 3)
    max_rpm = st.slider("Max LLM requests / minute", 5, 60, 30, help="Lower this on the free Groq tier.")

# ── Hero ─────────────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="hero">
  <h1>Autonomous B2B Lead Research &amp; Outreach Crew</h1>
  <p>Three AI agents research each company, qualify the fit against your offer, and write a
  personalised cold email plus LinkedIn note — validated with strict Pydantic schemas.</p>
  <div class="chips"><span>🔍 Researcher</span><span>🧠 Strategy Analyst</span>
  <span>✍️ Copywriter</span><span>📥 CSV / Excel export</span></div>
</div>
""",
    unsafe_allow_html=True,
)

# ── Input ────────────────────────────────────────────────────────────────────
mode = st.radio(
    "Lead input mode",
    ["A · Target company list", "B · Niche lead discovery"],
    horizontal=True,
)

targets: list[str] = []
niche = ""
discover_count = 5

if mode.startswith("A"):
    left, right = st.columns([3, 2])
    with left:
        st.text_area(
            "Company names or websites (one per line, max 10)",
            key="targets_text",
            height=150,
            placeholder="Acme Corp\nhttps://example.com\nGlobex Inc",
        )
        targets = [ln.strip() for ln in st.session_state["targets_text"].splitlines() if ln.strip()]
    with right:
        csv_file = st.file_uploader("…or upload a CSV (company_name, website)", type=["csv"])
        if csv_file:
            try:
                df_in = pd.read_csv(csv_file)
                df_in.columns = [c.strip().lower() for c in df_in.columns]
                for _, row in df_in.iterrows():
                    site = str(row.get("website", "")).strip()
                    name = str(row.get("company_name", "")).strip()
                    value = site if site and site != "nan" else name
                    if value and value != "nan":
                        targets.append(value)
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")
        st.button("✨ Load 3 sample companies", on_click=load_sample, width="stretch")
    targets = list(dict.fromkeys(targets))[:10]
    if len(targets) == 10:
        st.caption("Limited to the first 10 companies.")
else:
    c1, c2 = st.columns([3, 1])
    niche = c1.text_input("Niche & location", placeholder="SaaS startups in Austin")
    discover_count = c2.slider("Companies to find", 1, 10, 5)
    st.info("Agent 0 searches the web for real companies in this niche, then the crew researches each one.")

can_run = bool(targets) if mode.startswith("A") else bool(niche.strip())
run_clicked = st.button("🚀 Run Crew", type="primary", disabled=not can_run)

# ── Execution ────────────────────────────────────────────────────────────────
if run_clicked:
    if not user_offer.strip():
        st.error("Please describe your offer in the sidebar first.")
        st.stop()
    if not has_api_key(provider, api_key.strip() or None):
        st.error(f"No {provider.upper()} API key found. Paste one in the sidebar or add it to `.env`.")
        st.stop()
    key = api_key.strip() or None

    if mode.startswith("B"):
        with st.status(f"🧭 Discovering companies for “{niche}”…", expanded=True) as disc:
            discovery_error = None
            try:
                targets = discover_companies(niche.strip(), discover_count, provider, key)
            except Exception as exc:
                targets, discovery_error = [], f"{type(exc).__name__}: {exc}"
            if targets:
                disc.update(label=f"✅ Found {len(targets)} companies", state="complete")
                st.write("\n".join(f"- {t}" for t in targets))
            else:
                disc.update(label="❌ No companies found — try a broader niche", state="error")
                if discovery_error:
                    st.error(discovery_error)
        if not targets:
            st.stop()

    st.session_state["results"] = []
    st.session_state["run_id"] = st.session_state.get("run_id", 0) + 1  # fresh widget keys per run
    overall = st.progress(0.0, text="Starting…")
    for idx, target in enumerate(targets):
        with st.status(f"🏢 {target}", expanded=True) as status:
            st.write("🔍 **Researching** — searching the web and scraping the website…")
            lead_start = time.perf_counter()

            def on_progress(stage: str, msg: str, _s=status) -> None:
                labels = {
                    "research_done": "🧠 **Analyzing pain points & scoring lead…**",
                    "analysis_done": "✍️ **Drafting outreach…**",
                    "outreach_done": "📨 Outreach ready",
                }
                try:
                    st.write(f"✔ {msg} ({time.perf_counter() - lead_start:.0f}s)")
                    if stage in labels and stage != "outreach_done":
                        st.write(labels[stage])
                except Exception:
                    pass  # progress display must never break the crew

            res = run_crew_for_target(
                target, user_offer, tone, provider, key,
                on_progress=on_progress, max_rpm=max_rpm, sender=sender,
            )
            if res.ok:
                score = res.analysis.fit_score if res.analysis else "–"
                status.update(label=f"✅ {res.research.company_name} · fit {score}/10 · {time.perf_counter() - lead_start:.0f}s", state="complete", expanded=False)
            else:
                status.update(label=f"❌ {target} failed", state="error")
                st.error(res.error or "Unknown error")
        st.session_state["results"].append(res.model_dump())
        overall.progress((idx + 1) / len(targets), text=f"{idx + 1} of {len(targets)} companies done")
        if delay_seconds and idx < len(targets) - 1:
            time.sleep(delay_seconds)
    overall.empty()

# ── Results ──────────────────────────────────────────────────────────────────
results = [LeadResult.model_validate(r) for r in st.session_state["results"]]
run_id = st.session_state.get("run_id", 0)
if results:
    st.divider()
    good = [r for r in results if r.ok and r.analysis]
    scores = [r.analysis.fit_score for r in good]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Companies processed", len(results))
    m2.metric("Successful", len(good))
    m3.metric("Average fit score", f"{sum(scores) / len(scores):.1f}" if scores else "–")
    m4.metric("Hot leads (8+)", sum(s >= 8 for s in scores))

    f1, f2 = st.columns([2, 1])
    min_score = f1.slider("Minimum fit score", 1, 10, 1)
    sort_by_score = f2.toggle("Sort by fit score", value=True)

    indexed = list(enumerate(results))
    if sort_by_score:
        indexed.sort(key=lambda p: p[1].analysis.fit_score if p[1].analysis else 0, reverse=True)

    export_rows = []
    for i, res in indexed:
        r, a, o = res.research, res.analysis, res.outreach
        if not res.ok:
            st.warning(f"**{res.target}** — {res.error}")
            continue
        score = a.fit_score if a else 0
        if score < min_score:
            continue

        tier = "hot" if score >= 8 else "warm" if score >= 5 else "cold"
        label = {"hot": "HOT", "warm": "WARM", "cold": "COLD"}[tier]
        with st.container(border=True):
            st.markdown(
                f'<span class="lead-title">{html.escape(r.company_name)}</span>'
                f'<span class="pill {tier}">{label} · {score}/10</span><br>'
                f'<span class="muted">{html.escape(r.website or "no website found")}</span>',
                unsafe_allow_html=True,
            )
            if a:
                st.progress(score / 10)

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**🔍 Research**")
                st.write(r.overview)
                if r.core_products:
                    st.markdown(" ".join(f'<span class="tag">{html.escape(p)}</span>' for p in r.core_products), unsafe_allow_html=True)
                if r.recent_news:
                    st.markdown(f"**News:** {r.recent_news}")
                if r.tech_stack:
                    st.markdown("**Tech signals:** " + ", ".join(r.tech_stack))
                if r.decision_maker_roles:
                    st.caption("Likely buyers: " + " · ".join(r.decision_maker_roles))
            with c2:
                st.markdown("**🧠 Pain points & fit**")
                if a:
                    for p in a.pain_points:
                        st.markdown(f"- {p}")
                    st.markdown(f"**Why it fits:** {a.why_our_offer_fits}")
                    st.markdown(f"**Score reasoning:** {a.reasoning}")
                    st.markdown(f"**Best angle:** {a.best_outreach_angle}")
                else:
                    st.caption("Analysis unavailable.")

            email_text = None
            if o:
                st.markdown("**✍️ Outreach**")
                st.text_input("Subject", value=o.subject_line, key=f"subj_{run_id}_{i}", disabled=True)
                email_text = st.text_area("Email (editable — edits are exported)", value=o.email_body, height=220, key=f"email_{run_id}_{i}")
                st.caption(f"LinkedIn note · {len(o.linkedin_note)}/280 characters")
                st.code(o.linkedin_note, language=None, wrap_lines=True)
            export_rows.append(res.export_row(email_override=email_text))

    if export_rows:
        st.divider()
        st.subheader("📥 Export")
        df = pd.DataFrame(export_rows)
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Leads")
        e1, e2 = st.columns(2)
        e1.download_button(
            "⬇️ Download All Leads & Emails (CSV)",
            data=df.to_csv(index=False).encode("utf-8-sig"),
            file_name="leads_outreach.csv",
            mime="text/csv",
            width="stretch",
        )
        e2.download_button(
            "⬇️ Download All Leads & Emails (Excel)",
            data=buf.getvalue(),
            file_name="leads_outreach.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
