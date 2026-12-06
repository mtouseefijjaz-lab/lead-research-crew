# 🎯 Autonomous B2B Lead Research & Outreach Crew

A multi-agent AI application that researches B2B companies on the live web, scores how well
they fit **your** offer, and writes a personalised cold email and LinkedIn note for each one.
Every hand-off between agents is validated with strict **Pydantic v2** schemas.

**Stack:** CrewAI · Pydantic v2 · Streamlit · DuckDuckGo / Tavily / Serper · BeautifulSoup · Pandas · Groq

🚀 **Live Interactive Demo:** https://lead-research-crew.streamlit.app/

---

## ✨ Features

| | |
|---|---|
| **Two input modes** | Mode A: paste up to 10 companies or URLs, or upload a CSV. Mode B: describe a niche ("SaaS startups in Austin") and a discovery agent finds real companies first. |
| **3-agent pipeline** | Senior Lead Researcher → B2B Strategy & Pain-Point Analyst → Cold Email Copywriter |
| **Guaranteed structure** | `output_pydantic` on every task; scores are range-checked, subject lines and LinkedIn notes are auto-trimmed to their limits |
| **Live progress** | Real per-stage updates (research → analysis → outreach) streamed into `st.status` |
| **Lead dashboard** | Hot / Warm / Cold fit badges, metrics, score filter and sorting, editable emails |
| **Export** | CSV and Excel including your edited emails |
| **LLM** | Groq `openai/gpt-oss-120b`, key from `.env` or the sidebar (change the model with `GROQ_MODEL`) |
| **Safe scraping** | The scraper refuses localhost/private-network URLs (SSRF guard) and handles timeouts and non-HTML pages |
| **Rate-limit controls** | Delay between leads, requests-per-minute cap, automatic retry on 429s |

## 🧩 Architecture

```mermaid
flowchart LR
    UI[Streamlit UI<br/>offer · tone · keys] --> M{Input mode}
    M -- B: niche --> D[Discovery Agent<br/>DiscoveredCompanies]
    M -- A: list / CSV --> T[Target companies]
    D --> T
    T --> R
    subgraph Crew [CrewAI sequential crew per company]
        R[Agent 1 · Senior Lead Researcher<br/>search + scrape] -- CompanyResearch --> A[Agent 2 · Strategy Analyst<br/>pain points + fit score 1-10]
        A -- LeadAnalysis --> W[Agent 3 · Copywriter<br/>email + LinkedIn note]
    end
    W -- OutreachPackage --> C[Lead cards<br/>editable emails]
    C --> X[CSV / Excel export]
```

## 🚀 Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env          # macOS/Linux: cp .env.example .env  → add your key(s)
streamlit run app.py
```

Open [http://localhost:8501] in your browser, click **Load 3 sample companies**, then **Run Crew**.

Run the tests: `pytest -q`

## 📁 Project structure

```
app.py            Streamlit dashboard
crew.py           LLM factory, agents, tasks, discovery + execution pipeline
models.py         Pydantic v2 schemas (CompanyResearch, LeadAnalysis, OutreachPackage, ...)
tools.py          @tool web search + safe website scraper
tests/            Schema and export tests
```

## 💡 Notes

- Use 1–3 companies for live demos to keep cost and latency low; Groq is the fastest option.
- Search quality improves a lot with a free Tavily or Serper key (optional in `.env`).
- Outreach is a draft: review every email before sending and follow CAN-SPAM / GDPR rules.

## 🛣️ Roadmap

CRM push (HubSpot / Airtable), email-finder integration, A/B subject variants, hierarchical manager agent.

---


## 👨‍💻 Author
**Muhammad Touseef** — *Agentic AI & Automation Engineer*  
🔗 [LinkedIn](https://www.linkedin.com/in/muhammad-touseeeef-ai/)
🌐 [Portfolio](https://portfolio-ys1.pages.dev/)
📧 mtouseefijazz@gmail.com
