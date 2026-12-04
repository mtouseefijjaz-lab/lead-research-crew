"""tools.py - Custom CrewAI tools: web search + clean website scraping.

The docstring of each @tool function is the description the agent reads when
deciding whether and how to call it, so keep them precise.
"""

from __future__ import annotations

import ipaddress
import os
import re
import socket
import time
from typing import Optional
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

try:  # CrewAI >= 0.80
    from crewai.tools import tool
except ImportError:  # older releases
    from crewai_tools import tool  # type: ignore

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}
TIMEOUT = 15


# ── Helpers ──────────────────────────────────────────────────────────────────
def _is_public_url(url: str) -> bool:
    """Block localhost/private-network targets so the scraper can't be abused (SSRF)."""
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        for info in socket.getaddrinfo(parsed.hostname, None):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return False
        return True
    except Exception:
        return False


def _format(items: list[tuple[str, str, str]]) -> str:
    return "\n".join(f"- {t}\n  {u}\n  {s[:300]}" for t, u, s in items)


def _search_tavily(query: str, n: int) -> Optional[str]:
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        return None
    try:
        resp = requests.post(
            "https://api.tavily.com/search",
            json={"api_key": key, "query": query, "max_results": n},
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        rows = [(r.get("title", ""), r.get("url", ""), r.get("content", "")) for r in resp.json().get("results", [])]
        return _format(rows) or None
    except Exception:
        return None


def _search_serper(query: str, n: int) -> Optional[str]:
    key = os.getenv("SERPER_API_KEY")
    if not key:
        return None
    try:
        resp = requests.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": key, "Content-Type": "application/json"},
            json={"q": query, "num": n},
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        rows = [(r.get("title", ""), r.get("link", ""), r.get("snippet", "")) for r in resp.json().get("organic", [])]
        return _format(rows) or None
    except Exception:
        return None


def _search_ddg(query: str, n: int) -> str:
    try:
        from ddgs import DDGS  # new package name
    except ImportError:
        try:
            from duckduckgo_search import DDGS  # legacy name
        except ImportError:
            return "ERROR: install the search package: pip install ddgs"
    last_err = ""
    for attempt in range(2):  # DDG occasionally rate-limits; retry once
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=n))
            if results:
                return _format([(r.get("title", ""), r.get("href", ""), r.get("body", "")) for r in results])
            return f"No results found for: {query}"
        except Exception as exc:
            last_err = str(exc)
            time.sleep(1.5)
    return f"ERROR: search failed: {last_err}"


# ── Tool 1 ───────────────────────────────────────────────────────────────────
@tool("Web Search Tool")
def web_search_tool(query: str) -> str:
    """Search the web and return titles, URLs and snippets. Use it to find a
    company's official website, recent news, funding, hiring signals, tech stack
    and decision-makers, or to discover companies in a niche.

    Args:
        query: A focused search query, e.g. "Acme Corp recent funding news".
    """
    n = 6
    return _search_tavily(query, n) or _search_serper(query, n) or _search_ddg(query, n)


# ── Tool 2 ───────────────────────────────────────────────────────────────────
@tool("Website Scraper Tool")
def scrape_website_tool(url: str) -> str:
    """Fetch a public web page and return its cleaned, readable text (no
    navigation, scripts or styling). Use it on a company homepage, /about or
    /blog page to verify products, positioning and technology signals.

    Args:
        url: Full page URL, e.g. "https://example.com/about".
    """
    max_chars = 3000
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    if not _is_public_url(url):
        return f"ERROR: refusing to fetch non-public or invalid URL: {url}"

    try:
        resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
        resp.raise_for_status()
    except requests.RequestException as exc:
        return f"ERROR: could not fetch {url}: {exc}"

    if "html" not in resp.headers.get("Content-Type", "html"):
        return f"ERROR: {url} is not an HTML page."

    soup = BeautifulSoup(resp.text, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""
    meta = soup.find("meta", attrs={"name": "description"})
    description = meta.get("content", "").strip() if meta else ""

    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg"]):
        tag.decompose()

    root = soup.find("main") or soup.find("article") or soup.body or soup
    text = root.get_text(separator="\n", strip=True)
    text = re.sub(r"\n{2,}", "\n", text)

    if not text:
        return f"ERROR: no readable text found at {url}"

    header = f"TITLE: {title}\nMETA: {description}\n---\n"
    return (header + text)[:max_chars]
