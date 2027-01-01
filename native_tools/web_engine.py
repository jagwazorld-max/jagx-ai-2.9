"""JagX AI 2.9 - Safe, SSRF-guarded Live Web Research Engine.

Uses zero external AI APIs: queries public open encyclopedic/search endpoints
(Wikipedia REST + MediaWiki Search + DuckDuckGo Instant Answer JSON) and supports
fetching public http/https URLs with strict SSRF IP validation, timeouts,
size caps, and clean HTML-to-text extraction.
"""
from __future__ import annotations

import html
import ipaddress
import json
import re
import socket
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional

USER_AGENT = "JagX-AI-2.9-ResearchBot/1.0 (local independent AI workbench)"
MAX_FETCH_BYTES = 200_000
TIMEOUT_SEC = 7


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = 0
        self._parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in ("script", "style", "noscript", "svg", "nav", "footer", "header"):
            self._skip += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "noscript", "svg", "nav", "footer", "header") and self._skip > 0:
            self._skip -= 1
        elif tag in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"):
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip == 0:
            txt = data.strip()
            if txt:
                self._parts.append(txt + " ")

    def text(self) -> str:
        raw = html.unescape("".join(self._parts))
        raw = re.sub(r"[ \t]+", " ", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


def _is_safe_public_url(url: str) -> tuple[bool, str]:
    try:
        parsed = urllib.parse.urlparse(url.strip())
    except Exception:
        return False, "Invalid URL"
    if parsed.scheme not in ("http", "https"):
        return False, "Only http/https URLs are allowed"
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "Missing hostname"
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        return False, "Blocked local hostname"
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as e:
        return False, f"DNS resolution failed: {e}"
    for info in infos:
        ip_str = info[4][0]
        try:
            ip = ipaddress.ip_address(ip_str)
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_multicast
                or ip.is_reserved
                or ip.is_unspecified
            ):
                return False, f"Blocked non-public IP address ({ip_str})"
        except ValueError:
            return False, "Invalid resolved IP"
    return True, "ok"


def _http_get(url: str, accept: str = "application/json,text/html;q=0.9") -> bytes:
    safe, reason = _is_safe_public_url(url)
    if not safe:
        raise PermissionError(f"SSRF guard: {reason}")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
    with urllib.request.urlopen(req, timeout=TIMEOUT_SEC) as resp:
        ctype = resp.headers.get("Content-Type", "")
        if not any(t in ctype.lower() for t in ("json", "text", "html", "xml", "plain")):
            raise ValueError(f"Unsupported content type: {ctype}")
        return resp.read(MAX_FETCH_BYTES)


def fetch_url_text(url: str, max_chars: int = 2400) -> Dict[str, Any]:
    try:
        raw = _http_get(url)
        decoded = raw.decode("utf-8", errors="replace")
        # Title extraction
        tm = re.search(r"<title[^>]*>([\s\S]*?)</title>", decoded, re.I)
        title = html.unescape(tm.group(1).strip()) if tm else url
        if "<html" in decoded.lower() or "<p" in decoded.lower() or "<body" in decoded.lower():
            ex = _TextExtractor()
            ex.feed(decoded)
            body = ex.text()
        else:
            body = decoded.strip()
        return {
            "ok": True,
            "url": url,
            "title": title[:160],
            "content": body[:max_chars],
            "bytes_read": len(raw),
        }
    except Exception as e:
        return {"ok": False, "url": url, "error": str(e)}


def web_search(query: str, max_results: int = 5) -> Dict[str, Any]:
    """Queries DuckDuckGo Instant Answer + Wikipedia Search/Summary APIs safely."""
    q = query.strip()
    if not q:
        return {"ok": False, "query": q, "results": [], "error": "Empty query"}
    results: List[Dict[str, str]] = []
    errors: List[str] = []

    # 1. Wikipedia Search API (fast, clean factual summaries, reliable)
    try:
        enc = urllib.parse.quote_plus(q)
        wiki_search_url = (
            f"https://en.wikipedia.org/w/api.php?action=query&list=search"
            f"&srsearch={enc}&srlimit={max_results}&format=json"
        )
        data = json.loads(_http_get(wiki_search_url).decode("utf-8", errors="replace"))
        for item in data.get("query", {}).get("search", [])[:max_results]:
            title = item.get("title", "")
            snippet = re.sub(r"<[^>]+>", "", html.unescape(item.get("snippet", "")))
            slug = urllib.parse.quote(title.replace(" ", "_"))
            url = f"https://en.wikipedia.org/wiki/{slug}"
            # Grab richer intro extract for top 2 hits
            if len(results) < 2 and title:
                try:
                    sum_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
                    sdata = json.loads(_http_get(sum_url).decode("utf-8", errors="replace"))
                    if sdata.get("extract"):
                        snippet = str(sdata["extract"])[:600]
                except Exception:
                    pass
            results.append({"source": "Wikipedia", "title": title, "url": url, "snippet": snippet})
    except Exception as e:
        errors.append(f"Wikipedia: {e}")

    # 2. DuckDuckGo Instant Answer API
    try:
        enc = urllib.parse.quote_plus(q)
        ddg_url = f"https://api.duckduckgo.com/?q={enc}&format=json&no_html=1&skip_disambig=1"
        ddg = json.loads(_http_get(ddg_url).decode("utf-8", errors="replace"))
        if ddg.get("AbstractText"):
            results.insert(0, {
                "source": ddg.get("AbstractSource") or "DuckDuckGo",
                "title": ddg.get("Heading") or q,
                "url": ddg.get("AbstractURL") or "",
                "snippet": str(ddg["AbstractText"])[:600],
            })
        for rt in ddg.get("RelatedTopics", [])[:3]:
            if isinstance(rt, dict) and rt.get("Text") and rt.get("FirstURL"):
                if len(results) >= max_results + 2:
                    break
                results.append({
                    "source": "DuckDuckGo",
                    "title": rt["Text"].split(" - ")[0][:90],
                    "url": rt["FirstURL"],
                    "snippet": rt["Text"][:320],
                })
    except Exception as e:
        errors.append(f"DuckDuckGo: {e}")

    # Deduplicate by URL
    seen = set()
    uniq: List[Dict[str, str]] = []
    for r in results:
        key = r.get("url") or r.get("title")
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)

    return {
        "ok": len(uniq) > 0,
        "query": q,
        "results": uniq[:max_results],
        "errors": errors,
        "offline_notice": (
            "Live internet endpoints could not be reached from this environment. "
            "Enable outbound network access for Wikipedia/DuckDuckGo or add docs to Memory (RAG)."
            if not uniq and errors else None
        ),
    }


def extract_first_url(text: str) -> Optional[str]:
    m = re.search(r"https?://[^\s<>\"')]+", text)
    return m.group(0).rstrip(".,;:") if m else None
