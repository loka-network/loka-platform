"""Searching the web and reading a page, for a twin that goes off to learn things itself.

Two functions and a lot of refusing:

``search(query)`` asks the SearXNG instance named by ``LOKA_SEARCH_URL`` (the compose service)
for JSON. Without one -- local development on a machine with no Docker -- it falls back to
reading Bing's result page directly: slower, and liable to break when the markup changes,
which is acceptable for a demo and is why deployment runs SearXNG.

``fetch(url)`` reads one result page down to its text. The URLs come from search results, so
they are untrusted, and this service sits inside a network with a database, a model endpoint
and whatever else on it. So a URL is only fetched if it is http(s), its host resolves only to
public addresses, every redirect is checked the same way, the body is text and stays under a
size cap, and it all happens inside a timeout. A page that fails any of that is skipped, not
retried.
"""

from __future__ import annotations

import base64
import ipaddress
import os
import re
import socket
from html import unescape
from typing import Any
from urllib.parse import quote_plus, urljoin, urlparse

import httpx

#: What a page may weigh before it is abandoned. Enough for any article, too little for a
#: video or a dump.
MAX_BYTES = 1_500_000
#: What is kept of a page's text. The model reads a few of these at once.
MAX_TEXT = 8000
TIMEOUT = 10.0
MAX_REDIRECTS = 3
_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) " \
      "Chrome/124.0 Safari/537.36"


class Unsafe(ValueError):
    """A URL this service will not fetch."""


def search(query: str, limit: int = 6) -> list[dict[str, str]]:
    """``[{title, url, snippet}]`` for a query, best first. Empty on any failure."""
    base = (os.getenv("LOKA_SEARCH_URL") or "").rstrip("/")
    results: list[dict[str, str]] = []
    if base:
        try:
            results = _searxng(base, query)
        except Exception:
            # Unreachable, misconfigured, or every engine behind it blocked. Not a reason to
            # come back empty-handed: the public APIs below still answer.
            results = []
    if not results:
        results = _keyless(query)
    seen: set[str] = set()
    out = []
    for r in results:
        url = r.get("url") or ""
        if not url.startswith(("http://", "https://")) or url in seen:
            continue
        seen.add(url)
        out.append({"title": _clean(r.get("title", "")), "url": url,
                    "snippet": _clean(r.get("snippet", ""))})
        if len(out) >= limit:
            break
    return out


def status() -> dict[str, Any]:
    """Which search it would use right now, and whether that one answers. For /health.

    A search that silently returns nothing looked, from outside, exactly like a twin that
    found nothing worth reading -- every research job "failed" in a second and nobody could
    say why. This makes the difference visible.
    """
    base = (os.getenv("LOKA_SEARCH_URL") or "").rstrip("/")
    if not base:
        return {"search_backend": "keyless", "search_reachable": None}
    try:
        resp = httpx.get(f"{base}/search", params={"q": "proof of work", "format": "json"},
                         timeout=8.0, headers=_SEARXNG_HEADERS)
        body = resp.json() if resp.status_code == 200 else {}
    except Exception:
        body = {}
    # Reachable is not the same as useful: the first deployment answered 200 with zero results
    # on every query, because every engine behind it was blocked or misconfigured.
    results = len(body.get("results") or [])
    return {
        "search_backend": "searxng",
        "search_reachable": bool(body),
        "search_results_for_probe": results,
        "search_unresponsive": [e[0] for e in body.get("unresponsive_engines") or []],
        "search_fallback": None if results else "keyless",
    }


#: SearXNG's bot detection logs an error for every request without a client address; the
#: twin is its only client, on the compose network, so it says so.
_SEARXNG_HEADERS = {"User-Agent": _UA, "X-Forwarded-For": "127.0.0.1", "X-Real-IP": "127.0.0.1"}


def _searxng(base: str, query: str) -> list[dict[str, str]]:
    resp = httpx.get(f"{base}/search", params={"q": query, "format": "json"},
                     timeout=15.0, headers=_SEARXNG_HEADERS)
    resp.raise_for_status()
    return [{"title": r.get("title", ""), "url": r.get("url", ""),
             "snippet": r.get("content", "")} for r in resp.json().get("results", [])]


def _keyless(query: str) -> list[dict[str, str]]:
    """Without SearXNG: a few sources with stable public APIs, interleaved, then Bing.

    Scraping one engine's result page from a developer laptop returns whatever that engine
    decides this IP deserves -- an apartment complex, for "Pearl blockchain PoUW mechanism".
    GitHub, Wikipedia and arXiv answer the same query the same way from anywhere, and between
    them cover most of what a technical person's twin needs to read up on.
    """
    lists = []
    # Bing is left out: scraped from behind a proxy it answered "Pearl PoUW consensus
    # mechanism" with women's belts. It stays below for anyone who wants to try it.
    for source in (_github, _wikipedia, _arxiv):
        try:
            lists.append(source(query))
        except Exception:
            lists.append([])
    merged = []
    for i in range(max((len(x) for x in lists), default=0)):
        merged.extend(x[i] for x in lists if i < len(x))
    return merged


def _github(query: str) -> list[dict[str, str]]:
    """Repositories. GitHub ANDs every word against name and description, so a three-word
    query usually finds nothing; it then tries the first word with the most acronym-like
    one ("Pearl blockchain PoUW" -> "Pearl PoUW"), which is how projects get named."""
    found = _github_once(query)
    words = [w for w in re.split(r"\s+", query) if re.match(r"^[A-Za-z0-9._-]{2,}$", w)]
    if not found and len(words) > 2:
        acronym = max(words[1:], key=lambda w: sum(c.isupper() for c in w))
        found = _github_once(f"{words[0]} {acronym}")
    return found


def _github_once(query: str) -> list[dict[str, str]]:
    headers = {"User-Agent": _UA, "Accept": "application/vnd.github+json"}
    # Unauthenticated search allows ten queries a minute; a token lifts that to thirty.
    if os.getenv("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    resp = httpx.get("https://api.github.com/search/repositories",
                     params={"q": query, "per_page": 3}, timeout=10.0, headers=headers)
    resp.raise_for_status()
    return [{"title": r["full_name"], "url": r["html_url"], "snippet": r.get("description") or ""}
            for r in resp.json().get("items", [])]


def _wikipedia(query: str) -> list[dict[str, str]]:
    lang = "zh" if re.search(r"[\u4e00-\u9fff]", query) else "en"
    resp = httpx.get(f"https://{lang}.wikipedia.org/w/api.php",
                     params={"action": "query", "list": "search", "srsearch": query,
                             "format": "json", "srlimit": 3},
                     timeout=10.0, headers={"User-Agent": _UA})
    resp.raise_for_status()
    return [{"title": r["title"],
             "url": f"https://{lang}.wikipedia.org/wiki/{quote_plus(r['title'].replace(' ', '_'))}",
             "snippet": r.get("snippet", "")}
            for r in resp.json().get("query", {}).get("search", [])]


_ARXIV_ENTRY = re.compile(r"<entry>.*?</entry>", re.S)


def _arxiv(query: str) -> list[dict[str, str]]:
    resp = httpx.get("https://export.arxiv.org/api/query",
                     params={"search_query": f"all:{query}", "max_results": 3},
                     timeout=12.0, headers={"User-Agent": _UA})
    resp.raise_for_status()
    out = []
    for entry in _ARXIV_ENTRY.findall(resp.text):
        link = re.search(r"<id>(.*?)</id>", entry)
        title = re.search(r"<title>(.*?)</title>", entry, re.S)
        summary = re.search(r"<summary>(.*?)</summary>", entry, re.S)
        if link and title:
            out.append({"title": title.group(1), "url": link.group(1).replace("http://", "https://"),
                        "snippet": summary.group(1)[:300] if summary else ""})
    return out


_BING_ITEM = re.compile(r'<li class="b_algo".*?</li>', re.S)
_BING_LINK = re.compile(r'<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S)
_BING_SNIP = re.compile(r"<p[^>]*>(.*?)</p>", re.S)


def _bing(query: str) -> list[dict[str, str]]:
    # An English query is searched as one: the Chinese market answers "Pearl PoUW" with
    # dictionary entries for the word "pearl".
    market = "zh-CN" if re.search(r"[\u4e00-\u9fff]", query) else "en-US"
    resp = httpx.get(f"https://cn.bing.com/search?q={quote_plus(query)}&mkt={market}"
                     + ("" if market == "zh-CN" else "&ensearch=1"),
                     timeout=15.0, headers={"User-Agent": _UA}, follow_redirects=True)
    resp.raise_for_status()
    out = []
    for item in _BING_ITEM.findall(resp.text):
        link = _BING_LINK.search(item)
        if not link:
            continue
        snip = _BING_SNIP.search(item)
        out.append({"url": _unwrap_bing(unescape(link.group(1))), "title": link.group(2),
                    "snippet": snip.group(1) if snip else ""})
    return out


def _unwrap_bing(url: str) -> str:
    """Bing wraps results in a click-tracking redirect; the target is base64 in ``u=a1...``."""
    if "bing.com/ck/a" not in url:
        return url
    match = re.search(r"[?&]u=a1([^&]+)", url)
    if not match:
        return url
    raw = match.group(1)
    try:
        return base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return url


# ═══════════════════════════════════════ fetching ════════════════════════════════════════


def check_url(url: str) -> None:
    """Raise ``Unsafe`` unless this URL is http(s) to a host with only public addresses."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise Unsafe(url)
    if parsed.username or parsed.password:
        raise Unsafe(url)
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or 443, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise Unsafe(url) from exc
    literal = _is_ip(parsed.hostname)
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        # A machine behind a TUN proxy in fake-IP mode resolves every name to 198.18.0.0/15
        # and lets the proxy reach the real host. Allowed only when asked for, and never for
        # a URL that names an address itself.
        if ip in _FAKE_IP and not literal and os.getenv("LOKA_FETCH_ALLOW_FAKE_IP") == "1":
            continue
        if not ip.is_global or ip.is_multicast:
            raise Unsafe(url)


_FAKE_IP = ipaddress.ip_network("198.18.0.0/15")


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def fetch(url: str, *, min_text: int = 200) -> dict[str, str] | None:
    """``{url, title, text}`` for one page, or None if it is unsafe, too big, or not text.

    ``min_text`` is the least readable text worth having; a page someone names themselves may
    be shorter than one found by searching.
    """
    try:
        with httpx.Client(timeout=TIMEOUT, follow_redirects=False,
                          headers={"User-Agent": _UA}) as client:
            for _ in range(MAX_REDIRECTS + 1):
                check_url(url)
                with client.stream("GET", url) as resp:
                    if resp.is_redirect:
                        url = urljoin(url, resp.headers.get("location", ""))
                        continue
                    if resp.status_code != 200:
                        return None
                    ctype = resp.headers.get("content-type", "")
                    if "html" not in ctype and "text/plain" not in ctype:
                        return None
                    body = bytearray()
                    for chunk in resp.iter_bytes():
                        body.extend(chunk)
                        if len(body) > MAX_BYTES:
                            return None
                    html = body.decode(resp.encoding or "utf-8", errors="replace")
                    title, text = extract(html) if "html" in ctype else ("", html)
                    if len(text) < min_text:
                        return None
                    return {"url": url, "title": title, "text": text[:MAX_TEXT]}
    except (Unsafe, httpx.HTTPError):
        return None
    return None


_DROP = re.compile(
    r"<(script|style|noscript|svg|nav|footer|header|aside|form|iframe)[^>]*>.*?</\1>", re.S | re.I
)
_MAIN = re.compile(r"<(article|main)[^>]*>(.*?)</\1>", re.S | re.I)
_TITLE = re.compile(r"<title[^>]*>(.*?)</title>", re.S | re.I)
_BLOCK = re.compile(r"</?(p|div|br|li|h[1-6]|tr|section)[^>]*>", re.I)


def extract(html: str) -> tuple[str, str]:
    """A page's title and readable text: the article if it marks one, else the body."""
    title_match = _TITLE.search(html)
    title = _clean(title_match.group(1)) if title_match else ""
    html = _DROP.sub(" ", html)
    main = _MAIN.search(html)
    body = main.group(2) if main else html
    body = _BLOCK.sub("\n", body)
    text = unescape(re.sub(r"<[^>]+>", " ", body))
    lines = [re.sub(r"[ \t　]+", " ", line).strip() for line in text.splitlines()]
    # Menus and button rows are short lines; prose is not.
    kept = [line for line in lines if len(line) >= 12]
    return title, "\n".join(kept)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", "", text or ""))).strip()


def as_sources(pages: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [{"title": p.get("title") or p["url"], "url": p["url"]} for p in pages]
