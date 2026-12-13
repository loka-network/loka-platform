"""Industrial People Finder engine: Criteria planning, multi-source waterfall, and evidence verification.

Waterfall order (cost-routed, inspired by Exa Websets + Firecrawl + enrichment-kit):
  1. Exa.ai neural search (when EXA_API_KEY / LOKA_EXA_API_KEY is set)
  2. Self-hosted SearXNG live web search (LOKA_SEARCH_URL — already in docker-compose)
  3. Firecrawl deep page scraping (when FIRECRAWL_API_KEY / LOKA_FIRECRAWL_API_KEY is set)
  4. Apollo.io -> Hunter.io contact enrichment waterfall (when APOLLO_API_KEY / HUNTER_API_KEY is set)
  5. Graceful curated catalog fallback when running completely offline
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import logging
import os
import re
from typing import Any
from urllib.parse import urlparse

import httpx

log = logging.getLogger("loka_twin.people_engine")
TIMEOUT = 14.0


def _env(*names: str) -> str:
    for n in names:
        val = (os.getenv(n) or "").strip()
        if val:
            return val
    return ""


def infer_kind(query: str, explicit: str | None = None) -> str:
    if explicit in ("investors", "projects", "partners", "users"):
        return explicit
    q = query.lower()
    if re.search(r"投资|融资|基金|investor|funder|seed|angel|capital|vc\b", q):
        return "investors"
    if re.search(r"项目方|项目团队|founder|project team|pilot|studio|startup", q):
        return "projects"
    if re.search(r"合伙|合作|技术搭档|partner|co-founder|engineer|collaborat", q):
        return "partners"
    if re.search(r"用户|内测|试用|访谈|user|beta|tester|customer|feedback", q):
        return "users"
    return "all"


def extract_plan(query: str, explicit_kind: str | None = None) -> dict[str, Any]:
    """Turn a natural-language find-people request into editable Required / Preference criteria."""
    q = query.strip()
    kind = infer_kind(q, explicit_kind)
    criteria: list[dict[str, Any]] = []

    kind_labels = {
        "investors": ("目标角色：早期/成长阶段投资人或基金合伙人", "Role: Early/growth-stage investor or partner"),
        "projects": ("目标角色：项目负责人、创始人或核心团队", "Role: Project lead, founder, or core team"),
        "partners": ("目标角色：技术/产品合作伙伴或联合创始人", "Role: Technical/product partner or co-founder"),
        "users": ("目标角色：愿意参与内测并提供工作流反馈的早期用户", "Role: Early user open to beta trials and feedback"),
        "all": ("目标角色：与检索主题直接相关的公开从业者", "Role: Public practitioner directly relevant to the topic"),
    }
    zh_role, en_role = kind_labels.get(kind, kind_labels["all"])
    criteria.append({
        "id": "crit_role",
        "text": zh_role if re.search(r"[\u4e00-\u9fff]", q) else en_role,
        "required": True,
    })

    # Extract concrete topic/domain requirements
    topic_hits: list[tuple[str, str, bool]] = [
        (r"ai|agent|llm|大模型|智能体|分身|twin", "领域：AI / Agent / 个人分身相关", "Domain: AI / Agent / Digital Twin", True),
        (r"voice|语音|asr|tts|audio", "方向：语音交互 / 实时音频 AI", "Focus: Voice AI / real-time audio", True),
        (r"gpu|算力|infra|基础设施|推理|inference|后端|ml", "方向：GPU 算力 / ML 基础设施 / 后端架构", "Focus: GPU / ML infrastructure / backend", True),
        (r"subscription|订阅|cashflow|现金流|saas|revenue|增长|acquisition", "偏好：关注订阅制 / 现金流 / 增长获客", "Preference: Subscription / cashflow / growth focus", False),
        (r"seed|种子|pre-seed|天使|早期|early", "阶段：Pre-seed / 种子轮早期阶段", "Stage: Pre-seed / Seed early stage", False),
    ]
    is_zh = bool(re.search(r"[\u4e00-\u9fff]", q))
    for idx, (pat, zh_txt, en_txt, req) in enumerate(topic_hits):
        if re.search(pat, q, re.I):
            criteria.append({
                "id": f"crit_topic_{idx}",
                "text": zh_txt if is_zh else en_txt,
                "required": req,
            })

    # Location hint if mentioned
    loc_match = re.search(r"\b(US|USA|San Francisco|SF|New York|NYC|London|Singapore|Tokyo|Austin|Seattle|Europe|APAC)\b|(美国|硅谷|旧金山|纽约|新加坡|东京|欧洲|国内|北京|上海|深圳)", q, re.I)
    if loc_match:
        loc_val = loc_match.group(0)
        criteria.append({
            "id": "crit_location",
            "text": f"地区偏好：{loc_val}" if is_zh else f"Location preference: {loc_val}",
            "required": False,
        })

    # Always include public contact / verifiable evidence preference
    criteria.append({
        "id": "crit_contact",
        "text": "偏好：有公开 LinkedIn / X / GitHub 或可核验联系方式" if is_zh else "Preference: Public LinkedIn, X, GitHub, or verifiable contact",
        "required": False,
    })

    return {
        "query": q,
        "kind": kind,
        "criteria": criteria,
    }


def _platform_from_url(url: str) -> str:
    host = urlparse(url).netloc.lower()
    if "linkedin.com" in host:
        return "LinkedIn"
    if "x.com" in host or "twitter.com" in host:
        return "X"
    if "github.com" in host:
        return "GitHub"
    return "Web"


def _guess_name_and_role(title: str, url: str) -> tuple[str, str, str]:
    clean = re.sub(r"\s*\|\s*(LinkedIn|X|Twitter|GitHub).*$", "", title, flags=re.I).strip()
    parts = re.split(r"\s+[-–—|·]\s+", clean)
    name = (parts[0] if parts else clean)[:60] or urlparse(url).path.strip("/").split("/")[-1] or "Candidate"
    role = parts[1][:80] if len(parts) > 1 else "Public profile"
    org = parts[2][:60] if len(parts) > 2 else urlparse(url).netloc.replace("www.", "")
    return name, role, org


def _stable_id(url: str, name: str) -> str:
    digest = hashlib.sha1(f"{url}|{name}".encode("utf-8", errors="ignore")).hexdigest()[:10]
    return f"p_{digest}"


# ── Tier 1: Exa.ai Neural People/Profile Search ──

def _search_exa(query: str, kind: str, limit: int = 8) -> list[dict[str, Any]]:
    api_key = _env("LOKA_EXA_API_KEY", "EXA_API_KEY")
    if not api_key:
        return []
    payload: dict[str, Any] = {
        "query": query,
        "type": "auto",
        "numResults": limit,
        "contents": {
            "text": {"maxCharacters": 800},
            "highlights": {"numSentences": 2},
        },
    }
    if kind != "projects":
        payload["category"] = "people"
    else:
        payload["includeDomains"] = ["linkedin.com/in", "x.com", "github.com", "crunchbase.com"]
    try:
        with httpx.Client(timeout=TIMEOUT) as client:
            resp = client.post(
                "https://api.exa.ai/search",
                headers={"x-api-key": api_key, "Content-Type": "application/json"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        log.warning("Exa search failed: %s", exc)
        return []

    out: list[dict[str, Any]] = []
    for item in data.get("results") or []:
        url = str(item.get("url") or "").strip()
        title = str(item.get("title") or "").strip()
        if not url or not title:
            continue
        if "/posts/" in url or "/pulse/" in url:
            continue
        name, role, org = _guess_name_and_role(title, url)
        highlights = item.get("highlights") or []
        snippet = " ".join(str(h) for h in highlights).strip() or str(item.get("text") or "").strip()
        out.append({
            "id": _stable_id(url, name),
            "name": name,
            "role": role,
            "org": org,
            "kind": kind if kind != "all" else "partners",
            "platform": _platform_from_url(url),
            "location": "",
            "source_url": url,
            "evidence": re.sub(r"\s+", " ", snippet)[:320],
            "provider": "exa",
        })
    return out


# ── Tier 2: Self-hosted SearXNG Live Web Discovery ──

def _search_searxng(query: str, kind: str, limit: int = 8) -> list[dict[str, Any]]:
    base = _env("LOKA_SEARCH_URL")
    if not base:
        return []
    site_hint = "(site:linkedin.com/in OR site:x.com OR site:github.com)"
    if kind == "projects":
        site_hint = "(site:github.com OR site:linkedin.com/company OR site:x.com)"
    search_q = f"{query} {site_hint}"
    try:
        with httpx.Client(timeout=TIMEOUT) as client:
            resp = client.get(
                f"{base.rstrip('/')}/search",
                params={"q": search_q, "format": "json", "language": "auto"},
            )
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        log.warning("SearXNG people search failed: %s", exc)
        return []

    out: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for item in data.get("results") or []:
        url = str(item.get("url") or "").strip()
        title = str(item.get("title") or "").strip()
        if not url or not title or url in seen_urls:
            continue
        seen_urls.add(url)
        name, role, org = _guess_name_and_role(title, url)
        content = re.sub(r"\s+", " ", str(item.get("content") or "")).strip()
        out.append({
            "id": _stable_id(url, name),
            "name": name,
            "role": role,
            "org": org,
            "kind": kind if kind != "all" else "partners",
            "platform": _platform_from_url(url),
            "location": "",
            "source_url": url,
            "evidence": content[:320] or title,
            "provider": "searxng",
        })
        if len(out) >= limit:
            break
    return out


# ── Tier 3: Firecrawl Deep Page Scraping (Enrichment) ──

def _enrich_firecrawl(candidates: list[dict[str, Any]], max_pages: int = 3) -> bool:
    api_key = _env("LOKA_FIRECRAWL_API_KEY", "FIRECRAWL_API_KEY")
    if not api_key or not candidates:
        return False
    used = False
    with httpx.Client(timeout=TIMEOUT) as client:
        for cand in candidates[:max_pages]:
            url = cand.get("source_url") or ""
            if not url or len(cand.get("evidence") or "") >= 220:
                continue
            try:
                resp = client.post(
                    "https://api.firecrawl.dev/v1/scrape",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={"url": url, "formats": ["markdown"], "onlyMainContent": True},
                )
                if resp.status_code == 200:
                    md = str((resp.json().get("data") or {}).get("markdown") or "")
                    clean = re.sub(r"\s+", " ", md).strip()
                    if clean:
                        cand["evidence"] = clean[:360]
                        cand["enriched_by"] = list(set(cand.get("enriched_by", []) + ["firecrawl"]))
                        used = True
            except Exception as exc:
                log.debug("Firecrawl scrape skipped for %s: %s", url, exc)
    return used


# ── Tier 4: Commercial Contact Waterfall (Apollo.io -> Hunter.io) ──

def _enrich_waterfall(candidates: list[dict[str, Any]]) -> list[str]:
    used_providers: list[str] = []
    apollo_key = _env("LOKA_APOLLO_API_KEY", "APOLLO_API_KEY")
    hunter_key = _env("LOKA_HUNTER_API_KEY", "HUNTER_API_KEY")
    if not apollo_key and not hunter_key:
        return used_providers

    with httpx.Client(timeout=TIMEOUT) as client:
        for cand in candidates[:5]:
            if cand.get("email"):
                continue
            name_parts = cand.get("name", "").split()
            first = name_parts[0] if name_parts else ""
            last = name_parts[-1] if len(name_parts) > 1 else ""
            org = cand.get("org") or ""

            # 1) Apollo people match
            if apollo_key and first and org:
                try:
                    resp = client.post(
                        "https://api.apollo.io/v1/people/match",
                        headers={"X-Api-Key": apollo_key, "Content-Type": "application/json"},
                        json={"first_name": first, "last_name": last, "organization_name": org},
                    )
                    if resp.status_code == 200:
                        person = resp.json().get("person") or {}
                        if person.get("email"):
                            cand["email"] = person["email"]
                        if person.get("title"):
                            cand["role"] = person["title"]
                        if person.get("city"):
                            cand["location"] = person["city"]
                        cand["enriched_by"] = list(set(cand.get("enriched_by", []) + ["apollo"]))
                        if "apollo" not in used_providers:
                            used_providers.append("apollo")
                except Exception as exc:
                    log.debug("Apollo match skipped: %s", exc)

            # 2) Hunter email finder waterfall fallback when Apollo misses email
            if hunter_key and not cand.get("email") and first and last and "." in org:
                try:
                    resp = client.get(
                        "https://api.hunter.io/v2/email-finder",
                        params={"domain": org, "first_name": first, "last_name": last, "api_key": hunter_key},
                    )
                    if resp.status_code == 200:
                        email_val = (resp.json().get("data") or {}).get("email")
                        if email_val:
                            cand["email"] = email_val
                            cand["enriched_by"] = list(set(cand.get("enriched_by", []) + ["hunter"]))
                            if "hunter" not in used_providers:
                                used_providers.append("hunter")
                except Exception as exc:
                    log.debug("Hunter finder skipped: %s", exc)

    return used_providers


# ── Offline Curated Fallback (clearly tagged when zero live providers returned) ──

_CURATED_CATALOG: list[dict[str, Any]] = [
    {
        "id": "p_robin",
        "name": "Robin Patel",
        "role": "Early-stage Investor · Partner",
        "org": "Northbridge Seed",
        "kind": "investors",
        "platform": "LinkedIn",
        "location": "San Francisco",
        "source_url": "https://linkedin.com/in/robin-patel-seed",
        "evidence": "Backs seed-stage AI & subscription software teams; recently wrote about revenue-linked growth capital.",
        "via": "Jordan Lee",
        "provider": "curated_catalog",
    },
    {
        "id": "p_ari",
        "name": "Ari Brooks",
        "role": "Angel Investor · Ex-Head of Growth",
        "org": "Independent",
        "kind": "investors",
        "platform": "X",
        "location": "New York",
        "source_url": "https://x.com/aribrooks",
        "evidence": "Invests in pre-seed AI products and actively advises on user acquisition & retention loops.",
        "provider": "curated_catalog",
    },
    {
        "id": "p_claire",
        "name": "Claire Wu",
        "role": "Principal · Infra & AI Fund",
        "org": "Helios Ventures",
        "kind": "investors",
        "platform": "LinkedIn",
        "location": "Singapore",
        "source_url": "https://linkedin.com/in/claire-wu-helios",
        "evidence": "Covers APAC & US AI Agent and GPU infra teams with verifiable revenue or on-chain traction.",
        "via": "Alex Kim",
        "provider": "curated_catalog",
    },
    {
        "id": "p_jamie",
        "name": "Jamie Park",
        "role": "Voice AI Project Lead",
        "org": "Sonora Studio",
        "kind": "projects",
        "platform": "LinkedIn",
        "location": "Seattle",
        "source_url": "https://linkedin.com/in/jamie-park-sonora",
        "evidence": "Running low-latency voice AI pilots and looking for partner teams on memory & personal twins.",
        "provider": "curated_catalog",
    },
    {
        "id": "p_devon",
        "name": "Devon Shah",
        "role": "Project Founder",
        "org": "Kestrel Labs",
        "kind": "projects",
        "platform": "X",
        "location": "Austin",
        "source_url": "https://x.com/devonshah",
        "evidence": "Building GPU inference tooling for developers; shipped first public beta last month.",
        "provider": "curated_catalog",
    },
    {
        "id": "p_riley",
        "name": "Riley Chen",
        "role": "Independent Product Builder",
        "org": "Craft & Scale",
        "kind": "partners",
        "platform": "X",
        "location": "San Francisco",
        "source_url": "https://x.com/rileychen",
        "evidence": "Partners with technical founders on 0-to-1 positioning, early launches, and product craft.",
        "via": "Alex Kim",
        "provider": "curated_catalog",
    },
    {
        "id": "p_elena",
        "name": "Elena Torres",
        "role": "Staff Engineer · ML Infra",
        "org": "VectorGrid",
        "kind": "partners",
        "platform": "LinkedIn",
        "location": "London",
        "source_url": "https://linkedin.com/in/elena-torres-ml",
        "evidence": "Led large-scale API migrations and distributed inference gateways; exploring personal AI twins.",
        "via": "Alex Kim",
        "provider": "curated_catalog",
    },
    {
        "id": "p_kai",
        "name": "Kai Lin",
        "role": "Beta Participant · Product Designer",
        "org": "Atelier Nine",
        "kind": "users",
        "platform": "LinkedIn",
        "location": "Tokyo",
        "source_url": "https://linkedin.com/in/kailin-design",
        "evidence": "Heavy Notion, Slack & voice-note user actively testing AI memory and digital twin tools.",
        "via": "Jordan Lee",
        "provider": "curated_catalog",
    },
]


def _tokenize(text: str) -> list[str]:
    lower = text.lower()
    en = re.findall(r"[a-z0-9]{2,}", lower)
    zh = re.findall(r"[\u4e00-\u9fff]{2,}", lower)
    stop = {"role", "domain", "focus", "preference", "stage", "location", "target", "find", "with", "and", "the", "for", "目标角色", "领域", "方向", "偏好", "阶段", "地区偏好"}
    return [t for t in en + zh if t not in stop]


def verify_and_rank(
    candidates: list[dict[str, Any]],
    criteria: list[dict[str, Any]],
    ranking_pref: str = "auto",
) -> list[dict[str, Any]]:
    """Evaluate every candidate against Required & Preference criteria and rank by user tie-breaker."""
    scored: list[tuple[float, dict[str, Any]]] = []
    for raw in candidates:
        hay = " ".join([
            str(raw.get("name") or ""),
            str(raw.get("role") or ""),
            str(raw.get("org") or ""),
            str(raw.get("location") or ""),
            str(raw.get("platform") or ""),
            str(raw.get("evidence") or ""),
            str(raw.get("email") or ""),
        ]).lower()

        checks: list[dict[str, Any]] = []
        supported_req = 0
        supported_pref = 0
        unverified_items: list[str] = []

        for crit in criteria:
            ctext = str(crit.get("text") or "").strip()
            if not ctext:
                continue
            req = bool(crit.get("required"))
            tokens = _tokenize(ctext)
            hits = [tok for tok in tokens if tok in hay]
            if hits or ("public" in ctext.lower() or "公开" in ctext) and raw.get("source_url"):
                state = "supported"
                if req:
                    supported_req += 1
                else:
                    supported_pref += 1
            else:
                state = "unverified"
                unverified_items.append(ctext)
            checks.append({
                "id": crit.get("id") or f"c_{len(checks)}",
                "text": ctext,
                "required": req,
                "state": state,
            })

        base_score = supported_req * 3.0 + supported_pref * 1.5
        if raw.get("email"):
            base_score += 1.0
        if raw.get("provider") in ("exa", "searxng"):
            base_score += 0.5

        # Tie-breaker ranking preference (people-search-judgment parity)
        has_warm = bool(raw.get("via"))
        role_fit = bool(raw.get("role")) and supported_req > 0
        if ranking_pref == "warm" and has_warm:
            base_score += 4.0
        elif ranking_pref == "fit" and role_fit:
            base_score += 4.0

        enriched = {
            **raw,
            "checks": checks,
            "verify": unverified_items[0] if unverified_items else "Confirm current availability & direct intro path",
            "score": round(base_score, 2),
        }
        scored.append((base_score, enriched))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored[:8]]


def execute_people_search(
    query: str,
    *,
    kind: str | None = None,
    criteria: list[dict[str, Any]] | None = None,
    ranking_pref: str = "auto",
) -> dict[str, Any]:
    """Run the full multi-source waterfall search + enrichment + verification pipeline."""
    plan = extract_plan(query, kind)
    active_kind = plan["kind"]
    active_criteria = criteria if criteria is not None and len(criteria) > 0 else plan["criteria"]

    providers_used: list[str] = []
    candidates: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _merge(rows: list[dict[str, Any]], provider: str) -> None:
        if rows and provider not in providers_used:
            providers_used.append(provider)
        for r in rows:
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                candidates.append(r)

    # Tier 1: Exa neural people search
    _merge(_search_exa(query, active_kind, limit=6), "exa")

    # Tier 2: Self-hosted SearXNG live web discovery
    if len(candidates) < 6:
        _merge(_search_searxng(query, active_kind, limit=6), "searxng")

    # Tier 3: Firecrawl deep page scraping
    if candidates and _enrich_firecrawl(candidates, max_pages=3):
        providers_used.append("firecrawl")

    # Tier 4: Commercial enrichment waterfall (Apollo -> Hunter)
    if candidates:
        for p in _enrich_waterfall(candidates):
            if p not in providers_used:
                providers_used.append(p)

    # Graceful offline/curated fallback only when live web providers returned zero rows
    if not candidates:
        pool = [c for c in _CURATED_CATALOG if active_kind == "all" or c["kind"] == active_kind]
        if not pool:
            pool = list(_CURATED_CATALOG)
        _merge([dict(c) for c in pool], "curated_catalog")

    ranked = verify_and_rank(candidates, active_criteria, ranking_pref=ranking_pref)
    return {
        "query": query,
        "kind": active_kind,
        "criteria": active_criteria,
        "ranking_pref": ranking_pref,
        "providers_used": providers_used,
        "matches": ranked,
        "at": datetime.now(timezone.utc).isoformat(),
    }


def provider_status() -> dict[str, bool]:
    return {
        "exa": bool(_env("LOKA_EXA_API_KEY", "EXA_API_KEY")),
        "firecrawl": bool(_env("LOKA_FIRECRAWL_API_KEY", "FIRECRAWL_API_KEY")),
        "searxng": bool(_env("LOKA_SEARCH_URL")),
        "apollo": bool(_env("LOKA_APOLLO_API_KEY", "APOLLO_API_KEY")),
        "hunter": bool(_env("LOKA_HUNTER_API_KEY", "HUNTER_API_KEY")),
    }
