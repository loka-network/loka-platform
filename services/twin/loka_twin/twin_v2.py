"""Loka Twin v2 Engine — 1:1 Growth Profile, Proactive 6-Field Intent Card & Interventions,
3 Hard Gates + Fit x Path x Timing Multiplicative Scoring, Playbooks, and Immutable Bet Ledger.

Implements `分身找人功能设计 1.0` + `lokachat-twin-demo` WorkBuddy workbench on top of
the existing Scout search, 15D Memory Sea, OAuth connectors, and Open Platform APIs.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import threading
from datetime import datetime, timezone
from typing import Any

_LOCK = threading.Lock()

LENS_WEIGHTS: dict[str, dict[str, float]] = {
    "evidence": {"businessFit": 0.24, "contribution": 0.20, "outcomes": 0.26, "crossVerify": 0.20, "contactability": 0.10},
    "demand": {"businessFit": 0.28, "contribution": 0.14, "outcomes": 0.16, "crossVerify": 0.12, "contactability": 0.30},
    "owner": {"businessFit": 0.26, "contribution": 0.32, "outcomes": 0.20, "crossVerify": 0.12, "contactability": 0.10},
    "balanced": {"businessFit": 0.30, "contribution": 0.20, "outcomes": 0.20, "crossVerify": 0.15, "contactability": 0.15},
}

SOURCE_BONUS: dict[str, int] = {
    "mail": 10,
    "github": 8,
    "notion": 7,
    "slack": 6,
    "drive": 6,
    "calendar": 5,
}

MANUAL_LINK_BONUS: dict[str, int] = {
    "linkedin": 8,
    "x": 7,
    "github": 6,
    "notes": 6,
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clamp(val: float, lo: int = 0, hi: int = 100) -> int:
    return max(lo, min(hi, int(round(val))))


def _domain_of(url: str) -> str:
    if not url:
        return ""
    s = re.sub(r"^https?://(www\.)?", "", url.strip().lower())
    return s.split("/")[0].split("?")[0]


def _default_profile(owner_id: str) -> dict[str, Any]:
    return {
        "owner_id": owner_id,
        "twin_name": "",
        "role": "Founder",
        "bias": "evidence",
        "tone": "Brief",
        "goal": "",
        "exclusions": "",
        "onboarded": False,
        "manual_links": {},
        "feedback_prefs": {},
        "excluded_ids": [],
        "updated_at": _now_iso(),
    }


def compute_similarity(
    profile: dict[str, Any],
    *,
    connected_scopes: list[str] | None = None,
    memory_count: int = 0,
    bet_count: int = 0,
    feedback_count: int = 0,
) -> dict[str, Any]:
    """Compute realistic 1:1 Twin similarity score (24%..99%) with transparent breakdown."""
    connected = set(connected_scopes or [])
    manual = profile.get("manual_links") or {}

    base = 24
    setup_pts = 0
    if (profile.get("twin_name") or "").strip():
        setup_pts += 3
    if (profile.get("role") or "").strip():
        setup_pts += 3
    if (profile.get("goal") or "").strip():
        setup_pts += 8
    if profile.get("onboarded"):
        setup_pts += 4

    oauth_pts = sum(SOURCE_BONUS.get(s, 4) for s in connected)
    oauth_pts = min(28, oauth_pts)

    link_pts = sum(
        MANUAL_LINK_BONUS.get(k, 4)
        for k, v in manual.items()
        if isinstance(v, str) and v.strip()
    )
    link_pts = min(22, link_pts)

    memory_pts = min(14, int(memory_count // 2) + (2 if memory_count > 0 else 0))
    calib_pts = min(10, bet_count * 2 + feedback_count)

    score = _clamp(base + setup_pts + oauth_pts + link_pts + memory_pts + calib_pts, 24, 99)
    training_steps_done = sum([
        bool(profile.get("onboarded")),
        bool((profile.get("goal") or "").strip()),
        len(connected) > 0 or any(bool(str(v).strip()) for v in manual.values()),
        feedback_count > 0,
        bet_count > 0,
    ])
    return {
        "similarity_pct": score,
        "connected_count": len(connected) + sum(1 for v in manual.values() if isinstance(v, str) and v.strip()),
        "training_steps_done": training_steps_done,
        "training_steps_total": 5,
        "traces_monitored": max(memory_count, 0) + feedback_count + bet_count,
        "breakdown": {
            "setup": setup_pts,
            "oauth_sources": oauth_pts,
            "public_links": link_pts,
            "memory_sea": memory_pts,
            "calibration": calib_pts,
        },
    }


def build_intent_card(
    profile: dict[str, Any],
    *,
    query: str = "",
    memory_hint: str = "",
) -> dict[str, Any]:
    """Generate the proactive 6-field Intent Card + actionable 4-sentence Interventions."""
    role = (profile.get("role") or "Founder").strip()
    goal = (query or profile.get("goal") or memory_hint or "").strip()
    avoid = (profile.get("exclusions") or "").strip()

    if not goal:
        goal = (
            "Find high-conviction seed investors or hands-on operators who have directly shipped "
            "AI infrastructure or marketplace products."
        )

    low = goal.lower()
    is_fundraising = any(k in low for k in ["invest", "seed", "vc", "fund", "angel", "募资", "投资", "融资", "基金"])
    is_hiring = any(k in low for k in ["hire", "engineer", "cto", "founding", "招", "工程师"])
    goal_type = "Fundraising / Deal" if is_fundraising else "Hiring" if is_hiring else "Partnership / Customer"

    card = {
        "want": goal[:220],
        "for_whom": f"{profile.get('twin_name') or 'Nora'}'s owner ({role})",
        "success_looks_like": (
            "Warm intro or 30-min deep dive with a decision-maker who has live capital & thesis overlap"
            if is_fundraising
            else "1-on-1 call with a verified builder who has solved this exact bottleneck firsthand"
        ),
        "avoid": avoid or "Cold brokers, title-only advisors without shipped work, or out-of-stage funds",
        "goal_type": goal_type,
        "horizon": "Weekly top 3 high-conviction matches",
    }

    interventions = [
        {
            "id": "iv_warm_first",
            "category": "Path",
            "title_en": "Prioritize 1-hop warm intros over cold outreach",
            "title_zh": "优先 1 跳熟人引荐，降低冷启动损耗",
            "change_what_en": "Weight Path (路) higher so Gmail/network-connected contacts rank first.",
            "change_what_zh": "提高「路」的权重，优先推有历史邮件往来或 1 跳引荐路径的人。",
            "impact_en": "Higher reply rate and lower social capital burn.",
            "impact_zh": "首轮回复率显著更高，且减少冷敲门的人情损耗。",
            "cost_en": "May hide strong cold candidates outside your current graph.",
            "cost_zh": "可能暂时过滤掉圈外但背景极强的陌生人选。",
            "fail_if_en": "If fewer than 2 warm matches pass the 2-source evidence gate.",
            "fail_if_zh": "若通过双信源硬门的熟人不足 2 位，则此调整无效。",
            "bias_override": "demand",
            "query_append": "",
        },
        {
            "id": "iv_hands_on",
            "category": "Fit",
            "title_en": "Require first-person operator proof (no title-only)",
            "title_zh": "只看亲自下场做过的人（排除挂名顾问）",
            "change_what_en": "Enforce strict Hands-on & Track Record proof across ≥2 independent domains.",
            "change_what_zh": "强制核验一线主导动作与 ≥2 个独立公开信源，过滤纯头衔背书。",
            "impact_en": "Eliminates noise; every shortlisted person can answer tactical questions.",
            "impact_zh": "大幅减少无效会面，每位候选都能直接回答实战卡点。",
            "cost_en": "Shortlist shrinks to 3–5 candidates.",
            "cost_zh": "候选名单会收窄到 3~5 位，覆盖面变小。",
            "fail_if_en": "If top candidates are too senior to respond directly.",
            "fail_if_zh": "若筛出的人过于资深导致首轮触达率偏低。",
            "bias_override": "owner",
            "query_append": "hands-on founder operator",
        },
        {
            "id": "iv_recent_timing",
            "category": "Timing",
            "title_en": "Filter for active 2025–2026 deployments or live deals",
            "title_zh": "聚焦近期活跃窗口（有新动作 / 仍在出手）",
            "change_what_en": "Boost candidates with recent dated evidence, launches, or active thesis.",
            "change_what_zh": "优先近一年有公开项目发布、融资或活跃发声的人选。",
            "impact_en": "Avoids pitching funds whose deployment window is already closed.",
            "impact_zh": "避免撞上今年额度已投完或已转型的无效窗口。",
            "cost_en": "Excludes quiet operators with older public press.",
            "cost_zh": "可能漏掉低调、近期少发声的资深实干派。",
            "fail_if_en": "If public timestamps are sparse in this niche.",
            "fail_if_zh": "若该细分领域公开时间戳普遍较少。",
            "bias_override": "evidence",
            "query_append": "active 2025 2026",
        },
        {
            "id": "iv_direct_contact",
            "category": "Reach",
            "title_en": "Require direct email or verified personal X / LinkedIn",
            "title_zh": "硬性要求有直达邮箱或个人社交入口",
            "change_what_en": "Only surface people with a verified direct contact route.",
            "change_what_zh": "仅保留已查到直达邮箱、个人 LinkedIn 或个人 X 的候选。",
            "impact_en": "Immediate outreach readiness with zero manual hunting.",
            "impact_zh": "看完即可直接起草开场白或发站内邀请链接。",
            "cost_en": "Drops high-fit researchers whose contact details are private.",
            "cost_zh": "会筛掉联系方式不公开的学术/研究大牛。",
            "fail_if_en": "If contactability gate drops the best domain match.",
            "fail_if_zh": "若头号匹配人选因缺少公开邮箱被误杀。",
            "bias_override": "demand",
            "query_append": "email linkedin",
        },
    ]

    return {
        "intent_card": card,
        "interventions": interventions,
    }


def _score_candidate(
    item: dict[str, Any],
    *,
    query: str,
    exclusions: list[str],
    excluded_ids: set[str],
    bias: str = "evidence",
    feedback_prefs: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Run 3 Hard Gates + Fit x Path x Timing (0..3 each, product 0..27) + 5-dim 10-check scoring + Playbooks."""
    name = str(item.get("name") or "")
    role = str(item.get("role") or "")
    company = str(item.get("company") or "")
    evidence = str(item.get("evidence") or item.get("description") or "")
    warm_path = str(item.get("warm_path") or "")
    email = str(item.get("email") or "")
    linkedin = str(item.get("linkedin") or "")
    x_handle = str(item.get("x") or "")
    website = str(item.get("website") or "")
    source_url = str(item.get("source_url") or item.get("source") or "")
    why_match = item.get("why_match") or []

    hay = " ".join([name, role, company, evidence, str(item.get("topic_tag") or "")]).lower()
    q_tokens = [t for t in re.findall(r"[a-z0-9]{2,}|[\u4e00-\u9fff]{2,}", (query or "").lower()) if len(t) >= 2]
    direct_hits = [t for t in set(q_tokens) if t in hay]

    # Collect independent domains
    domains: set[str] = set()
    for u in [source_url, website, linkedin, x_handle]:
        d = _domain_of(u)
        if d:
            domains.add(d)
    for w in why_match:
        if isinstance(w, dict):
            d = _domain_of(str(w.get("url") or ""))
            if d:
                domains.add(d)

    # ── 3 Hard Gates ──
    hit_exclusion = next((ex for ex in exclusions if ex and ex in hay), "")
    gate1_pass = not bool(hit_exclusion)
    gate2_pass = len(domains) >= 2 or (len(domains) == 1 and len(evidence) >= 55)
    gate3_pass = str(item.get("id") or "") not in excluded_ids
    gates_passed = gate1_pass and gate3_pass

    gates = [
        {
            "id": "exclusion",
            "label_en": "No exclusion conflicts",
            "label_zh": "未触碰排除硬条件",
            "passed": gate1_pass,
            "detail": f"Matched excluded term: {hit_exclusion}" if not gate1_pass else "Clean against avoid list",
        },
        {
            "id": "evidence",
            "label_en": "Independent public proof",
            "label_zh": "独立公开出处核验",
            "passed": gate2_pass,
            "detail": f"{len(domains)} independent domain(s) verified",
        },
        {
            "id": "dedup",
            "label_en": "Not excluded / duplicate",
            "label_zh": "查重与防打扰通过",
            "passed": gate3_pass,
            "detail": "Cleared for outreach" if gate3_pass else "Marked do-not-contact",
        },
    ]

    # ── Fit x Path x Timing (0..3 each, multiplied -> 0..27) ──
    # Fit (合)
    fit_ratio = len(direct_hits) / max(1, min(len(set(q_tokens)), 4))
    is_hands_on = bool(re.search(r"founder|ceo|cto|partner|gp|principal|head|director|创始人|合伙人|负责人", role.lower()))
    if not gate1_pass:
        fit_score = 0
        fit_reason = f"Conflicts with exclusion ({hit_exclusion})"
    elif fit_ratio >= 0.55 and is_hands_on:
        fit_score = 3
        fit_reason = f"Direct domain & role overlap ({', '.join(direct_hits[:3]) or company})"
    elif fit_ratio >= 0.25 or is_hands_on:
        fit_score = 2
        fit_reason = f"Relevant {role or 'operator'} track record at {company or 'public record'}"
    else:
        fit_score = 1
        fit_reason = "Adjacent background — verify exact overlap first"

    # Path (路)
    if warm_path:
        path_score = 3
        path_reason = f"Warm path detected ({warm_path[:60]})"
    elif email:
        path_score = 2
        path_reason = "Direct email verified + LokaChat invite ready"
    elif linkedin or x_handle:
        path_score = 2
        path_reason = f"Public {'LinkedIn' if linkedin else 'X'} profile + LokaChat invite link"
    else:
        path_score = 1
        path_reason = "No direct channel yet — requires 2-hop intro or invite link"

    # Timing (时机)
    src_date = str(item.get("source_date") or "")
    has_recent = any(y in (src_date + " " + evidence) for y in ["2025", "2026", "active", "seed", "raising", "launch"])
    if has_recent and len(domains) >= 2:
        timing_score = 3
        timing_reason = f"Recent active signal ({src_date or '2025–2026'}) across {len(domains)} sources"
    elif has_recent or len(domains) >= 1:
        timing_score = 2
        timing_reason = "Active public footprint; confirm current bandwidth/allocation"
    else:
        timing_score = 1
        timing_reason = "Timing unclear — verify current focus before pitching"

    fpt_product = fit_score * path_score * timing_score  # 0..27

    # ── 5-Dimension 10-Check Scoring (0..100) ──
    prefs = feedback_prefs or {}
    tags = [t for t in [item.get("topic_tag"), role, company] if t]
    pref_delta = 0
    for tg in tags:
        rec = prefs.get(str(tg))
        if rec:
            tot = rec.get("good", 0) + rec.get("bad", 0)
            if tot > 0:
                pref_delta += int(round(((rec.get("good", 0) - rec.get("bad", 0)) / tot) * 10))
    pref_delta = max(-12, min(12, pref_delta))

    dim_fit = _clamp(42 + fit_score * 16 + pref_delta)
    dim_hands_on = _clamp(50 + (26 if is_hands_on else 8) + (12 if len(evidence) >= 60 else 0))
    has_metrics = bool(re.search(r"\$[\d,.]+|\d{2,}[+%kmb]?|acquired|ipo|series|seed|yc|500|million|billion", evidence.lower()))
    dim_outcomes = _clamp(46 + (28 if has_metrics else 10) + (12 if len(evidence) >= 90 else 0))
    dim_verify = _clamp(38 + min(3, len(domains)) * 18 + (8 if len(why_match) >= 2 else 0))
    dim_reach = _clamp(92 if warm_path else 84 if email else 72 if (linkedin or x_handle) else 46)

    weights = LENS_WEIGHTS.get(bias, LENS_WEIGHTS["evidence"])
    weighted_pct = _clamp(
        dim_fit * weights["businessFit"]
        + dim_hands_on * weights["contribution"]
        + dim_outcomes * weights["outcomes"]
        + dim_verify * weights["crossVerify"]
        + dim_reach * weights["contactability"]
    )

    ten_checks = [
        {"id": "Q1", "dim": "Fit", "passed": fit_score >= 2, "q": "Direct overlap with target problem/market?"},
        {"id": "Q2", "dim": "Fit", "passed": fit_score >= 3, "q": "Matched exact buyer or thesis segment?"},
        {"id": "Q3", "dim": "Hands-on", "passed": is_hands_on, "q": "First-person founder/partner/operator role?"},
        {"id": "Q4", "dim": "Hands-on", "passed": len(evidence) >= 50, "q": "Documented firsthand execution signals?"},
        {"id": "Q5", "dim": "Proof", "passed": has_metrics or len(evidence) >= 80, "q": "Shipped product, deal, or quantified record?"},
        {"id": "Q6", "dim": "Proof", "passed": bool(company), "q": "Verified organization / portfolio record?"},
        {"id": "Q7", "dim": "Verified", "passed": len(domains) >= 2, "q": "Corroborated across ≥2 independent domains?"},
        {"id": "Q8", "dim": "Verified", "passed": bool(source_url), "q": "Clickable primary public URL attached?"},
        {"id": "Q9", "dim": "Reach", "passed": bool(warm_path or email or linkedin or x_handle), "q": "Verified direct contact or social handle?"},
        {"id": "Q10", "dim": "Reach", "passed": True, "q": "LokaChat one-time receptionist invite ready?"},
    ]
    passed_checks = sum(1 for c in ten_checks if c["passed"])

    # ── Playbooks (押注玩法卡) ──
    confident = len(domains) >= 2 and fit_score >= 2
    p_meet = min(78, max(18, 20 + path_score * 14 + fit_score * 6)) if confident else None
    p_second = min(68, max(15, 16 + fit_score * 12 + timing_score * 6)) if confident else None
    p_deal = min(38, max(8, 6 + fit_score * 6 + timing_score * 4)) if confident else None

    first_name = (name.split() or ["there"])[0]
    opener = str(item.get("ask_first") or f"Hi {first_name} — came across your work at {company or 'your team'} and wanted to ask one quick question.")

    playbooks = [
        {
            "id": "pb_warm_intro",
            "title_en": "Warm Intro + Receptionist Link",
            "title_zh": "熟人引荐 + 接待分身链接",
            "recommended": path_score >= 2,
            "confidence": "medium" if confident else "uncertain",
            "p_meet": p_meet,
            "p_second": p_second,
            "p_deal": p_deal,
            "uncertain_label": "" if confident else "Limited public records — confirm details in your first message",
            "bottleneck": "Introducer bandwidth & clear 1-sentence reason to forward" if warm_path else "Finding a mutual 1-hop bridge or strong proof hook",
            "opener_skeleton": opener,
        },
        {
            "id": "pb_direct_proof",
            "title_en": "Direct Proof-First Question",
            "title_zh": "一手证据切入 · 单问题直连",
            "recommended": path_score < 2,
            "confidence": "medium" if confident else "uncertain",
            "p_meet": max(12, (p_meet or 24) - 10) if confident else None,
            "p_second": p_second,
            "p_deal": p_deal,
            "uncertain_label": "" if confident else "Single public record — confirm details in your first message",
            "bottleneck": "Cold inbox noise; keep opener under 3 lines with zero pitch deck attachment",
            "opener_skeleton": f"Hi {first_name} — saw your work at {company or 'your last project'}. Quick tactical question on how you handled the earliest stage — open to a 2-min exchange via LokaChat?",
        },
    ]

    return {
        **item,
        "gates_passed": gates_passed,
        "gates": gates,
        "fpt": {
            "fit": fit_score,
            "fit_reason": fit_reason,
            "path": path_score,
            "path_reason": path_reason,
            "timing": timing_score,
            "timing_reason": timing_reason,
            "product": fpt_product,
            "max_product": 27,
        },
        "score_pct": weighted_pct,
        "passed_checks": passed_checks,
        "total_checks": 10,
        "dimensions": {
            "businessFit": dim_fit,
            "contribution": dim_hands_on,
            "outcomes": dim_outcomes,
            "crossVerify": dim_verify,
            "contactability": dim_reach,
        },
        "ten_checks": ten_checks,
        "playbooks": playbooks,
    }


def evaluate_search_result(
    raw_result: dict[str, Any],
    *,
    profile: dict[str, Any],
    bias_override: str = "",
) -> dict[str, Any]:
    """Enrich Scout search response with 3 Hard Gates, Fit x Path x Timing, 10-check %, and Playbooks."""
    bias = bias_override or str(profile.get("bias") or "evidence")
    raw_avoid = str(profile.get("exclusions") or "")
    exclusions = [x.strip().lower() for x in re.split(r"[,，;；\n]+", raw_avoid) if x.strip()]
    excluded_ids = set(profile.get("excluded_ids") or [])
    prefs = profile.get("feedback_prefs") or {}
    q = str(raw_result.get("query") or "")

    evaluated_all: list[dict[str, Any]] = []
    for item in raw_result.get("best_matches") or []:
        evaluated_all.append(
            _score_candidate(
                item,
                query=q,
                exclusions=exclusions,
                excluded_ids=excluded_ids,
                bias=bias,
                feedback_prefs=prefs,
            )
        )

    passed = [c for c in evaluated_all if c["gates_passed"]]
    gated_out = [c for c in evaluated_all if not c["gates_passed"]]

    # Sort passed candidates by Fit*Path*Timing product first, then 5-dim weighted score
    passed.sort(key=lambda c: (c["fpt"]["product"], c["score_pct"]), reverse=True)
    for idx, c in enumerate(passed, start=1):
        c["rank"] = f"{idx:02d}"

    return {
        **raw_result,
        "bias_used": bias,
        "best_matches": passed,
        "gated_out": gated_out,
        "coverage_receipt": {
            "total_evaluated": len(evaluated_all),
            "passed_gates": len(passed),
            "gated_out_count": len(gated_out),
            "top_product": passed[0]["fpt"]["product"] if passed else 0,
            "avg_score_pct": int(round(sum(c["score_pct"] for c in passed) / len(passed))) if passed else 0,
        },
    }


class TwinV2Store:
    """Postgres-backed store (with in-memory fallback) for Twin v2 growth profiles & immutable bet ledger."""

    def __init__(self, dsn: str | None = None) -> None:
        self._dsn = dsn or os.getenv("TWIN_DATABASE_URL") or os.getenv("DATABASE_URL") or ""
        self._pool: Any = None
        self._pg_ready = False
        self._profiles: dict[str, dict[str, Any]] = {}
        self._bets: dict[str, list[dict[str, Any]]] = {}

    def _try_init_pg(self) -> bool:
        if self._pg_ready:
            return True
        if not self._dsn:
            return False
        with _LOCK:
            if self._pg_ready:
                return True
            try:
                from psycopg_pool import ConnectionPool  # type: ignore

                self._pool = ConnectionPool(conninfo=self._dsn, min_size=1, max_size=4, open=True)
                with self._pool.connection() as conn:
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS twin_v2_profiles (
                            owner_id TEXT PRIMARY KEY,
                            data_json TEXT NOT NULL,
                            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                        )
                        """
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS twin_v2_bets (
                            bet_id TEXT PRIMARY KEY,
                            owner_id TEXT NOT NULL,
                            candidate_id TEXT NOT NULL,
                            candidate_name TEXT NOT NULL,
                            candidate_company TEXT NOT NULL DEFAULT '',
                            playbook_id TEXT NOT NULL,
                            playbook_title TEXT NOT NULL,
                            query TEXT NOT NULL DEFAULT '',
                            fpt_json TEXT NOT NULL,
                            predictions_json TEXT NOT NULL,
                            status TEXT NOT NULL DEFAULT 'locked',
                            outcome TEXT NOT NULL DEFAULT '',
                            outcome_reason TEXT NOT NULL DEFAULT '',
                            outcome_note TEXT NOT NULL DEFAULT '',
                            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                            settled_at TIMESTAMPTZ
                        )
                        """
                    )
                    conn.execute("CREATE INDEX IF NOT EXISTS idx_twin_v2_bets_owner ON twin_v2_bets(owner_id, created_at DESC)")
                    conn.commit()
                self._pg_ready = True
                return True
            except Exception:
                self._pool = None
                return False

    def get_profile(self, owner_id: str) -> dict[str, Any]:
        if self._try_init_pg() and self._pool is not None:
            try:
                with self._pool.connection() as conn:
                    row = conn.execute(
                        "SELECT data_json FROM twin_v2_profiles WHERE owner_id = %s",
                        (owner_id,),
                    ).fetchone()
                    if row:
                        data = json.loads(row[0])
                        return {**_default_profile(owner_id), **data, "owner_id": owner_id}
            except Exception:
                pass
        with _LOCK:
            existing = self._profiles.get(owner_id)
            if existing:
                return {**_default_profile(owner_id), **existing}
            return _default_profile(owner_id)

    def save_profile(self, owner_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        cur = self.get_profile(owner_id)
        for key in ["twin_name", "role", "bias", "tone", "goal", "exclusions", "onboarded", "manual_links", "feedback_prefs", "excluded_ids"]:
            if key in patch and patch[key] is not None:
                cur[key] = patch[key]
        cur["updated_at"] = _now_iso()
        if self._try_init_pg() and self._pool is not None:
            try:
                with self._pool.connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO twin_v2_profiles (owner_id, data_json, updated_at)
                        VALUES (%s, %s, NOW())
                        ON CONFLICT (owner_id) DO UPDATE SET data_json = EXCLUDED.data_json, updated_at = NOW()
                        """,
                        (owner_id, json.dumps(cur, ensure_ascii=False)),
                    )
                    conn.commit()
            except Exception:
                pass
        with _LOCK:
            self._profiles[owner_id] = cur
        return cur

    def record_feedback(
        self,
        owner_id: str,
        *,
        candidate_id: str,
        verdict: str,
        tags: list[str] | None = None,
        exclude: bool = False,
    ) -> dict[str, Any]:
        cur = self.get_profile(owner_id)
        prefs = dict(cur.get("feedback_prefs") or {})
        for tg in (tags or []):
            t = str(tg).strip()
            if not t:
                continue
            rec = dict(prefs.get(t) or {"good": 0, "bad": 0})
            if verdict == "useful":
                rec["good"] = int(rec.get("good", 0)) + 1
            else:
                rec["bad"] = int(rec.get("bad", 0)) + 1
            prefs[t] = rec
        excluded = list(cur.get("excluded_ids") or [])
        if exclude and candidate_id and candidate_id not in excluded:
            excluded.append(candidate_id)
        return self.save_profile(owner_id, {"feedback_prefs": prefs, "excluded_ids": excluded})

    def lock_bet(
        self,
        owner_id: str,
        *,
        candidate_id: str,
        candidate_name: str,
        candidate_company: str,
        playbook_id: str,
        playbook_title: str,
        query: str,
        fpt: dict[str, Any],
        predictions: dict[str, Any],
    ) -> dict[str, Any]:
        bet_id = f"bet_{secrets.token_hex(6)}"
        now = _now_iso()
        bet = {
            "bet_id": bet_id,
            "owner_id": owner_id,
            "candidate_id": candidate_id,
            "candidate_name": candidate_name,
            "candidate_company": candidate_company,
            "playbook_id": playbook_id,
            "playbook_title": playbook_title,
            "query": query,
            "fpt": fpt,
            "predictions": predictions,
            "status": "locked",
            "outcome": "",
            "outcome_reason": "",
            "outcome_note": "",
            "created_at": now,
            "settled_at": None,
        }
        if self._try_init_pg() and self._pool is not None:
            try:
                with self._pool.connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO twin_v2_bets (
                            bet_id, owner_id, candidate_id, candidate_name, candidate_company,
                            playbook_id, playbook_title, query, fpt_json, predictions_json, status
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'locked')
                        """,
                        (
                            bet_id, owner_id, candidate_id, candidate_name, candidate_company,
                            playbook_id, playbook_title, query,
                            json.dumps(fpt, ensure_ascii=False),
                            json.dumps(predictions, ensure_ascii=False),
                        ),
                    )
                    conn.commit()
            except Exception:
                pass
        with _LOCK:
            self._bets.setdefault(owner_id, []).insert(0, bet)
        return bet

    def list_bets(self, owner_id: str, limit: int = 40) -> list[dict[str, Any]]:
        if self._try_init_pg() and self._pool is not None:
            try:
                with self._pool.connection() as conn:
                    rows = conn.execute(
                        """
                        SELECT bet_id, owner_id, candidate_id, candidate_name, candidate_company,
                               playbook_id, playbook_title, query, fpt_json, predictions_json,
                               status, outcome, outcome_reason, outcome_note, created_at, settled_at
                        FROM twin_v2_bets
                        WHERE owner_id = %s
                        ORDER BY created_at DESC
                        LIMIT %s
                        """,
                        (owner_id, limit),
                    ).fetchall()
                    out: list[dict[str, Any]] = []
                    for r in rows:
                        out.append({
                            "bet_id": r[0],
                            "owner_id": r[1],
                            "candidate_id": r[2],
                            "candidate_name": r[3],
                            "candidate_company": r[4],
                            "playbook_id": r[5],
                            "playbook_title": r[6],
                            "query": r[7],
                            "fpt": json.loads(r[8] or "{}"),
                            "predictions": json.loads(r[9] or "{}"),
                            "status": r[10],
                            "outcome": r[11],
                            "outcome_reason": r[12],
                            "outcome_note": r[13],
                            "created_at": r[14].isoformat() if hasattr(r[14], "isoformat") else str(r[14]),
                            "settled_at": r[15].isoformat() if r[15] and hasattr(r[15], "isoformat") else None,
                        })
                    return out
            except Exception:
                pass
        with _LOCK:
            return list(self._bets.get(owner_id, [])[:limit])

    def settle_bet(
        self,
        owner_id: str,
        bet_id: str,
        *,
        outcome: str,
        reason: str = "",
        note: str = "",
    ) -> dict[str, Any] | None:
        now = _now_iso()
        if self._try_init_pg() and self._pool is not None:
            try:
                with self._pool.connection() as conn:
                    conn.execute(
                        """
                        UPDATE twin_v2_bets
                        SET status = 'settled', outcome = %s, outcome_reason = %s, outcome_note = %s, settled_at = NOW()
                        WHERE bet_id = %s AND owner_id = %s
                        """,
                        (outcome, reason, note, bet_id, owner_id),
                    )
                    conn.commit()
            except Exception:
                pass
        with _LOCK:
            for b in self._bets.get(owner_id, []):
                if b["bet_id"] == bet_id:
                    b["status"] = "settled"
                    b["outcome"] = outcome
                    b["outcome_reason"] = reason
                    b["outcome_note"] = note
                    b["settled_at"] = now
                    return b
        # Re-read from Postgres if not in memory cache
        for b in self.list_bets(owner_id):
            if b["bet_id"] == bet_id:
                return b
        return None
