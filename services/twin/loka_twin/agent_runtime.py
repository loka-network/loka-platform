"""Autonomous Multi-Step Agent Runtime (SSE Streaming) for Loka Twin 2.0.

Executes multi-step user goals end-to-end instead of single-turn chat:
  Goal -> Recall Memory -> Plan Tools -> Execute (Exa People Waterfall / Cloud Browser /
  Draft Outreach / Real Email) -> Stream Live Steps & Workspace Updates via SSE.
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterator

from . import cloud_browser, people_engine

URL_RE = re.compile(r"https?://[^\s<>\"']+", re.I)
PEOPLE_RE = re.compile(
    r"(找人|找投资人|找项目|找合作|找用户|帮我找|搜索.*投资人|find\s+(?:seed\s+)?(?:investors|founders|partners|people|users))",
    re.I,
)
BROWSER_RE = re.compile(
    r"(浏览器|打开|登录|登陆|领英|linkedin|推特|twitter|x\.com|发私信|私信|dm\s|browse|open\s+http)",
    re.I,
)
OUTREACH_RE = re.compile(r"(发消息|发私信|发邮件|联系|外联|草拟|reach out|draft|send\s+(?:dm|email|message))", re.I)


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _detect_target_url(prompt: str) -> str | None:
    m = URL_RE.search(prompt)
    if m:
        return m.group(0).rstrip(".,;)")
    low = prompt.lower()
    if "linkedin" in low or "领英" in prompt:
        return "https://www.linkedin.com/feed/"
    if "x.com" in low or "twitter" in low or "推特" in prompt:
        return "https://x.com/messages"
    if "lokaworld" in low:
        return "https://lokaworld.vercel.app/"
    if "exchange" in low or "交易所" in prompt:
        return "https://loka-round-exchange.pages.dev/"
    return None


def stream_agent_run(
    twin_id: str,
    prompt: str,
    *,
    people_store: Any,
    memory_recall_fn: Any = None,
    llm_reply_fn: Any = None,
) -> Iterator[str]:
    """Yield Server-Sent Events (SSE) for an autonomous multi-step Twin task."""
    clean = prompt.strip()
    is_zh = bool(re.search(r"[\u4e00-\u9fff]", clean))
    steps_done = 0

    # ── Step 1: Recall 15D Memory Sea context ──
    yield _sse("step", {
        "id": "s_mem",
        "tool": "recall_memory",
        "title": "检索 15 维识海偏好与上下文" if is_zh else "Recalling 15D Memory Sea context",
        "status": "running",
    })
    recalled_count = 0
    if memory_recall_fn is not None:
        try:
            recalled = memory_recall_fn(twin_id, clean)
            recalled_count = len(recalled) if isinstance(recalled, (list, tuple)) else int(recalled or 0)
        except Exception:
            recalled_count = 0
    steps_done += 1
    yield _sse("step", {
        "id": "s_mem",
        "tool": "recall_memory",
        "title": (
            f"已加载分身记忆上下文（命中 {recalled_count} 条）"
            if is_zh
            else f"Loaded Twin memory context ({recalled_count} nodes)"
        ),
        "status": "done",
    })

    wants_people = bool(PEOPLE_RE.search(clean))
    wants_browser = bool(BROWSER_RE.search(clean))
    wants_outreach = bool(OUTREACH_RE.search(clean))
    explicit_url = _detect_target_url(clean)

    saved_search: dict[str, Any] | None = None
    browser_session: dict[str, Any] | None = None
    created_contact: dict[str, Any] | None = None

    # ── Step 2: Autonomous People Discovery Waterfall ──
    if wants_people:
        yield _sse("step", {
            "id": "s_people",
            "tool": "search_people",
            "title": "执行多源找人瀑布流（Exa / Firecrawl / Hunter）" if is_zh else "Running multi-source people waterfall (Exa / Firecrawl / Hunter)",
            "status": "running",
        })
        plan = people_engine.extract_plan(clean)
        pref = people_store.get_ranking_pref(twin_id)
        raw_res = people_engine.execute_people_search(
            clean,
            kind=plan["kind"],
            criteria=plan["criteria"],
            ranking_pref=pref,
        )
        saved_search = people_store.save_search(twin_id, raw_res)
        steps_done += 1
        providers = ", ".join(saved_search.get("providers_used") or ["curated"])
        yield _sse("step", {
            "id": "s_people",
            "tool": "search_people",
            "title": (
                f"已找到 {len(saved_search['matches'])} 位匹配候选人（数据源：{providers}）"
                if is_zh
                else f"Found {len(saved_search['matches'])} matched candidates ({providers})"
            ),
            "status": "done",
        })
        yield _sse("workspace", {"mode": "results", "search": saved_search})

        # If user also asked to reach out / draft, auto-create top candidate contact
        if wants_outreach and saved_search["matches"]:
            top = saved_search["matches"][0]
            yield _sse("step", {
                "id": "s_draft",
                "tool": "draft_outreach",
                "title": f"正在为 {top['name']} 草拟定制外联消息" if is_zh else f"Drafting personalized outreach for {top['name']}",
                "status": "running",
            })
            draft_txt = (
                f"你好 {top['name']}，看到你在 {top.get('org') or '行业'} 的工作，我们正在做 LokaChat AI 数字分身，方便约 15 分钟交流一下吗？"
                if is_zh
                else f"Hi {top['name']} — saw your work at {top.get('org') or 'your team'}. We're building LokaChat Twin and would love a quick 15-min intro."
            )
            created_contact = people_store.upsert_contact(
                twin_id,
                person=top,
                goal=clean[:200],
                initial_draft=draft_txt,
            )
            steps_done += 1
            yield _sse("step", {
                "id": "s_draft",
                "tool": "draft_outreach",
                "title": f"已为 {top['name']} 生成外联草稿并存入联系人" if is_zh else f"Saved outreach draft for {top['name']}",
                "status": "done",
            })

    # ── Step 3: Cloud Takeover Browser (Manus / Codex-style) ──
    if wants_browser or explicit_url:
        target = explicit_url
        if not target and saved_search and saved_search["matches"]:
            target = saved_search["matches"][0].get("source_url") or "https://www.linkedin.com/feed/"
        target = target or "https://www.linkedin.com/feed/"

        yield _sse("step", {
            "id": "s_browser",
            "tool": "cloud_browser",
            "title": f"正在启动分身云端浏览器并访问 {target}" if is_zh else f"Launching Twin's cloud browser at {target}",
            "status": "running",
        })
        browser_session = cloud_browser.start_session(twin_id, target_url=target)
        if wants_outreach:
            browser_session = cloud_browser.perform_action(
                twin_id,
                "prepare_dm",
                url=target,
                text=(created_contact["messages"][-1]["text"] if created_contact else clean),
                reason=(
                    "请确认右侧云端浏览器已登录你的账号（首次需点击「接管浏览器」登录，之后永久免登），确认后即可发送。"
                    if is_zh
                    else "Verify you're signed in inside the live browser (click Take over once — cookies persist), then confirm send."
                ),
            )
        steps_done += 1
        yield _sse("step", {
            "id": "s_browser",
            "tool": "cloud_browser",
            "title": (
                "云端浏览器已就绪（如需首次登录可点右侧「接管浏览器」）"
                if is_zh
                else "Cloud browser ready (click Take over on the right if login is needed)"
            ),
            "status": "needs_takeover" if browser_session.get("status") == "needs_takeover" else "done",
        })
        yield _sse("workspace", {"mode": "browser", "session": browser_session})

    # ── Step 4: Final Synthesis Reply ──
    reply_text = ""
    if saved_search or browser_session:
        parts: list[str] = []
        if saved_search:
            names = "、".join(m["name"] for m in saved_search["matches"][:3])
            parts.append(
                f"我已通过多源检索找到 {len(saved_search['matches'])} 位候选人（包括 {names}），已在右侧工作台展示完整证据核验。"
                if is_zh
                else f"I found {len(saved_search['matches'])} matched candidates ({names}) and opened the verified results on the right."
            )
        if created_contact:
            parts.append(
                f"同时已为 {created_contact['person']['name']} 写好定制外联草稿并存入联系人，随时可一键发出。"
                if is_zh
                else f"I also drafted a personalized outreach message for {created_contact['person']['name']} in Contacts."
            )
        if browser_session:
            parts.append(
                f"我已在右侧「分身的电脑（云端浏览器）」打开 {browser_session['current_url']}。如果目标网站需要首次登录或验证码，点一下「接管浏览器」输完密码交回给我，以后我就记住登录态自动帮你操作了。"
                if is_zh
                else f"I opened {browser_session['current_url']} in Twin's Cloud Browser on the right. If sign-in is required, click Take over once and hand control back — cookies will persist."
            )
        reply_text = "\n\n".join(parts)
    elif llm_reply_fn is not None:
        try:
            reply_text = str(llm_reply_fn(twin_id, clean) or "").strip()
        except Exception:
            reply_text = ""

    if not reply_text:
        reply_text = (
            "我已收到你的目标。你可以直接让我「找人并自动草拟外联」，或让我「打开 LinkedIn / X 云端浏览器帮你发消息」。"
            if is_zh
            else "Got it. Ask me to find people, draft outreach, or open LinkedIn / X in the Cloud Browser."
        )

    yield _sse("answer", {"text": reply_text, "steps_count": steps_done})
    yield _sse("done", {"ok": True})
