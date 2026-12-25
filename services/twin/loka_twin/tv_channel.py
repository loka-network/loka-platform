"""Magic TV Channel — 15D-Memory-Personalized Multi-Expert Roundtable Engine.

Generates:
1. Domain-tailored expert Agents (8 candidates, top 3 on stage alongside the user's 1:1 Twin)
   based on the user's real 15D Memory Sea & profile (e.g. Web3/Crypto -> Cryptographer,
   Tokenomics Economist, AI Inference Architect, Web3xAI Seed VC, Institutional Compute Buyer...).
2. Dynamic on-demand expert summoning (`summon_expert`) for any custom role the user asks for.
3. Personalized 3-track channel topic stream grounded in the user's 15D Memory Sea.
4. Real LLM-backed multi-agent roundtable turns (`run_roundtable`) supporting Live Interruption
   and direct handoff to Find People.
"""
from __future__ import annotations

import json
import logging
import re
import secrets
from typing import Any

_log = logging.getLogger(__name__)


def _call_llm(llm_backend: Any, system: str, user: str, *, max_tokens: int = 720, temperature: float = 0.5) -> str:
    """Invoke the Twin LLM backend cleanly using its OpenAI-style messages API."""
    if llm_backend is None:
        return ""
    try:
        if hasattr(llm_backend, "_call"):
            res = llm_backend._call(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            if isinstance(res, tuple) and res:
                return str(res[0] or "")
        if hasattr(llm_backend, "complete"):
            res = llm_backend.complete(system, user)
            if isinstance(res, tuple) and res:
                return str(res[0] or "")
    except Exception as exc:
        _log.warning("tv_channel LLM call failed: %s", exc)
    return ""


DOMAIN_EXPERT_POOLS: dict[str, list[dict[str, Any]]] = {
    "web3_ai": [
        {
            "id": "exp_crypto",
            "name_zh": "密码学与共识专家",
            "name_en": "Cryptography & Consensus Lead",
            "initials": "ZK",
            "domain": "Cryptography · PoUW / ZK",
            "lens_zh": "从密码学可验证性、作弊成本与协议安全边界审视方案。",
            "lens_en": "Evaluates cryptographic verifiability, Sybil/cheating cost, and protocol soundness.",
            "accent": "#2563eb",
            "voice_pitch": 0.94,
            "voice_rate": 1.03,
        },
        {
            "id": "exp_tokenomics",
            "name_zh": "代币经济学家",
            "name_en": "Tokenomics Economist",
            "initials": "TE",
            "domain": "Mechanism Design · Incentives",
            "lens_zh": "拆解供需飞轮、激励兼容性、通胀压力与价值捕获闭环。",
            "lens_en": "Stress-tests supply/demand flywheels, incentive compatibility, and value capture.",
            "accent": "#0d9488",
            "voice_pitch": 1.04,
            "voice_rate": 1.02,
        },
        {
            "id": "exp_ai_infra",
            "name_zh": "AI 推理架构师",
            "name_en": "AI Inference Architect",
            "initials": "AI",
            "domain": "GPU Kernels · FP8 / Latency",
            "lens_zh": "核对算力吞吐、延迟开销、量化精度损益与工程部署复杂度。",
            "lens_en": "Audits GPU throughput, latency overhead, quantization accuracy, and deployment cost.",
            "accent": "#4f46e5",
            "voice_pitch": 0.92,
            "voice_rate": 1.05,
        },
        {
            "id": "exp_web3_vc",
            "name_zh": "Web3 × AI 早期投资人",
            "name_en": "Web3 × AI Seed Investor",
            "initials": "VC",
            "domain": "Seed / Series A · Thesis",
            "lens_zh": "从机构尽调角度追问护城河、真实付费买方与 12 个月里程碑。",
            "lens_en": "Challenges defensibility, real paying demand, and 12-month fundable milestones.",
            "accent": "#b45309",
            "voice_pitch": 0.98,
            "voice_rate": 1.04,
        },
        {
            "id": "exp_buyer",
            "name_zh": "机构算力买方代表",
            "name_en": "Institutional Compute Buyer",
            "initials": "CB",
            "domain": "Enterprise Demand · SLA",
            "lens_zh": "站在掏钱客户的角度看 SLA、合规审计、迁移成本与性价比。",
            "lens_en": "Represents paying enterprise buyers: SLA, auditability, switching cost, and ROI.",
            "accent": "#0f766e",
            "voice_pitch": 1.06,
            "voice_rate": 1.0,
        },
        {
            "id": "exp_legal",
            "name_zh": "加密合规与法律顾问",
            "name_en": "Crypto Regulatory Counsel",
            "initials": "RC",
            "domain": "Compliance · Global Licensing",
            "lens_zh": "排查证券属性、跨境结算合规风险与机构准入门槛。",
            "lens_en": "Flags securities classification, cross-border compliance, and institutional guardrails.",
            "accent": "#64748b",
            "voice_pitch": 0.9,
            "voice_rate": 0.98,
        },
        {
            "id": "exp_depin",
            "name_zh": "DePIN 网络运营官",
            "name_en": "DePIN Network Operator",
            "initials": "DP",
            "domain": "Node Supply · Cold Start",
            "lens_zh": "关注矿工/节点供给冷启动、硬件回本周期与网络稳定性。",
            "lens_en": "Focuses on node supply cold-start, hardware payback period, and network reliability.",
            "accent": "#0369a1",
            "voice_pitch": 1.0,
            "voice_rate": 1.03,
        },
        {
            "id": "exp_security",
            "name_zh": "协议安全审计师",
            "name_en": "Protocol Security Auditor",
            "initials": "SA",
            "domain": "Attack Surfaces · Verification",
            "lens_zh": "专门找攻击面、边界漏洞、女巫攻击与验证器逃逸路径。",
            "lens_en": "Hunts for attack vectors, edge-case exploits, collusion, and verifier bypasses.",
            "accent": "#be123c",
            "voice_pitch": 0.95,
            "voice_rate": 1.01,
        },
    ],
    "saas_b2b": [
        {
            "id": "exp_saas_growth",
            "name_zh": "B2B 增长与定价专家",
            "name_en": "B2B Pricing & Growth Lead",
            "initials": "PG",
            "domain": "PLG · Pricing · Retention",
            "lens_zh": "拆解获客成本、试用转化率、定价锚点与净留存率。",
            "lens_en": "Analyzes CAC, trial-to-paid conversion, pricing levers, and net dollar retention.",
            "accent": "#2563eb",
            "voice_pitch": 1.02,
            "voice_rate": 1.03,
        },
        {
            "id": "exp_enterprise_sales",
            "name_zh": "企业级大客户销售 VP",
            "name_en": "Enterprise Sales VP",
            "initials": "ES",
            "domain": "Enterprise GTM · Deals",
            "lens_zh": "聚焦决策链、采购周期、POC 验收标准与异议处理。",
            "lens_en": "Focuses on buying committees, procurement cycles, POC criteria, and objection handling.",
            "accent": "#0d9488",
            "voice_pitch": 0.94,
            "voice_rate": 1.04,
        },
        {
            "id": "exp_sys_arch",
            "name_zh": "系统架构师",
            "name_en": "Principal Systems Architect",
            "initials": "AR",
            "domain": "Scalability · Reliability",
            "lens_zh": "评估架构演进、多租户隔离、延迟成本与研发排期风险。",
            "lens_en": "Reviews scalability, multi-tenant isolation, infra cost, and delivery risk.",
            "accent": "#4f46e5",
            "voice_pitch": 0.92,
            "voice_rate": 1.01,
        },
        {
            "id": "exp_seed_vc",
            "name_zh": "早期科技投资人",
            "name_en": "Early-Stage VC Partner",
            "initials": "VC",
            "domain": "Seed / Series A · Moat",
            "lens_zh": "追问市场天花板、差异化壁垒、竞争格局与融资叙事。",
            "lens_en": "Probes market size, durable moat, competitive dynamics, and fundraising narrative.",
            "accent": "#b45309",
            "voice_pitch": 0.98,
            "voice_rate": 1.03,
        },
        {
            "id": "exp_cfo_buyer",
            "name_zh": "企业付费买方代表",
            "name_en": "Enterprise Budget Owner",
            "initials": "BO",
            "domain": "Procurement · ROI",
            "lens_zh": "站在花钱部门角度问清：凭什么替换现有工具、多久回本。",
            "lens_en": "Asks why to switch from incumbents and how fast payback is proven.",
            "accent": "#0f766e",
            "voice_pitch": 1.06,
            "voice_rate": 1.0,
        },
        {
            "id": "exp_pm",
            "name_zh": "资深产品负责人",
            "name_en": "Product Strategy Lead",
            "initials": "PM",
            "domain": "User Flow · Activation",
            "lens_zh": "聚焦核心使用闭环、首屏 aha moment 与砍掉伪需求。",
            "lens_en": "Sharpens core workflow, first-run aha moment, and ruthless scope cuts.",
            "accent": "#7c3aed",
            "voice_pitch": 1.05,
            "voice_rate": 1.02,
        },
        {
            "id": "exp_ai_eng",
            "name_zh": "AI 应用工程专家",
            "name_en": "Applied AI Engineer",
            "initials": "ML",
            "domain": "Evals · Latency · Cost",
            "lens_zh": "拆解模型选型、评测基线、上下文工程与单位推理成本。",
            "lens_en": "Evaluates model routing, eval benchmarks, context design, and unit inference cost.",
            "accent": "#0369a1",
            "voice_pitch": 0.96,
            "voice_rate": 1.04,
        },
        {
            "id": "exp_security_comp",
            "name_zh": "数据安全与合规专家",
            "name_en": "Security & Compliance Lead",
            "initials": "SC",
            "domain": "SOC2 · Privacy · Audit",
            "lens_zh": "把关数据隐私边界、权限隔离与企业安全审查。",
            "lens_en": "Audits data boundaries, permission isolation, and enterprise security review.",
            "accent": "#be123c",
            "voice_pitch": 0.91,
            "voice_rate": 0.99,
        },
    ],
}


def detect_domain(memory_text: str, profile: dict[str, Any]) -> str:
    """Detect the user's primary domain from their 15D Memory Sea and profile."""
    blob = " ".join([
        memory_text or "",
        str(profile.get("goal") or ""),
        str(profile.get("role") or ""),
    ]).lower()
    web3_ai_hits = sum(
        1
        for k in [
            "web3", "crypto", "pouw", "fp8", "depin", "token", "blockchain", "hetu",
            "pearl", "zk", "ethereum", "solana", "gpu", "inference", "算力", "挖矿",
            "链上", "密码", "代币", "推理", "模型",
        ]
        if k in blob
    )
    if web3_ai_hits >= 2:
        return "web3_ai"
    return "saas_b2b"


def _extract_json_obj(raw: str) -> Any:
    if not raw:
        return None
    s = raw.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s)
    if m:
        s = m.group(1).strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        i = s.find(open_ch)
        j = s.rfind(close_ch)
        if i != -1 and j > i:
            try:
                return json.loads(s[i : j + 1])
            except Exception:
                pass
    return None


def _default_topics(domain: str, memory_text: str, goal: str) -> list[dict[str, str]]:
    clean_goal = (goal or "").strip()
    topics: list[dict[str, str]] = []
    if clean_goal and len(clean_goal) >= 6:
        topics.append({
            "id": "tp_goal",
            "title_zh": f"围绕当前目标拆解：{clean_goal[:42]}",
            "title_en": f"Stress-test current goal: {clean_goal[:48]}",
            "tag": "15D Focus",
        })

    if domain == "web3_ai":
        topics.extend([
            {
                "id": "tp_fp8",
                "title_zh": "FP8 推理验证协议如何兼顾低延迟与防作弊？",
                "title_en": "How should an FP8 PoUW protocol balance low latency vs. anti-cheating?",
                "tag": "Protocol",
            },
            {
                "id": "tp_buyer",
                "title_zh": "机构算力买方最看重什么，凭什么从中心化云迁过来？",
                "title_en": "What makes institutional compute buyers switch from centralized clouds?",
                "tag": "Demand",
            },
            {
                "id": "tp_token",
                "title_zh": "算力网络的代币激励怎样避免纯补贴死循环？",
                "title_en": "How do compute networks design tokenomics without subsidy death spirals?",
                "tag": "Tokenomics",
            },
            {
                "id": "tp_seed",
                "title_zh": "Web3 × AI Infra 种子轮融资，投资人最怕踩哪 3 个坑？",
                "title_en": "Top 3 red flags Web3 × AI Infra seed VCs look for in due diligence",
                "tag": "Fundraising",
            },
            {
                "id": "tp_a2a",
                "title_zh": "Agent-to-Agent 撮合网络如何解决真实身份与信任冷启动？",
                "title_en": "How can an A2A matching network solve real identity & trust cold-start?",
                "tag": "A2A Network",
            },
            {
                "id": "tp_sim",
                "title_zh": "10 亿级行为模拟如何用真实数据校准、避免盲从一边倒？",
                "title_en": "Calibrating 1B-scale behavioral simulation against real-world data",
                "tag": "Simulation",
            },
            {
                "id": "tp_depin",
                "title_zh": "DePIN 节点供给冷启动：先抓大矿场还是长尾 GPU？",
                "title_en": "DePIN supply cold-start: anchor data centers or long-tail GPUs first?",
                "tag": "Supply",
            },
            {
                "id": "tp_comp",
                "title_zh": "面向海外机构的加密 AI 基建，合规底线怎么提前设？",
                "title_en": "Setting regulatory guardrails early for institutional Web3 AI infra",
                "tag": "Compliance",
            },
        ])
    else:
        topics.extend([
            {
                "id": "tp_pmf",
                "title_zh": "如何验证用户是真的愿意掏钱，而不是嘴上说好？",
                "title_en": "How to prove real willingness-to-pay vs. polite user compliments?",
                "tag": "PMF",
            },
            {
                "id": "tp_price",
                "title_zh": "按量计费还是按席位订阅，哪种定价更利于早期转化？",
                "title_en": "Usage-based vs. seat-based pricing for early B2B conversion",
                "tag": "Pricing",
            },
            {
                "id": "tp_gtm",
                "title_zh": "前 20 个标杆付费客户：靠熟人引荐还是冷启动内容？",
                "title_en": "First 20 design partners: warm intros vs. outbound proof hooks",
                "tag": "GTM",
            },
            {
                "id": "tp_moat",
                "title_zh": "大模型越来越便宜，应用层的真正壁垒到底在哪里？",
                "title_en": "As models commoditize, where does a durable application moat live?",
                "tag": "Strategy",
            },
            {
                "id": "tp_eval",
                "title_zh": "如何用真实业务指标给 AI Agent 建回归评测体系？",
                "title_en": "Building real-world regression evals for production AI Agents",
                "tag": "Engineering",
            },
            {
                "id": "tp_vc",
                "title_zh": "种子轮路演，投资人最想看到哪 3 个硬证据？",
                "title_en": "The 3 hard proofs seed investors look for before writing a check",
                "tag": "Fundraising",
            },
            {
                "id": "tp_ret",
                "title_zh": "试用的人多但付费的人少，第一步该改产品还是改定价？",
                "title_en": "High trial signups, low paid conversion: fix onboarding or pricing first?",
                "tag": "Growth",
            },
            {
                "id": "tp_sec",
                "title_zh": "企业采购 AI 工具时，最常卡住合同的安全审查项是什么？",
                "title_en": "Which security & privacy checks most often stall enterprise AI deals?",
                "tag": "Security",
            },
        ])

    # Extract 1-2 extra personalized topic hints from 15D memory if present
    if memory_text:
        for ln in memory_text.splitlines():
            clean = ln.strip().lstrip("-•*# ")
            if 14 <= len(clean) <= 68 and "手头悬着的事" not in clean and "测试" not in clean:
                topics.insert(
                    0,
                    {
                        "id": f"tp_mem_{len(topics)}",
                        "title_zh": f"识海主线：{clean}",
                        "title_en": f"From 15D Memory: {clean}",
                        "tag": "15D Memory",
                    },
                )
                break

    return topics[:9]


def build_channel_state(
    *,
    twin_name: str,
    memory_text: str,
    memory_count: int,
    profile: dict[str, Any],
) -> dict[str, Any]:
    """Return domain-matched expert pool (8 experts, top 3 active by default) + 9 personalized topics."""
    domain = detect_domain(memory_text, profile)
    experts = list(DOMAIN_EXPERT_POOLS.get(domain, DOMAIN_EXPERT_POOLS["saas_b2b"]))
    topics = _default_topics(domain, memory_text, str(profile.get("goal") or ""))
    return {
        "domain": domain,
        "domain_label_zh": "Web3 × AI 基础设施" if domain == "web3_ai" else "科技创业 × B2B 产品",
        "domain_label_en": "Web3 × AI Infrastructure" if domain == "web3_ai" else "Tech Founder × B2B",
        "twin_name": twin_name or "My Twin",
        "memory_count": memory_count,
        "experts": experts,
        "default_active_ids": [e["id"] for e in experts[:3]],
        "topics": topics,
    }


def summon_expert(
    prompt: str,
    *,
    domain: str = "web3_ai",
    llm_backend: Any = None,
) -> dict[str, Any]:
    """Dynamically synthesize a custom specialist Agent from a short user request."""
    clean = (prompt or "").strip()[:120]
    exp_id = f"exp_custom_{secrets.token_hex(4)}"
    initials = "".join(re.findall(r"[A-Za-z0-9\u4e00-\u9fff]", clean))[:2].upper() or "EX"

    fallback = {
        "id": exp_id,
        "name_zh": clean or "领域专家",
        "name_en": clean or "Domain Specialist",
        "initials": initials,
        "domain": "Custom Specialist",
        "lens_zh": f"以「{clean}」的一线实战视角，拆解核心风险、关键约束与可执行动作。",
        "lens_en": f"Applies firsthand {clean} perspective to challenge assumptions and propose concrete next steps.",
        "accent": "#0284c7",
        "voice_pitch": 1.0,
        "voice_rate": 1.03,
        "custom": True,
    }
    if llm_backend is None:
        return fallback

    raw = _call_llm(
        llm_backend,
        system=(
            "You design a sharp specialist advisor persona for a professional roundtable. "
            "Return ONLY compact JSON with keys: name_zh, name_en, initials (2 uppercase chars), "
            "domain (max 30 chars), lens_zh (1 sentence), lens_en (1 sentence)."
        ),
        user=f"User wants to summon this expert into a {domain} roundtable: {clean}",
        max_tokens=260,
        temperature=0.4,
    )
    obj = _extract_json_obj(raw)
    if isinstance(obj, dict) and (obj.get("name_zh") or obj.get("name_en")):
        return {
            **fallback,
            "name_zh": str(obj.get("name_zh") or fallback["name_zh"])[:40],
            "name_en": str(obj.get("name_en") or fallback["name_en"])[:48],
            "initials": str(obj.get("initials") or initials)[:2].upper(),
            "domain": str(obj.get("domain") or "Specialist")[:36],
            "lens_zh": str(obj.get("lens_zh") or fallback["lens_zh"])[:140],
            "lens_en": str(obj.get("lens_en") or fallback["lens_en"])[:160],
        }
    return fallback


def run_roundtable(
    *,
    twin_name: str,
    owner_role: str,
    memory_text: str,
    topic: str,
    active_agents: list[dict[str, Any]],
    user_message: str = "",
    history: list[dict[str, str]] | None = None,
    lang: str = "zh",
    llm_backend: Any = None,
) -> dict[str, Any]:
    """Generate a real multi-agent roundtable exchange grounded in the user's 15D Memory Sea."""
    selected = active_agents[:3] if active_agents else DOMAIN_EXPERT_POOLS["web3_ai"][:2]
    speakers_on_turn = selected[:2]
    is_zh = lang.lower().startswith("zh")

    agent_specs = "\n".join(
        f"- id={a.get('id')} | name={a.get('name_zh') if is_zh else a.get('name_en')} "
        f"| domain={a.get('domain')} | lens={a.get('lens_zh') if is_zh else a.get('lens_en')}"
        for a in speakers_on_turn
    )
    hist_lines = "\n".join(
        f"{h.get('speaker', 'Participant')}: {str(h.get('text') or '')[:180]}"
        for h in (history or [])[-6:]
    )
    mem_excerpt = (memory_text or "").strip()[:1100]

    sys_prompt = (
        "You are orchestrating a live, crisp, real-world Magic TV executive roundtable. "
        "Every participant speaks like a sharp human in a live voice call: 2-3 punchy sentences max, "
        "zero corporate fluff, direct disagreement or concrete trade-offs, no markdown lists.\n"
        "Respond ONLY with valid JSON: "
        "{\"turns\": [{\"speaker_id\": \"twin\"|\"<agent_id>\", \"text\": \"...\"}], "
        "\"find_people_query\": \"short query to find a real human who can solve the bottleneck\"}"
    )

    lang_rule = "Write all `text` fields in natural, concise Simplified Chinese." if is_zh else "Write all `text` fields in natural, concise English."
    user_prompt = (
        f"Topic: {topic}\n"
        f"Owner's 1:1 Twin name: {twin_name} (Owner role: {owner_role})\n"
        f"Owner's verified 15D Memory Sea context:\n{mem_excerpt or '(No prior memory yet)'}\n\n"
        f"Invited specialist agents for this turn:\n{agent_specs}\n\n"
        f"Recent roundtable transcript:\n{hist_lines or '(Opening turn)'}\n\n"
        f"Owner live interruption / question: {user_message or '(Opening the roundtable — start sharp!)'}\n\n"
        f"Instructions:\n"
        f"1. Turn 1 (speaker_id='twin'): {twin_name} speaks FIRST on behalf of the owner, referencing relevant 15D memory/constraints.\n"
        f"2. Turn 2 & Turn 3: The two invited specialist agents respond directly to the owner & Twin — give concrete pushback, numbers, or trade-offs from their exact domain.\n"
        f"3. {lang_rule}"
    )

    turns_out: list[dict[str, Any]] = []
    find_people_query = topic[:120]
    used_llm = False

    raw = _call_llm(llm_backend, system=sys_prompt, user=user_prompt, max_tokens=720, temperature=0.55)
    parsed = _extract_json_obj(raw)
    if isinstance(parsed, dict) and isinstance(parsed.get("turns"), list):
        by_id = {str(a.get("id")): a for a in speakers_on_turn}
        for t in parsed["turns"][:4]:
            if not isinstance(t, dict):
                continue
            sid = str(t.get("speaker_id") or "").strip()
            txt = str(t.get("text") or "").strip()
            if not txt:
                continue
            if sid == "twin":
                turns_out.append({
                    "speaker_id": "twin",
                    "speaker_name": twin_name,
                    "speaker_role": "1:1 Twin" if not is_zh else "你的 1:1 分身",
                    "initials": (twin_name[:2] or "TW").upper(),
                    "accent": "#1e875c",
                    "voice_pitch": 1.0,
                    "voice_rate": 1.02,
                    "text": txt,
                })
            elif sid in by_id:
                ag = by_id[sid]
                turns_out.append({
                    "speaker_id": sid,
                    "speaker_name": ag.get("name_zh") if is_zh else ag.get("name_en"),
                    "speaker_role": ag.get("domain") or "Specialist",
                    "initials": ag.get("initials") or "EX",
                    "accent": ag.get("accent") or "#2563eb",
                    "voice_pitch": ag.get("voice_pitch") or 1.0,
                    "voice_rate": ag.get("voice_rate") or 1.02,
                    "text": txt,
                })
        if parsed.get("find_people_query"):
            find_people_query = str(parsed["find_people_query"]).strip()[:140]
        if turns_out:
            used_llm = True

    if not turns_out:
        # Honest fallback if LLM key/quota is temporarily unavailable
        focus = user_message or topic
        turns_out.append({
            "speaker_id": "twin",
            "speaker_name": twin_name,
            "speaker_role": "你的 1:1 分身" if is_zh else "Your 1:1 Twin",
            "initials": (twin_name[:2] or "TW").upper(),
            "accent": "#1e875c",
            "voice_pitch": 1.0,
            "voice_rate": 1.02,
            "text": (
                f"结合你识海里的当前主线，关于「{focus[:60]}」，我们最该先锁死一个可验证的最小切入点，避免把战线拉太长。"
                if is_zh
                else f"Grounded in your 15D memory, for '{focus[:60]}', let's lock one verifiable wedge before expanding scope."
            ),
        })
        for ag in speakers_on_turn:
            turns_out.append({
                "speaker_id": str(ag.get("id")),
                "speaker_name": ag.get("name_zh") if is_zh else ag.get("name_en"),
                "speaker_role": ag.get("domain") or "Specialist",
                "initials": ag.get("initials") or "EX",
                "accent": ag.get("accent") or "#2563eb",
                "voice_pitch": ag.get("voice_pitch") or 1.0,
                "voice_rate": ag.get("voice_rate") or 1.02,
                "text": (
                    f"从{ag.get('domain')}角度看，建议先拿真实数据验证核心假设（{ag.get('lens_zh')}）。"
                    if is_zh
                    else f"From a {ag.get('domain')} lens, validate the hardest bottleneck first ({ag.get('lens_en')})."
                ),
            })

    return {
        "topic": topic,
        "turns": turns_out,
        "find_people_query": find_people_query,
        "used_llm": used_llm,
    }
