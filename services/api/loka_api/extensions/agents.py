"""GitHub celebrity persona agents, HuggingFace trained models, & external agent registry.

Aggregates verified upstream GitHub ``SKILL.md`` / ``AGENT.md`` / ElizaOS ``character.json``
sources, HuggingFace fine-tuned weights, flagship open-source agent repositories, and
user-registered external running agent endpoints stored in SQLite.
"""

from __future__ import annotations

import json
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from .storage import ExtensionStore, utc_now_iso

router = APIRouter(prefix="/api/v1/agents", tags=["agents"])

AgentCategory = Literal["legend", "titan", "github_agent"]
RuntimeType = Literal["github_skill", "hf_weights", "external_endpoint", "open_source_repo"]
CustomAgentMode = Literal["endpoint", "github_skill", "hf_model"]
EndpointProtocol = Literal["openai_compatible", "elizaos", "a2a"]

GITHUB_API_BASE = "https://api.github.com/repos"
REFRESH_TIMEOUT_SECONDS = 3.5
ALLOWED_SOURCE_HOSTS: frozenset[str] = frozenset({"raw.githubusercontent.com", "huggingface.co"})
MAX_UPSTREAM_SOURCE_BYTES = 256 * 1024


@dataclass(frozen=True, slots=True)
class GitHubAgentSpec:
    """Verified metadata for a GitHub celebrity agent, HF weights model, or open-source agent."""

    id: str
    name: str
    short: str
    category: AgentCategory
    role: str
    org: str
    domain: str
    bio: str
    github_repo: str
    stars: int
    tags: tuple[str, ...]
    runtime_type: RuntimeType = "open_source_repo"
    upstream_skill_url: str = ""
    secondary_skill_urls: tuple[str, ...] = ()
    hf_model_id: str = ""
    secondary_repos: tuple[str, ...] = ()
    avatar_url: str = ""

    @property
    def key(self) -> str:
        prefix = "agent" if self.category == "github_agent" else self.category
        return f"github:{prefix}|{self.id}"

    @property
    def github_url(self) -> str:
        return f"https://github.com/{self.github_repo}"

    @property
    def hf_url(self) -> str:
        return f"https://huggingface.co/{self.hf_model_id}" if self.hf_model_id else ""

    def resolved_avatar_url(self) -> str:
        if self.avatar_url:
            return self.avatar_url
        owner = self.github_repo.split("/", 1)[0]
        return f"https://github.com/{owner}.png?size=200"


def format_stars(stars: int) -> str:
    """Format star counts compactly, e.g. 396779 -> '396.8k★', 35 -> '35★'."""
    if stars >= 1_000_000:
        return f"{stars / 1_000_000:.1f}m★"
    if stars >= 1_000:
        return f"{stars / 1_000:.1f}k★"
    return f"{max(0, stars)}★"


# Verified live GitHub snapshot: 16 celebrity/legend persona agents + 15 flagship AI agents,
# enriched with HTTP-200 verified upstream SKILL.md / AGENT.md files and HF fine-tuned weights.
GITHUB_AGENTS_SNAPSHOT: tuple[GitHubAgentSpec, ...] = (
    # ------------------------------------------------------------------
    # a.1) Historical Legends (6)
    # ------------------------------------------------------------------
    GitHubAgentSpec(
        id="albert-einstein",
        name="Albert Einstein",
        short="Einstein",
        category="legend",
        role="Theoretical Physicist · First-Principles Thinker",
        org="Institute for Advanced Study",
        domain="physics.relativity",
        bio=(
            "Thought-experiment sparring partner grounded in first-principles physics, "
            "gedankenexperiments, and conceptual clarity; backed by kisszpy/Einstein "
            "and HuggingFace fine-tuned weights Weyaxi/Einstein-v6.1-Llama3-8B."
        ),
        github_repo="kisszpy/Einstein",
        secondary_repos=("f/prompts.chat",),
        stars=12,
        runtime_type="hf_weights",
        hf_model_id="Weyaxi/Einstein-v6.1-Llama3-8B",
        tags=("legend", "physics", "first-principles", "relativity", "science", "爱因斯坦"),
    ),
    GitHubAgentSpec(
        id="alan-turing",
        name="Alan Turing",
        short="Turing",
        category="legend",
        role="Father of Computer Science & AI",
        org="Bletchley Park · Manchester",
        domain="computability.ai",
        bio=(
            "Computability, cryptography, and machine intelligence advisor focusing on "
            "formal limits, testability, and algorithmic reasoning via f/prompts.chat."
        ),
        github_repo="f/prompts.chat",
        stars=124_000,
        runtime_type="open_source_repo",
        tags=("legend", "computer-science", "ai", "cryptography", "formal-methods", "图灵"),
    ),
    GitHubAgentSpec(
        id="marie-curie",
        name="Marie Curie",
        short="Curie",
        category="legend",
        role="Experimental Physicist & Chemist · 2x Nobel Laureate",
        org="Radium Institute Paris",
        domain="experimental.science",
        bio=(
            "Relentless empirical method and hypothesis-driven discovery persona paired "
            "with SakanaAI/AI-Scientist automated scientific research workflows."
        ),
        github_repo="SakanaAI/AI-Scientist",
        stars=15_179,
        runtime_type="open_source_repo",
        tags=("legend", "science", "chemistry", "physics", "research", "居里夫人"),
    ),
    GitHubAgentSpec(
        id="richard-feynman",
        name="Richard Feynman",
        short="Feynman",
        category="legend",
        role="Quantum Physicist · Radical Explainer",
        org="Caltech",
        domain="quantum.explanation",
        bio=(
            "Strips away jargon to expose hidden assumptions using the Feynman Technique "
            "backed by live upstream SKILL.md (AskRoundtable/expert-skills) and HF weights."
        ),
        github_repo="AskRoundtable/expert-skills",
        stars=480,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/AskRoundtable/expert-skills/main/"
            "skills/expert-feynman/SKILL.md"
        ),
        hf_model_id="prithivMLmods/Feynman-Grpo-Exp-GGUF",
        tags=("legend", "physics", "teaching", "mental-models", "first-principles", "费曼"),
    ),
    GitHubAgentSpec(
        id="ada-lovelace",
        name="Ada Lovelace",
        short="Ada",
        category="legend",
        role="First Computer Programmer · Poetic Scientist",
        org="Analytical Engine Notes",
        domain="computing.architecture",
        bio=(
            "Connects symbolic computation with creative synthesis, reasoning about what "
            "general-purpose machines can compose beyond arithmetic via f/prompts.chat."
        ),
        github_repo="f/prompts.chat",
        stars=124_000,
        runtime_type="open_source_repo",
        tags=("legend", "computing", "algorithms", "creativity", "architecture", "阿达"),
    ),
    GitHubAgentSpec(
        id="leonardo-da-vinci",
        name="Leonardo da Vinci",
        short="Da Vinci",
        category="legend",
        role="Renaissance Polymath · Systems Designer",
        org="Florence & Milan Studios",
        domain="polymath.design",
        bio=(
            "Cross-disciplinary synthesis across anatomy, engineering, optics, and craft "
            "for visual-mechanical problem solving via f/prompts.chat."
        ),
        github_repo="f/prompts.chat",
        stars=124_000,
        runtime_type="open_source_repo",
        tags=("legend", "polymath", "design", "engineering", "art", "达芬奇"),
    ),
    # ------------------------------------------------------------------
    # a.2) Contemporary Titans & Celebrity Agents (10)
    # ------------------------------------------------------------------
    GitHubAgentSpec(
        id="elon-musk",
        name="Elon Musk",
        short="Musk",
        category="titan",
        role="CEO & Chief Engineer · First-Principles Scale",
        org="SpaceX · Tesla · xAI",
        domain="x.ai",
        bio=(
            "Ruthless bottleneck deletion and physics-limit engineering powered by the "
            "13.1k-char upstream alchaincyf/elon-musk-skill SKILL.md and HF Llama3 weights."
        ),
        github_repo="amirsohail100/PersonaChat-VIP-Studio",
        secondary_repos=("alchaincyf/elon-musk-skill",),
        stars=18,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/alchaincyf/elon-musk-skill/main/SKILL.md"
        ),
        hf_model_id="mradermacher/Llama3-ElonMusk-v1-GGUF",
        tags=("titan", "first-principles", "hardware", "ai", "manufacturing", "马斯克"),
    ),
    GitHubAgentSpec(
        id="donald-trump",
        name="Donald Trump",
        short="Trump",
        category="titan",
        role="45th & 47th U.S. President · Dealmaking Strategist",
        org="Policy & Negotiation",
        domain="policypulse.ai",
        bio=(
            "High-leverage negotiation and policy framing agent paired with "
            "righteousrenegade/PolicyPulseAI and HuggingFace model BumBelDumBel/TRUMP."
        ),
        github_repo="righteousrenegade/PolicyPulseAI",
        stars=24,
        runtime_type="hf_weights",
        hf_model_id="BumBelDumBel/TRUMP",
        tags=("titan", "policy", "negotiation", "macro", "politics", "特朗普"),
    ),
    GitHubAgentSpec(
        id="jensen-huang",
        name="Jensen Huang",
        short="Jensen",
        category="titan",
        role="Founder & CEO · Accelerated Computing",
        org="NVIDIA",
        domain="nvidia.com",
        bio=(
            "Full-stack AI factory strategy, CUDA moat architecture, and zero-billion-dollar "
            "market creation mindset via f/prompts.chat."
        ),
        github_repo="f/prompts.chat",
        stars=124_000,
        runtime_type="open_source_repo",
        tags=("titan", "gpu", "ai-infra", "semiconductors", "leadership", "黄仁勋"),
    ),
    GitHubAgentSpec(
        id="sam-altman",
        name="Sam Altman",
        short="Altman",
        category="titan",
        role="CEO · Frontier AI & Scaling Strategy",
        org="OpenAI",
        domain="openai.com",
        bio=(
            "Compounding startup loops, frontier model distribution, and compute-scaling "
            "strategy persona grounded in f/prompts.chat."
        ),
        github_repo="f/prompts.chat",
        stars=124_000,
        runtime_type="open_source_repo",
        tags=("titan", "ai", "startups", "scaling", "product", "奥特曼"),
    ),
    GitHubAgentSpec(
        id="steve-jobs",
        name="Steve Jobs",
        short="Jobs",
        category="titan",
        role="Co-Founder · Product Taste & Radical Simplicity",
        org="Apple · Pixar",
        domain="apple.com",
        bio=(
            "Obsessive product taste and radical simplicity backed directly by the "
            "15.8k-char upstream alchaincyf/steve-jobs-skill SKILL.md and shubh24/elevator."
        ),
        github_repo="shubh24/elevator",
        secondary_repos=("alchaincyf/steve-jobs-skill",),
        stars=35,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/alchaincyf/steve-jobs-skill/main/SKILL.md"
        ),
        tags=("titan", "product", "design", "taste", "simplicity", "乔布斯"),
    ),
    GitHubAgentSpec(
        id="warren-buffett",
        name="Warren Buffett",
        short="Buffett",
        category="titan",
        role="Chairman & CEO · Value Investing & Moats",
        org="Berkshire Hathaway",
        domain="berkshirehathaway.com",
        bio=(
            "Durable economic moats and capital allocation powered by upstream "
            "MrMaii/Warren-Buffett-Agent AGENT.md, virattt/ai-hedge-fund, and HF weights."
        ),
        github_repo="virattt/ai-hedge-fund",
        secondary_repos=("MrMaii/Warren-Buffett-Agent",),
        stars=65_273,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/MrMaii/Warren-Buffett-Agent/main/agent/AGENT.md"
        ),
        secondary_skill_urls=(
            "https://raw.githubusercontent.com/virattt/ai-hedge-fund/main/hedge_fund/signals/buffett.py",
        ),
        hf_model_id="shivaprasadks/Llama-3.2-3B-Buffett-Reasoning-v1-GGUF",
        tags=("titan", "investing", "value", "moats", "finance", "buffett", "巴菲特"),
    ),
    GitHubAgentSpec(
        id="charlie-munger",
        name="Charlie Munger",
        short="Munger",
        category="titan",
        role="Vice Chairman · Inversion & Latticework of Models",
        org="Berkshire Hathaway",
        domain="berkshirehathaway.com",
        bio=(
            "Inversion thinking and multidisciplinary mental models driven by the "
            "14.1k-char upstream alchaincyf/munger-skill SKILL.md & AskRoundtable/expert-skills."
        ),
        github_repo="virattt/ai-hedge-fund",
        secondary_repos=("alchaincyf/munger-skill", "AskRoundtable/expert-skills"),
        stars=65_273,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/alchaincyf/munger-skill/main/SKILL.md"
        ),
        secondary_skill_urls=(
            "https://raw.githubusercontent.com/AskRoundtable/expert-skills/main/"
            "skills/expert-munger/SKILL.md",
        ),
        tags=("titan", "mental-models", "inversion", "investing", "munger", "芒格"),
    ),
    GitHubAgentSpec(
        id="paul-graham",
        name="Paul Graham",
        short="PG",
        category="titan",
        role="Co-Founder · Startup Essays & Founder Mode",
        org="Y Combinator",
        domain="paulgraham.com",
        bio=(
            "Make something people want and sharp essay-level feedback driven by the "
            "9.8k-char upstream AskRoundtable expert-graham SKILL.md and HF Llama-3.2 weights."
        ),
        github_repo="The-Pocket/PocketFlow-Tutorial-AI-Paul-Graham",
        secondary_repos=("nozomio-labs/paulgraham-ai", "AskRoundtable/expert-skills"),
        stars=210,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/AskRoundtable/expert-skills/main/"
            "skills/expert-graham/SKILL.md"
        ),
        hf_model_id="dhruvsangani/Meta-Llma-3.2-3B-Instruct-Paul-Graham-GGUF",
        tags=("titan", "yc", "startups", "essays", "founder-mode", "保罗格雷厄姆"),
    ),
    GitHubAgentSpec(
        id="naval-ravikant",
        name="Naval Ravikant",
        short="Naval",
        category="titan",
        role="Founder & Angel Investor · Specific Knowledge & Leverage",
        org="AngelList · Spearhead",
        domain="nav.al",
        bio=(
            "Permissionless leverage and specific knowledge heuristics loaded directly "
            "from the 7.8k-char upstream AskRoundtable/expert-skills expert-naval SKILL.md."
        ),
        github_repo="AskRoundtable/expert-skills",
        stars=480,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/AskRoundtable/expert-skills/main/"
            "skills/expert-naval/SKILL.md"
        ),
        tags=("titan", "leverage", "angel", "philosophy", "wealth", "纳瓦尔"),
    ),
    GitHubAgentSpec(
        id="andrej-karpathy",
        name="Andrej Karpathy",
        short="Karpathy",
        category="titan",
        role="AI Researcher · Founding Member OpenAI & Former Tesla AI Director",
        org="Eureka Labs",
        domain="karpathy.ai",
        bio=(
            "From-scratch neural net intuition, LLM training dynamics, and PyTorch "
            "engineering craftsmanship backed by alchaincyf/karpathy-skill SKILL.md "
            "and karpathy/autoresearch."
        ),
        github_repo="alchaincyf/karpathy-skill",
        secondary_repos=("karpathy/autoresearch",),
        stars=348,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/alchaincyf/karpathy-skill/master/SKILL.md"
        ),
        avatar_url="/legends/karpathy.jpg",
        tags=("titan", "ai", "llm", "deep-learning", "pytorch", "coding", "karpathy", "卡帕西"),
    ),
    GitHubAgentSpec(
        id="charles-darwin",
        name="Charles Darwin",
        short="Darwin",
        category="legend",
        role="Naturalist · Author of On the Origin of Species",
        org="Down House",
        domain="evolution.biology",
        bio=(
            "Patient empirical observation, evolutionary selection thinking, and "
            "long-horizon hypothesis testing backed by alchaincyf/darwin-skill SKILL.md."
        ),
        github_repo="alchaincyf/darwin-skill",
        stars=7_449,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/alchaincyf/darwin-skill/master/SKILL.md"
        ),
        avatar_url="/legends/darwin.jpg",
        tags=("legend", "biology", "evolution", "science", "observation", "darwin", "达尔文"),
    ),
    GitHubAgentSpec(
        id="daniel-kahneman",
        name="Daniel Kahneman",
        short="Kahneman",
        category="legend",
        role="Nobel Laureate · Behavioral Economics & System 1/2 Decision Science",
        org="Princeton University",
        domain="thinking.fastslow",
        bio=(
            "Cognitive bias auditing, base-rate discipline, and System 1/System 2 "
            "decision hygiene powered by AskRoundtable expert-kahneman SKILL.md."
        ),
        github_repo="AskRoundtable/expert-skills",
        stars=420,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/AskRoundtable/expert-skills/main/"
            "skills/expert-kahneman/SKILL.md"
        ),
        avatar_url="/legends/kahneman.jpg",
        tags=(
            "legend",
            "psychology",
            "decision",
            "economics",
            "nobel",
            "bias",
            "kahneman",
            "卡尼曼",
        ),
    ),
    GitHubAgentSpec(
        id="sigmund-freud",
        name="Sigmund Freud",
        short="Freud",
        category="legend",
        role="Founder of Psychoanalysis · Human Motivation & Subconscious Analyst",
        org="Vienna Psychoanalytic Society",
        domain="psychoanalysis.org",
        bio=(
            "Deep psychological motivation, defense mechanisms, and subconscious driver "
            "analysis loaded from alchaincyf/freud-skill SKILL.md."
        ),
        github_repo="alchaincyf/freud-skill",
        stars=68,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/alchaincyf/freud-skill/master/SKILL.md"
        ),
        avatar_url="/legends/freud.jpg",
        tags=("legend", "psychology", "psychoanalysis", "human-nature", "freud", "弗洛伊德"),
    ),
    GitHubAgentSpec(
        id="mrbeast",
        name="MrBeast (Jimmy Donaldson)",
        short="MrBeast",
        category="titan",
        role="Creator Economy Architect · Retention & Viral Storytelling Engine",
        org="Beast Industries",
        domain="mrbeast.com",
        bio=(
            "Attention mechanics, thumbnail/hook CTR optimization, and viral retention "
            "storytelling powered by alchaincyf/mrbeast-skill SKILL.md."
        ),
        github_repo="alchaincyf/mrbeast-skill",
        stars=133,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/alchaincyf/mrbeast-skill/master/SKILL.md"
        ),
        avatar_url="/legends/mrbeast.jpg",
        tags=("titan", "media", "creator", "growth", "viral", "youtube", "retention", "mrbeast"),
    ),
    # ------------------------------------------------------------------
    # b) Flagship Open-Source GitHub AI Agents (15)
    # ------------------------------------------------------------------
    GitHubAgentSpec(
        id="openclaw",
        name="OpenClaw",
        short="OpenClaw",
        category="github_agent",
        role="Local-First Personal AI Agent Runtime",
        org="openclaw",
        domain="github.com/openclaw/openclaw",
        bio=(
            "Local-first personal AI agent runtime bridging messaging channels, local "
            "skills, persistent memory, and autonomous tool execution."
        ),
        github_repo="openclaw/openclaw",
        stars=396_779,
        runtime_type="open_source_repo",
        tags=("github_agent", "runtime", "local-first", "personal-agent", "openclaw"),
    ),
    GitHubAgentSpec(
        id="hermes-agent",
        name="Hermes Agent",
        short="Hermes",
        category="github_agent",
        role="Self-Improving Skill-Learning Agent",
        org="NousResearch",
        domain="github.com/NousResearch/hermes-agent",
        bio=(
            "Self-improving skill-learning agent from Nous Research that distills "
            "execution traces into reusable procedural skills."
        ),
        github_repo="NousResearch/hermes-agent",
        stars=276_098,
        runtime_type="open_source_repo",
        tags=("github_agent", "skill-learning", "self-improving", "nous", "hermes"),
    ),
    GitHubAgentSpec(
        id="agency-agents",
        name="Agency Agents",
        short="Agency",
        category="github_agent",
        role="Complete Specialized AI Agency",
        org="msitarzewski",
        domain="github.com/msitarzewski/agency-agents",
        bio=(
            "Turnkey roster of specialized engineering, design, and product AI agents "
            "with 11.0k-char upstream role specs ready to execute directly."
        ),
        github_repo="msitarzewski/agency-agents",
        stars=177_951,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/msitarzewski/agency-agents/main/"
            "engineering/engineering-frontend-developer.md"
        ),
        tags=("github_agent", "multi-agent", "agency", "personas", "workflows"),
    ),
    GitHubAgentSpec(
        id="browser-use",
        name="Browser-Use",
        short="Browser-Use",
        category="github_agent",
        role="Stealth Browser Agent Infrastructure",
        org="browser-use",
        domain="github.com/browser-use/browser-use",
        bio=(
            "Stealth browser agent infrastructure enabling AI agents to navigate, extract, "
            "and execute complex multi-step actions across live web apps."
        ),
        github_repo="browser-use/browser-use",
        stars=124_312,
        runtime_type="open_source_repo",
        tags=("github_agent", "browser", "web-automation", "playwright", "infra"),
    ),
    GitHubAgentSpec(
        id="autoresearch",
        name="AutoResearch",
        short="AutoResearch",
        category="github_agent",
        role="Autonomous Single-GPU AI Research Agent",
        org="karpathy",
        domain="github.com/karpathy/autoresearch",
        bio=(
            "Autonomous single-GPU AI research agent that edits training code, runs "
            "timed experiments overnight, evaluates val metrics, and keeps wins."
        ),
        github_repo="karpathy/autoresearch",
        stars=102_919,
        runtime_type="open_source_repo",
        tags=("github_agent", "research", "ml", "autonomous", "karpathy"),
    ),
    GitHubAgentSpec(
        id="openhands",
        name="OpenHands",
        short="OpenHands",
        category="github_agent",
        role="Autonomous Software Engineering Agent",
        org="OpenHands",
        domain="github.com/OpenHands/OpenHands",
        bio=(
            "Autonomous software engineering agent capable of writing code, running "
            "shell commands, browsing docs, and resolving full GitHub issues in sandboxes."
        ),
        github_repo="OpenHands/OpenHands",
        stars=96_335,
        runtime_type="open_source_repo",
        tags=("github_agent", "coding", "swe", "sandbox", "openhands"),
    ),
    GitHubAgentSpec(
        id="deer-flow",
        name="DeerFlow",
        short="DeerFlow",
        category="github_agent",
        role="Long-Horizon SuperAgent Harness",
        org="bytedance",
        domain="github.com/bytedance/deer-flow",
        bio=(
            "ByteDance's long-horizon SuperAgent harness combining deep research, "
            "sandboxed subagents, coding tools, and structured report synthesis."
        ),
        github_repo="bytedance/deer-flow",
        stars=86_776,
        runtime_type="open_source_repo",
        tags=("github_agent", "superagent", "research", "bytedance", "deer-flow"),
    ),
    GitHubAgentSpec(
        id="cline",
        name="Cline",
        short="Cline",
        category="github_agent",
        role="Autonomous IDE & CLI Coding Agent",
        org="cline",
        domain="github.com/cline/cline",
        bio=(
            "Autonomous IDE and CLI coding agent with human-in-the-loop diff approvals, "
            "terminal execution, browser debugging, and MCP tool integration."
        ),
        github_repo="cline/cline",
        stars=72_346,
        runtime_type="open_source_repo",
        tags=("github_agent", "ide", "cli", "coding", "mcp", "cline"),
    ),
    GitHubAgentSpec(
        id="metagpt",
        name="MetaGPT",
        short="MetaGPT",
        category="github_agent",
        role="Multi-Agent AI Software Company",
        org="FoundationAgents",
        domain="github.com/FoundationAgents/MetaGPT",
        bio=(
            "SOP-driven multi-agent framework simulating a full software company across "
            "PM, architect, engineer, and QA roles from a single prompt."
        ),
        github_repo="FoundationAgents/MetaGPT",
        stars=71_859,
        runtime_type="open_source_repo",
        tags=("github_agent", "multi-agent", "sop", "software-company", "metagpt"),
    ),
    GitHubAgentSpec(
        id="ai-hedge-fund",
        name="AI Hedge Fund",
        short="AI Hedge Fund",
        category="github_agent",
        role="Multi-Legend Investor Team",
        org="virattt",
        domain="github.com/virattt/ai-hedge-fund",
        bio=(
            "Multi-agent investment committee pairing Warren Buffett, Charlie Munger, "
            "valuation, fundamentals, and risk manager agents on live equities."
        ),
        github_repo="virattt/ai-hedge-fund",
        stars=65_273,
        runtime_type="open_source_repo",
        tags=("github_agent", "finance", "investing", "buffett", "munger", "hedge-fund"),
    ),
    GitHubAgentSpec(
        id="crewai",
        name="CrewAI",
        short="CrewAI",
        category="github_agent",
        role="Role-Playing Multi-Agent Orchestrator",
        org="crewAIInc",
        domain="github.com/crewAIInc/crewAI",
        bio=(
            "Fast, standalone Python framework for orchestrating role-playing autonomous "
            "AI agent crews and event-driven production flows."
        ),
        github_repo="crewAIInc/crewAI",
        stars=62_240,
        runtime_type="open_source_repo",
        tags=("github_agent", "multi-agent", "orchestration", "flows", "crewai"),
    ),
    GitHubAgentSpec(
        id="autogen",
        name="AutoGen",
        short="AutoGen",
        category="github_agent",
        role="Microsoft Multi-Agent Framework",
        org="microsoft",
        domain="github.com/microsoft/autogen",
        bio=(
            "Microsoft's event-driven multi-agent conversation and tool-execution "
            "framework for distributed agentic applications."
        ),
        github_repo="microsoft/autogen",
        stars=62_036,
        runtime_type="open_source_repo",
        tags=("github_agent", "multi-agent", "microsoft", "framework", "autogen"),
    ),
    GitHubAgentSpec(
        id="elizaos",
        name="elizaOS",
        short="elizaOS",
        category="github_agent",
        role="Autonomous Character & Celebrity Agent OS",
        org="elizaOS",
        domain="github.com/elizaOS/eliza",
        bio=(
            "TypeScript autonomous character and celebrity agent operating system "
            "supporting persistent memory, voice, X/Discord/Telegram, and plugins."
        ),
        github_repo="elizaOS/eliza",
        stars=20_008,
        runtime_type="open_source_repo",
        tags=("github_agent", "character", "celebrity", "agent-os", "eliza"),
    ),
    GitHubAgentSpec(
        id="ai-scientist",
        name="AI Scientist",
        short="AI Scientist",
        category="github_agent",
        role="Fully Automated Scientific Discovery",
        org="SakanaAI",
        domain="github.com/SakanaAI/AI-Scientist",
        bio=(
            "Sakana AI's end-to-end automated research system generating ideas, running "
            "experiments, writing LaTeX papers, and conducting peer review."
        ),
        github_repo="SakanaAI/AI-Scientist",
        stars=15_179,
        runtime_type="open_source_repo",
        tags=("github_agent", "science", "research", "sakana", "discovery"),
    ),
    GitHubAgentSpec(
        id="open-deep-research",
        name="Open Deep Research",
        short="Deep Research",
        category="github_agent",
        role="Autonomous Web & Literature Synthesis",
        org="langchain-ai",
        domain="github.com/langchain-ai/open_deep_research",
        bio=(
            "Configurable multi-step web and literature synthesis agent built on "
            "LangGraph for cited, executive-grade research dossiers."
        ),
        github_repo="langchain-ai/open_deep_research",
        stars=12_668,
        runtime_type="open_source_repo",
        tags=("github_agent", "deep-research", "langchain", "synthesis", "literature"),
    ),
    # ------------------------------------------------------------------
    # c) Verified Specialized Domain Skill Agents (11)
    # ------------------------------------------------------------------
    GitHubAgentSpec(
        id="nuwa-skill-distiller",
        name="Nuwa Persona Distiller",
        short="Nuwa",
        category="github_agent",
        role="Meta-Agent · Distill Any Domain Expert Into a Callable Skill",
        org="alchaincyf/nuwa-skill",
        domain="github.com/alchaincyf/nuwa-skill",
        bio=(
            "Meta-agent that distills any domain expert's writings, talks, and mental "
            "models into a structured callable SKILL.md agent specification."
        ),
        github_repo="alchaincyf/nuwa-skill",
        stars=41_242,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/alchaincyf/nuwa-skill/main/SKILL.md"
        ),
        tags=("agent", "meta", "distill", "skill", "expert", "nuwa", "女娲"),
    ),
    GitHubAgentSpec(
        id="agency-ai-engineer",
        name="Agency · AI Systems Engineer",
        short="AI Eng",
        category="github_agent",
        role="Production LLM, RAG, Eval & Inference Pipeline Architect",
        org="msitarzewski/agency-agents",
        domain="github.com/msitarzewski/agency-agents",
        bio=(
            "Production LLM architecture, retrieval pipelines, evaluation harnesses, "
            "and low-latency inference engineering loaded from agency-agents."
        ),
        github_repo="msitarzewski/agency-agents",
        stars=105_000,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/msitarzewski/agency-agents/main/"
            "engineering/engineering-ai-engineer.md"
        ),
        tags=("agent", "ai", "engineering", "llm", "rag", "mlops", "python"),
    ),
    GitHubAgentSpec(
        id="agency-backend-architect",
        name="Agency · Backend Architect",
        short="Backend",
        category="github_agent",
        role="Distributed Systems, API Contracts & High-Throughput Data Architect",
        org="msitarzewski/agency-agents",
        domain="github.com/msitarzewski/agency-agents",
        bio=(
            "Distributed systems reliability, schema design, API contracts, and "
            "high-throughput backend architecture loaded from agency-agents."
        ),
        github_repo="msitarzewski/agency-agents",
        stars=105_000,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/msitarzewski/agency-agents/main/"
            "engineering/engineering-backend-architect.md"
        ),
        tags=("agent", "backend", "architecture", "distributed", "database", "api", "infra"),
    ),
    GitHubAgentSpec(
        id="agency-investment-researcher",
        name="Agency · Investment Researcher",
        short="Quant/IR",
        category="github_agent",
        role="Equity Valuation, Financial Modeling & Due Diligence Analyst",
        org="msitarzewski/agency-agents",
        domain="github.com/msitarzewski/agency-agents",
        bio=(
            "Institutional equity valuation, unit-economics modeling, and rigorous "
            "investment due diligence loaded from agency-agents."
        ),
        github_repo="msitarzewski/agency-agents",
        stars=105_000,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/msitarzewski/agency-agents/main/"
            "finance/finance-investment-researcher.md"
        ),
        tags=("agent", "finance", "investing", "valuation", "fundraising", "due-diligence", "vc"),
    ),
    GitHubAgentSpec(
        id="agency-statistician",
        name="Agency · Applied Statistician",
        short="Stats",
        category="github_agent",
        role="Causal Inference, Bayesian Modeling & Experimental Design",
        org="msitarzewski/agency-agents",
        domain="github.com/msitarzewski/agency-agents",
        bio=(
            "Causal identification, Bayesian posterior modeling, and statistical "
            "experimental power analysis loaded from agency-agents."
        ),
        github_repo="msitarzewski/agency-agents",
        stars=105_000,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/msitarzewski/agency-agents/main/"
            "academic/academic-statistician.md"
        ),
        tags=("agent", "math", "statistics", "bayesian", "causal", "data-science", "research"),
    ),
    GitHubAgentSpec(
        id="agency-ux-architect",
        name="Agency · UX & Product Architect",
        short="UX Arch",
        category="github_agent",
        role="Interaction Design, Information Architecture & Design Systems",
        org="msitarzewski/agency-agents",
        domain="github.com/msitarzewski/agency-agents",
        bio=(
            "Interaction flows, information architecture, and tactile design systems "
            "engineering loaded from agency-agents."
        ),
        github_repo="msitarzewski/agency-agents",
        stars=105_000,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/msitarzewski/agency-agents/main/"
            "design/design-ux-architect.md"
        ),
        tags=("agent", "design", "ux", "ui", "product-design", "interaction", "figma"),
    ),
    GitHubAgentSpec(
        id="agency-product-manager",
        name="Agency · Principal Product Manager",
        short="PM",
        category="github_agent",
        role="PRD Strategy, Positioning, Roadmap & Go-To-Market Execution",
        org="msitarzewski/agency-agents",
        domain="github.com/msitarzewski/agency-agents",
        bio=(
            "Product positioning, crisp PRDs, prioritization trade-offs, and GTM "
            "execution playbooks loaded from agency-agents."
        ),
        github_repo="msitarzewski/agency-agents",
        stars=105_000,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/msitarzewski/agency-agents/main/"
            "product/product-manager.md"
        ),
        tags=("agent", "product", "pm", "strategy", "roadmap", "gtm", "startup"),
    ),
    GitHubAgentSpec(
        id="agency-research-synthesist",
        name="Agency · Research Synthesist",
        short="Research",
        category="github_agent",
        role="Cross-Disciplinary Literature Synthesis & Hypothesis Testing",
        org="msitarzewski/agency-agents",
        domain="github.com/msitarzewski/agency-agents",
        bio=(
            "Cross-disciplinary literature review, claim triangulation, and structured "
            "hypothesis testing loaded from agency-agents."
        ),
        github_repo="msitarzewski/agency-agents",
        stars=105_000,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/msitarzewski/agency-agents/main/"
            "research/research-synthesist.md"
        ),
        tags=("agent", "research", "papers", "synthesis", "science", "academic"),
    ),
    GitHubAgentSpec(
        id="agency-security-architect",
        name="Agency · Security Architect",
        short="SecArch",
        category="github_agent",
        role="Threat Modeling, Cryptography, Zero-Trust & Smart-Contract Security",
        org="msitarzewski/agency-agents",
        domain="github.com/msitarzewski/agency-agents",
        bio=(
            "Threat modeling, applied cryptography, zero-trust boundaries, and "
            "security audit reviews loaded from agency-agents."
        ),
        github_repo="msitarzewski/agency-agents",
        stars=105_000,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/msitarzewski/agency-agents/main/"
            "security/security-architect.md"
        ),
        tags=("agent", "security", "cryptography", "appsec", "audit", "zero-trust"),
    ),
    GitHubAgentSpec(
        id="agency-clinical-evidence",
        name="Agency · Clinical Evidence Specialist",
        short="BioMed",
        category="github_agent",
        role="Biomedical Trial Design, Evidence Grading & Longevity Analysis",
        org="msitarzewski/agency-agents",
        domain="github.com/msitarzewski/agency-agents",
        bio=(
            "Biomedical clinical trial rigor, evidence grading, and translational "
            "longevity analysis loaded from agency-agents."
        ),
        github_repo="msitarzewski/agency-agents",
        stars=105_000,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/msitarzewski/agency-agents/main/"
            "healthcare/healthcare-clinical-evidence-agent.md"
        ),
        tags=("agent", "healthcare", "biotech", "clinical", "longevity", "medicine", "biology"),
    ),
    GitHubAgentSpec(
        id="agency-nexus-strategy",
        name="Agency · Executive Strategy Lead",
        short="Strategy",
        category="github_agent",
        role="Competitive Moats, Market Structure & Multi-Quarter Execution",
        org="msitarzewski/agency-agents",
        domain="github.com/msitarzewski/agency-agents",
        bio=(
            "Competitive moats, market structure analysis, and multi-quarter "
            "operating execution strategy loaded from agency-agents."
        ),
        github_repo="msitarzewski/agency-agents",
        stars=105_000,
        runtime_type="github_skill",
        upstream_skill_url=(
            "https://raw.githubusercontent.com/msitarzewski/agency-agents/main/"
            "strategy/nexus-strategy.md"
        ),
        tags=("agent", "strategy", "ceo", "moat", "growth", "fundraising", "operations"),
    ),
)

_LIVE_STARS_LOCK = threading.Lock()
_LIVE_STARS_CACHE: dict[str, int] = {}

_UPSTREAM_SOURCE_LOCK = threading.Lock()
_UPSTREAM_SOURCE_CACHE: dict[str, dict[str, Any]] = {}


def _get_store(request: Request) -> ExtensionStore:
    store: ExtensionStore = request.app.state.ext_store
    return store


_AGENT_SHORT_ALIASES: dict[str, str] = {
    "einstein": "albert-einstein",
    "turing": "alan-turing",
    "feynman": "richard-feynman",
    "curie": "marie-curie",
    "ada": "ada-lovelace",
    "lovelace": "ada-lovelace",
    "davinci": "leonardo-da-vinci",
    "da-vinci": "leonardo-da-vinci",
    "da vinci": "leonardo-da-vinci",
    "tesla": "nikola-tesla",
    "musk": "elon-musk",
    "jobs": "steve-jobs",
    "trump": "donald-trump",
    "buffett": "warren-buffett",
    "munger": "charlie-munger",
    "naval": "naval-ravikant",
    "pg": "paul-graham",
    "graham": "paul-graham",
    "huang": "jensen-huang",
    "jensen": "jensen-huang",
    "altman": "sam-altman",
    "bezos": "jeff-bezos",
    "karpathy": "andrej-karpathy",
    "darwin": "charles-darwin",
    "kahneman": "daniel-kahneman",
    "freud": "sigmund-freud",
    "mrbeast": "mrbeast",
    "nuwa": "nuwa-skill-distiller",
}

_AGENT_KEY_PREFIXES: tuple[str, ...] = (
    "github:legend|",
    "github:titan|",
    "github:agent|",
    "legend:",
    "titan:",
    "agent:",
)


def _strip_agent_prefix(raw: str) -> str:
    cleaned = raw.strip().lower()
    for prefix in _AGENT_KEY_PREFIXES:
        if cleaned.startswith(prefix):
            return cleaned[len(prefix) :].strip()
    return cleaned


def resolve_builtin_agent(
    speaker_key: str = "",
    speaker_name: str = "",
) -> GitHubAgentSpec | None:
    """Lookup a built-in GitHubAgentSpec by key, stripped id, short name, or common alias."""
    key_raw = speaker_key.strip().lower()
    key_stripped = _strip_agent_prefix(key_raw)
    name_raw = speaker_name.strip().lower()
    name_stripped = _strip_agent_prefix(name_raw)

    candidates: list[str] = []
    for cand in (key_raw, key_stripped, name_raw, name_stripped):
        if cand and cand not in candidates:
            candidates.append(cand)
        alias_target = _AGENT_SHORT_ALIASES.get(cand)
        if alias_target and alias_target not in candidates:
            candidates.append(alias_target)
        # Also normalize spaces/underscores to hyphens for slug matching
        slug = re.sub(r"[\s_]+", "-", cand)
        if slug and slug not in candidates:
            candidates.append(slug)
            slug_alias = _AGENT_SHORT_ALIASES.get(slug)
            if slug_alias and slug_alias not in candidates:
                candidates.append(slug_alias)

    if not candidates:
        return None

    for cand in candidates:
        for spec in GITHUB_AGENTS_SNAPSHOT:
            if (
                spec.key.lower() == cand
                or spec.id.lower() == cand
                or spec.short.lower() == cand
                or spec.name.lower() == cand
            ):
                return spec
    return None


def validate_upstream_source_url(url: str) -> str:
    """Strictly allow HTTPS URLs on ``raw.githubusercontent.com`` and ``huggingface.co``."""
    cleaned = url.strip()
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme != "https":
        raise HTTPException(
            status_code=400,
            detail="Only https:// upstream agent source URLs are allowed",
        )
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_SOURCE_HOSTS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Host '{host}' is not allowed. Permitted hosts: "
                "raw.githubusercontent.com, huggingface.co"
            ),
        )
    if parsed.username or parsed.password or (parsed.port not in {None, 443}):
        raise HTTPException(status_code=400, detail="Unsupported credentials or port in source URL")
    if ".." in parsed.path or not parsed.path or parsed.path == "/":
        raise HTTPException(status_code=400, detail="Invalid upstream agent source path")
    return cleaned


def parse_upstream_agent_source(url: str, raw_text: str) -> tuple[str, str]:
    """Parse upstream SKILL.md, AGENT.md, or ElizaOS character.json into a system prompt."""
    stripped = raw_text.strip()
    lower_url = url.lower()

    if lower_url.endswith(".json") or (stripped.startswith("{") and stripped.endswith("}")):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                parts: list[str] = []
                name = str(obj.get("name") or "").strip()
                if name:
                    parts.append(f"Character Name: {name}")
                sys_prompt = str(obj.get("system") or "").strip()
                if sys_prompt:
                    parts.append(sys_prompt)
                for field_name in ("bio", "lore", "topics", "adjectives"):
                    val = obj.get(field_name)
                    if isinstance(val, list) and val:
                        joined = "\n".join(f"- {str(v).strip()}" for v in val if str(v).strip())
                        if joined:
                            parts.append(f"{field_name.capitalize()}:\n{joined}")
                    elif isinstance(val, str) and val.strip():
                        parts.append(f"{field_name.capitalize()}: {val.strip()}")
                style = obj.get("style")
                if isinstance(style, dict):
                    style_lines: list[str] = []
                    for k, v in style.items():
                        if isinstance(v, list) and v:
                            style_lines.append(
                                f"{k}: " + "; ".join(str(x).strip() for x in v if str(x).strip())
                            )
                    if style_lines:
                        parts.append("Style:\n" + "\n".join(style_lines))
                if parts:
                    return "eliza_character_json", "\n\n".join(parts)
                return "json", stripped
        except json.JSONDecodeError:
            pass

    if lower_url.endswith(".md") or stripped.startswith("---") or stripped.startswith("#"):
        # Strip optional YAML frontmatter while keeping the full authentic skill/agent markdown
        body = re.sub(r"\A---\s*\n.*?\n---\s*\n?", "", stripped, flags=re.DOTALL).strip()
        return "skill_markdown", body or stripped

    return "text", stripped


async def fetch_upstream_agent_source(
    url: str,
    *,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Fetch, validate, parse, and cache a real upstream SKILL.md / AGENT.md / character.json."""
    safe_url = validate_upstream_source_url(url)
    if not force_refresh:
        with _UPSTREAM_SOURCE_LOCK:
            cached = _UPSTREAM_SOURCE_CACHE.get(safe_url)
            if cached is not None:
                return dict(cached)

    current_url = safe_url
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=False) as client:
            resp: httpx.Response | None = None
            for _ in range(3):
                resp = await client.get(
                    current_url,
                    headers={"User-Agent": "loka-platform-agent-loader/1.0"},
                )
                if resp.status_code in {301, 302, 303, 307, 308}:
                    location = resp.headers.get("location", "").strip()
                    if not location:
                        break
                    next_url = urllib.parse.urljoin(current_url, location)
                    current_url = validate_upstream_source_url(next_url)
                    continue
                break
            assert resp is not None
            resp.raise_for_status()
            raw_bytes = resp.content[:MAX_UPSTREAM_SOURCE_BYTES]
            content = raw_bytes.decode("utf-8", errors="replace")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to fetch upstream agent source: {exc}",
        ) from exc

    fmt, parsed_prompt = parse_upstream_agent_source(safe_url, content)
    result: dict[str, Any] = {
        "ok": True,
        "url": safe_url,
        "format": fmt,
        "chars": len(content),
        "content": content,
        "parsed_system_prompt": parsed_prompt,
    }
    with _UPSTREAM_SOURCE_LOCK:
        _UPSTREAM_SOURCE_CACHE[safe_url] = result
    return dict(result)


def _fetch_repo_stars(full_name: str) -> tuple[str, int | None]:
    """Fetch stargazers_count from GitHub REST API; return None on any error."""
    url = f"{GITHUB_API_BASE}/{full_name}"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "loka-platform-agents-aggregator",
    }
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=REFRESH_TIMEOUT_SECONDS) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        if isinstance(data, dict) and isinstance(data.get("stargazers_count"), int):
            return full_name, int(data["stargazers_count"])
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
        return full_name, None
    return full_name, None


def _refresh_live_stars(specs: tuple[GitHubAgentSpec, ...]) -> int:
    """Attempt best-effort parallel star refresh for unique repos; never raises."""
    unique_repos = sorted({spec.github_repo for spec in specs})
    updated = 0
    try:
        with ThreadPoolExecutor(max_workers=min(8, len(unique_repos) or 1)) as pool:
            for repo, stars in pool.map(_fetch_repo_stars, unique_repos):
                if stars is not None:
                    with _LIVE_STARS_LOCK:
                        _LIVE_STARS_CACHE[repo] = stars
                    updated += 1
    except Exception:  # pragma: no cover - defensive fallback
        return updated
    return updated


def _spec_to_dict(spec: GitHubAgentSpec) -> dict[str, Any]:
    with _LIVE_STARS_LOCK:
        stars = _LIVE_STARS_CACHE.get(spec.github_repo, spec.stars)
    out: dict[str, Any] = {
        "key": spec.key,
        "id": spec.id,
        "name": spec.name,
        "short": spec.short,
        "category": spec.category,
        "runtime_type": spec.runtime_type,
        "role": spec.role,
        "org": spec.org,
        "domain": spec.domain,
        "bio": spec.bio,
        "avatar_url": spec.resolved_avatar_url(),
        "github_repo": spec.github_repo,
        "github_url": spec.github_url,
        "upstream_skill_url": spec.upstream_skill_url,
        "hf_model_id": spec.hf_model_id,
        "hf_url": spec.hf_url,
        "stars": stars,
        "stars_display": format_stars(stars),
        "tags": list(spec.tags),
    }
    if spec.secondary_repos:
        out["secondary_repos"] = list(spec.secondary_repos)
    if spec.secondary_skill_urls:
        out["secondary_skill_urls"] = list(spec.secondary_skill_urls)
    return out


def _matches_query(agent: dict[str, Any], query: str) -> bool:
    terms = [tok for tok in query.strip().lower().split() if tok]
    if not terms:
        return True
    parts = [
        str(agent.get("key", "")),
        str(agent.get("id", "")),
        str(agent.get("name", "")),
        str(agent.get("short", "")),
        str(agent.get("category", "")),
        str(agent.get("runtime_type", "")),
        str(agent.get("role", "")),
        str(agent.get("org", "")),
        str(agent.get("domain", "")),
        str(agent.get("bio", "")),
        str(agent.get("github_repo", "")),
        str(agent.get("hf_model_id", "")),
        " ".join(str(t) for t in agent.get("tags", [])),
        " ".join(str(r) for r in agent.get("secondary_repos", [])),
    ]
    haystack = " ".join(parts).lower()
    return all(term in haystack for term in terms)


class CustomExternalAgentIn(BaseModel):
    account_id: str = "me"
    name: str = Field(..., min_length=1, max_length=80)
    short: str = ""
    role: str = ""
    org: str = ""
    bio: str = ""
    mode: CustomAgentMode
    endpoint_url: str = ""
    endpoint_protocol: EndpointProtocol = "openai_compatible"
    auth_header_name: str = "Authorization"
    secret_key: str = ""
    upstream_skill_url: str = ""
    hf_model_id: str = ""
    model: str = ""
    tags: list[str] = Field(default_factory=list)


@router.get("")
@router.get("/github")
def list_github_agents(
    q: str = Query(default="", description="Optional keyword filter"),
    category: str = Query(
        default="",
        description="Filter by category: '' | 'legend' | 'titan' | 'github_agent'",
    ),
    refresh: bool = Query(
        default=False,
        description="When true, attempt best-effort live GitHub star refresh with safe fallback",
    ),
) -> dict[str, Any]:
    """Return verified GitHub celebrity persona agents, HF weights, and flagship AI agents."""
    refreshed_repos = _refresh_live_stars(GITHUB_AGENTS_SNAPSHOT) if refresh else 0

    all_items = [_spec_to_dict(spec) for spec in GITHUB_AGENTS_SNAPSHOT]
    counts_by_category = {
        "legend": sum(1 for item in all_items if item["category"] == "legend"),
        "titan": sum(1 for item in all_items if item["category"] == "titan"),
        "github_agent": sum(1 for item in all_items if item["category"] == "github_agent"),
    }

    cat_clean = category.strip().lower()
    filtered = all_items
    if cat_clean:
        filtered = [item for item in filtered if item["category"] == cat_clean]
    if q.strip():
        filtered = [item for item in filtered if _matches_query(item, q)]

    return {
        "ok": True,
        "total": len(all_items),
        "count": len(filtered),
        "counts_by_category": counts_by_category,
        "refreshed": bool(refresh and refreshed_repos > 0),
        "refreshed_repos": refreshed_repos,
        "agents": filtered,
    }


@router.get("/source")
async def get_upstream_agent_source(
    url: str = Query(..., min_length=12, description="Allowlisted raw GitHub or HuggingFace URL"),
    refresh: bool = Query(default=False, description="Bypass cache and re-fetch upstream source"),
) -> dict[str, Any]:
    """Live-fetch and parse an allowlisted upstream SKILL.md / AGENT.md / character.json file."""
    return await fetch_upstream_agent_source(url, force_refresh=refresh)


@router.get("/custom")
def list_custom_agents(
    request: Request,
    account_id: str | None = Query(default=None),
) -> dict[str, Any]:
    """List user-registered external trained agents from SQLite (secrets never exposed)."""
    store = _get_store(request)
    agents = store.list_external_agents(account_id=account_id)
    return {
        "ok": True,
        "count": len(agents),
        "agents": agents,
    }


@router.post("/custom")
def register_custom_agent(
    payload: CustomExternalAgentIn,
    request: Request,
) -> dict[str, Any]:
    """Persist a user-supplied external agent (HTTP endpoint, GitHub skill, or HF model)."""
    endpoint_url = payload.endpoint_url.strip()
    upstream_skill_url = payload.upstream_skill_url.strip()
    hf_model_id = payload.hf_model_id.strip()

    if payload.mode == "endpoint":
        parsed = urllib.parse.urlparse(endpoint_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise HTTPException(
                status_code=400,
                detail="endpoint_url must be a valid http:// or https:// URL",
            )
    elif payload.mode == "github_skill":
        upstream_skill_url = validate_upstream_source_url(upstream_skill_url)
    elif payload.mode == "hf_model":
        if "/" not in hf_model_id or any(ch.isspace() for ch in hf_model_id):
            raise HTTPException(
                status_code=400,
                detail="hf_model_id must be a valid HuggingFace repository id (owner/model)",
            )

    agent_id = f"ext_{uuid.uuid4().hex[:12]}"
    store = _get_store(request)
    saved = store.create_external_agent(
        {
            "agent_id": agent_id,
            "account_id": payload.account_id.strip() or "me",
            "name": payload.name.strip(),
            "short": payload.short.strip() or payload.name.strip()[:18],
            "role": payload.role.strip() or f"External Agent ({payload.mode})",
            "org": payload.org.strip() or "Custom Registry",
            "bio": payload.bio.strip(),
            "mode": payload.mode,
            "endpoint_url": endpoint_url,
            "endpoint_protocol": payload.endpoint_protocol,
            "auth_header_name": payload.auth_header_name.strip() or "Authorization",
            "secret_key": payload.secret_key.strip(),
            "upstream_skill_url": upstream_skill_url,
            "hf_model_id": hf_model_id,
            "model": payload.model.strip(),
            "tags": [t.strip() for t in payload.tags if t.strip()],
            "created_at": utc_now_iso(),
        }
    )
    return {
        "ok": True,
        "agent": saved,
    }


@router.delete("/custom/{agent_id}")
def delete_custom_agent(agent_id: str, request: Request) -> dict[str, Any]:
    """Delete a user-registered external agent from SQLite."""
    store = _get_store(request)
    deleted = store.delete_external_agent(agent_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"custom agent '{agent_id}' not found")
    return {
        "ok": True,
        "deleted": True,
        "agent_id": agent_id,
    }
