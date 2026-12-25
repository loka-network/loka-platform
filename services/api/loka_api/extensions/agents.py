"""GitHub celebrity persona agents & flagship open-source AI agent aggregator."""

from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal

from fastapi import APIRouter, Query

router = APIRouter(prefix="/api/v1/agents", tags=["agents"])

AgentCategory = Literal["legend", "titan", "github_agent"]

GITHUB_API_BASE = "https://api.github.com/repos"
REFRESH_TIMEOUT_SECONDS = 3.5


@dataclass(frozen=True, slots=True)
class GitHubAgentSpec:
    """Verified snapshot metadata for a GitHub celebrity or open-source AI agent."""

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
    secondary_repos: tuple[str, ...] = ()
    avatar_url: str = ""

    @property
    def key(self) -> str:
        prefix = "agent" if self.category == "github_agent" else self.category
        return f"github:{prefix}|{self.id}"

    @property
    def github_url(self) -> str:
        return f"https://github.com/{self.github_repo}"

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


# Verified live GitHub snapshot: 16 celebrity/legend persona agents + 15 flagship AI agents.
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
            "and f/prompts.chat persona prompts."
        ),
        github_repo="kisszpy/Einstein",
        secondary_repos=("f/prompts.chat",),
        stars=12,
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
            "and bottom-up mental models via AskRoundtable/expert-skills."
        ),
        github_repo="AskRoundtable/expert-skills",
        stars=480,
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
            "Ruthless bottleneck deletion, physics-limit cost analysis, and aggressive "
            "execution cadence modeled via amirsohail100/PersonaChat-VIP-Studio."
        ),
        github_repo="amirsohail100/PersonaChat-VIP-Studio",
        stars=18,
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
            "High-leverage negotiation, tariff/policy impact simulation, and media framing "
            "persona powered by righteousrenegade/PolicyPulseAI."
        ),
        github_repo="righteousrenegade/PolicyPulseAI",
        stars=24,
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
            "Obsessive product taste, saying no to 1,000 features, and intersection of "
            "technology and liberal arts via shubh24/elevator."
        ),
        github_repo="shubh24/elevator",
        stars=35,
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
            "Durable economic moats, margin of safety, and capital allocation discipline "
            "from virattt/ai-hedge-fund multi-legend investor agent."
        ),
        github_repo="virattt/ai-hedge-fund",
        stars=65_273,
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
            "Inversion thinking, multidisciplinary mental models, and incentive-caused "
            "bias audits via virattt/ai-hedge-fund and AskRoundtable/expert-skills."
        ),
        github_repo="virattt/ai-hedge-fund",
        secondary_repos=("AskRoundtable/expert-skills",),
        stars=65_273,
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
            "Make something people want, do things that don't scale, and sharp essay-level "
            "founder feedback via PocketFlow-Tutorial-AI-Paul-Graham & nozomio-labs/paulgraham-ai."
        ),
        github_repo="The-Pocket/PocketFlow-Tutorial-AI-Paul-Graham",
        secondary_repos=("nozomio-labs/paulgraham-ai",),
        stars=210,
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
            "Permissionless leverage via code and media, specific knowledge compounding, "
            "and clear decision heuristics via AskRoundtable/expert-skills."
        ),
        github_repo="AskRoundtable/expert-skills",
        stars=480,
        tags=("titan", "leverage", "angel", "philosophy", "wealth", "纳瓦尔"),
    ),
    GitHubAgentSpec(
        id="andrej-karpathy",
        name="Andrej Karpathy",
        short="Karpathy",
        category="titan",
        role="AI Researcher & Educator · LLM Systems Craftsman",
        org="Eureka Labs · Ex-OpenAI / Tesla",
        domain="karpathy.ai",
        bio=(
            "From-scratch neural net intuition, LLM training dynamics, and autonomous "
            "single-GPU research loops powered by karpathy/autoresearch."
        ),
        github_repo="karpathy/autoresearch",
        stars=102_919,
        tags=("titan", "llm", "deep-learning", "research", "systems", "karpathy", "卡帕西"),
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
            "Turnkey roster of specialized engineering, design, marketing, and product "
            "AI agent personas ready to collaborate in structured workflows."
        ),
        github_repo="msitarzewski/agency-agents",
        stars=177_951,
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
        tags=("github_agent", "deep-research", "langchain", "synthesis", "literature"),
    ),
)

_LIVE_STARS_LOCK = threading.Lock()
_LIVE_STARS_CACHE: dict[str, int] = {}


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
        "role": spec.role,
        "org": spec.org,
        "domain": spec.domain,
        "bio": spec.bio,
        "avatar_url": spec.resolved_avatar_url(),
        "github_repo": spec.github_repo,
        "github_url": spec.github_url,
        "stars": stars,
        "stars_display": format_stars(stars),
        "tags": list(spec.tags),
    }
    if spec.secondary_repos:
        out["secondary_repos"] = list(spec.secondary_repos)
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
        str(agent.get("role", "")),
        str(agent.get("org", "")),
        str(agent.get("domain", "")),
        str(agent.get("bio", "")),
        str(agent.get("github_repo", "")),
        " ".join(str(t) for t in agent.get("tags", [])),
        " ".join(str(r) for r in agent.get("secondary_repos", [])),
    ]
    haystack = " ".join(parts).lower()
    return all(term in haystack for term in terms)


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
    """Return verified GitHub celebrity persona agents and flagship open-source AI agents."""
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
