"""People discovery & explainable multi-dimensional evidence scoring engine.

Loads the real founder/operator corpus from ``LOKA_CORPUS_DIR`` (defaulting to
``/Users/apple/.gemini/antigravity/scratch/lokachat-twin-demo``) via
``directory.json`` and ``profiles.json`` (plus optional
``scout-exchange-sources.json``), and embeds 29 curated high-signal founders
as an always-available fallback so any environment has complete data.
"""

from __future__ import annotations

import html
import json
import os
import re
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote_plus, unquote, urlparse

import httpx
from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field

from .llm_gateway import call_live_llm_sync, resolve_llm_from_headers

router = APIRouter(prefix="/api/v1/people", tags=["people"])

DEFAULT_CORPUS_DIR = Path("/Users/apple/.gemini/antigravity/scratch/lokachat-twin-demo")
BUNDLED_PEOPLE_INDEX = Path(__file__).resolve().parent.parent / "data" / "people-index.json"

STOP_WORDS: frozenset[str] = frozenset(
    (
        "i a an is are was were be been being can could do does did who whom whose "
        "the to for of my our we me us with has have had need want someone somebody "
        "anyone person people find looking search meet reach contact talk speak ask "
        "help should would will from and or in on at by as into about over under "
        "through that this these those their them they your you it its right good "
        "best great please give show list get make build like similar also more very "
        "much really just only"
    ).split()
)

CONCEPT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "ai": (
        "ai", "llm", "llms", "agent", "agents", "agentic", "model", "models", "ml",
        "rag", "inference", "copilot", "mcp", "eval", "evals", "multimodal", "gpu",
        "人工智能", "大模型", "智能体",
    ),
    "infra": (
        "infra", "infrastructure", "platform", "gateway", "observability", "memory",
        "hypervisor", "kernel", "distributed", "pipeline", "cloud", "devtools", "sdk",
        "api", "typescript", "python", "open-source", "opensource", "基础设施", "开源", "开发者",
    ),
    "voice": (
        "voice", "speech", "audio", "phone", "call", "calls", "lipsync", "dubbing",
        "telephony", "receptionist", "video", "语音", "电话", "视频", "音视频",
    ),
    "security": (
        "security", "cyber", "threat", "fraud", "risk", "cryptography", "pam", "sase",
        "compliance", "detection", "alerts", "安全", "风控", "加密",
    ),
    "exchange": (
        "exchange", "marketplace", "liquidity", "cashflow", "receivables", "fintech",
        "defi", "crypto", "payments", "credit", "financing", "trading", "hedge",
        "交易所", "市场", "现金流", "金融", "支付", "加密",
    ),
    "enterprise": (
        "enterprise", "saas", "b2b", "workflow", "automation", "sales", "renewal",
        "contracts", "logistics", "freight", "supply", "commerce", "hr", "talent",
        "企业", "自动化", "增长", "供应链", "商业",
    ),
    "research": (
        "research", "researcher", "phd", "mit", "stanford", "cambridge", "oxford",
        "cmu", "lab", "science", "simulation", "paper", "astrophysics", "研究", "学术", "论文",
    ),
    "founder": (
        "founder", "cofounder", "co-founder", "ceo", "cto", "cpo", "startup", "yc",
        "entrepreneur", "operator", "创始人", "联合创始人", "创业",
    ),
}

HANDS_ON_ROLE_RE = re.compile(
    r"\b(?:co-?founder|founder|ceo|cto|cpo|general partner|"
    r"managing partner|head of|principal|partner)\b",
    re.IGNORECASE,
)
ACTION_VERB_RE = re.compile(
    r"\b(?:co-?founded|founded|built|led|created|launched|"
    r"scaled|shipped|engineered|drove|grew|acquired|sold)\b",
    re.IGNORECASE,
)
OUTCOME_SIGNAL_RE = re.compile(
    r"(?:\$[\d,.]+[kmb]?|\b\d{2,}[+%kmb]?\b|\b\d+,\d+\b|"
    r"\b(?:yc|y combinator|acquired|acquisition|exit|unicorn|"
    r"amazon|microsoft|google|meta|tesla|palantir|netflix|netlify|"
    r"stripe|snowflake|mit|stanford|harvard|cambridge|"
    r"oxford|cmu|waterloo|a16z|enterprise|open-?source)\b)",
    re.IGNORECASE,
)
TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+.#-]{1,}")
CJK_CHUNK_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


# 29 curated high-signal founders (always-available fallback corpus)
FALLBACK_PEOPLE_DATA: tuple[dict[str, str], ...] = (
    {
        "key": "anchorhead.ai|Perbhat Kumar",
        "name": "Perbhat Kumar",
        "role": "Founder/CEO",
        "org": "Anchorhead",
        "domain": "anchorhead.ai",
        "category": "Agent infrastructure",
        "avatar_url": "/portraits/b6f7f0ca3eac76ce.jpg",
        "bio": (
            "CEO at Anchorhead. Prev engineer at Amazon and Microsoft. Worked on a home "
            "launcher redesign for Kindle Fire, and built enterprise-scale RAG agents at "
            "Microsoft Copilot Studio."
        ),
        "company_description": (
            "We have domain experts build real-world, custom evals for product teams so you "
            "can assess capabilities, find edge cases, and prove value to customers."
        ),
        "linkedin_url": "https://www.linkedin.com/in/perbhat",
        "twitter_url": "https://www.x.com/perbhatk",
        "url": "https://www.anchorhead.ai",
        "location": "San Francisco",
    },
    {
        "key": "talkingcomputers.ai|Parsa Bahraminejad",
        "name": "Parsa Bahraminejad",
        "role": "Founder/CTO",
        "org": "Talking Computers",
        "domain": "talkingcomputers.ai",
        "category": "AI agents",
        "avatar_url": "/portraits/06717efa6de90a3d.jpg",
        "bio": "Making computers talk. Previously CS & CO @ UWaterloo, Eng @ TextQL.",
        "company_description": "Interaction models for voice agents.",
        "linkedin_url": "https://www.linkedin.com/in/parsa-bahrami/",
        "twitter_url": "https://x.com/prsabahrami",
        "url": "https://talkingcomputers.ai",
        "location": "San Francisco",
    },
    {
        "key": "nestorup.com|Bogdan Apostol",
        "name": "Bogdan Apostol",
        "role": "Founder/CEO",
        "org": "Nestor",
        "domain": "nestorup.com",
        "category": "AI agents",
        "avatar_url": "/portraits/dfb96035e277137c.jpg",
        "bio": (
            "CEO and co-founder of Nestor, the People Intelligence Platform that helps "
            "hybrid organizations develop and retain talent. Previously co-founded "
            "Marionette Studio and holds a Ph.D. in computer science."
        ),
        "company_description": (
            "Agentic HR platform that couples skills management, a talent marketplace and "
            "AI agents to map skills, identify gaps and connect employees with learning."
        ),
        "linkedin_url": "https://ro.linkedin.com/in/bogdanapostol86",
        "twitter_url": "https://twitter.com/bogapostol",
        "url": "https://nestorup.com/",
        "location": "",
    },
    {
        "key": "withedge.com|Evan Zimmerman",
        "name": "Evan Zimmerman",
        "role": "Founder",
        "org": "Edge",
        "domain": "withedge.com",
        "category": "AI products",
        "avatar_url": "/portraits/dc1b582ec2f45670.jpg",
        "bio": (
            "Co-Founder of Edge, the ultimate IP assistant. Holds a JD from UC Berkeley Law "
            "School with a specialization in intellectual property and patent workflows."
        ),
        "company_description": (
            "Transform your patent and trademark workflow with cutting-edge AI technology "
            "built for IP professionals."
        ),
        "linkedin_url": "https://linkedin.com/in/ejz",
        "twitter_url": "https://twitter.com/ejzim",
        "url": "https://www.withedge.com/",
        "location": "",
    },
    {
        "key": "getbluma.com|Alisa Wu",
        "name": "Alisa Wu",
        "role": "Founder/CEO",
        "org": "Bluma",
        "domain": "getbluma.com",
        "category": "AI products",
        "avatar_url": "/portraits/4194d09af9ae0e0d.jpg",
        "bio": (
            "Co-founder of Bluma. Featured on NYT and San Francisco Chronicle. Prev "
            "UWaterloo Engineering & self-driving SWE at Zoox (Amazon)."
        ),
        "company_description": (
            "Create short-form video ads, UGC, and social content with AI. Clone "
            "references, customize reusable templates, and ship more creative variants."
        ),
        "linkedin_url": "https://www.linkedin.com/in/wu-alisa/",
        "twitter_url": "https://x.com/_alisawu/",
        "url": "https://www.getbluma.com/",
        "location": "",
    },
    {
        "key": "laminalabs.ai|Sudip Rokaya",
        "name": "Sudip Rokaya",
        "role": "Founder/CEO",
        "org": "Lamina Labs",
        "domain": "laminalabs.ai",
        "category": "AI products",
        "avatar_url": "/portraits/b1e5dd122004e9e3.jpg",
        "bio": (
            "Co-founder of Lamina Labs, building the video infrastructure for LLMs. Studied "
            "CS and Math at MIT and did ML research at MIT's McGovern Institute."
        ),
        "company_description": (
            "Turn any PDF, slide deck, doc, or prompt into a narrated 1080p visual "
            "explainer video in about 40 seconds."
        ),
        "linkedin_url": "https://www.linkedin.com/in/sudip-rokaya-675604279/",
        "twitter_url": "https://x.com/sudiprokaya",
        "url": "https://www.laminalabs.ai/",
        "location": "",
    },
    {
        "key": "turingcollege.com|Benas Sidlauskas",
        "name": "Benas Sidlauskas",
        "role": "Founder",
        "org": "Turing College",
        "domain": "turingcollege.com",
        "category": "AI products",
        "avatar_url": "/portraits/f663b3764c250e9c.jpg",
        "bio": (
            "Created a leading global tech network at 19 and co-founded Turing College to "
            "scale peer-led AI, programming, and data engineering education."
        ),
        "company_description": (
            "Online courses designed for busy professionals learning in-demand skills in "
            "AI, programming and data."
        ),
        "linkedin_url": "https://www.linkedin.com/in/turingalan/",
        "twitter_url": "https://twitter.com/Benas04457798",
        "url": "https://www.turingcollege.com/",
        "location": "",
    },
    {
        "key": "outset.ai|Aaron Cannon",
        "name": "Aaron Cannon",
        "role": "Founder/CEO",
        "org": "Outset",
        "domain": "outset.ai",
        "category": "AI products",
        "avatar_url": "/portraits/0ebd0b6356d89a1b.jpg",
        "bio": (
            "Co-founder and CEO of Outset. Previously head of product at Untapped and "
            "Triplebyte, with senior product roles at Tesla, Pebble, and Monitor Deloitte."
        ),
        "company_description": (
            "AI-moderated interviews and digital-twin simulations in one customer insights "
            "engine."
        ),
        "linkedin_url": "https://www.linkedin.com/in/a-a-ron-cannon/",
        "twitter_url": "https://twitter.com/AaronLCannon",
        "url": "https://outset.ai/",
        "location": "",
    },
    {
        "key": "egoai.com|Vishnu Hari",
        "name": "Vishnu Hari",
        "role": "Founder",
        "org": "ego",
        "domain": "egoai.com",
        "category": "AI agents",
        "avatar_url": "/portraits/85f3617361da758f.jpg",
        "bio": (
            "Previously AI applied research @ Meta & product @ Horizon, Meta Reality Labs; "
            "astrophysics @ UToronto. Building specialized personal AI agents."
        ),
        "company_description": (
            "Applied AI research lab building specialized personal AI with personality, "
            "blurring the line between AI agents and humans."
        ),
        "linkedin_url": "https://linkedin.com/in/astrophysicist",
        "twitter_url": "https://twitter.com/404vish",
        "url": "https://www.egoai.com/",
        "location": "",
    },
    {
        "key": "sync.so|Rudrabha Mukhopadhyay",
        "name": "Rudrabha Mukhopadhyay",
        "role": "Founder/CTO",
        "org": "sync.",
        "domain": "sync.so",
        "category": "AI products",
        "avatar_url": "/portraits/0d18102dfb63137b.jpg",
        "bio": (
            "Co-founder and CTO of Sync Labs, building audio-visual models to understand, "
            "modify, and synthesize humans in video. Primary author of Wav2Lip."
        ),
        "company_description": (
            "AI video lipsync and visual dubbing platform for films, ads, and content via "
            "API or web studio."
        ),
        "linkedin_url": "https://linkedin.com/in/rudrabha",
        "twitter_url": "https://twitter.com/RudrabhaM",
        "url": "https://sync.so/",
        "location": "",
    },
    {
        "key": "hera.video|Chia-Lun Wu",
        "name": "Chia-Lun Wu",
        "role": "Founder/CTO",
        "org": "Hera",
        "domain": "hera.video",
        "category": "AI agents",
        "avatar_url": "/portraits/9aa0ce982f382881.jpg",
        "bio": (
            "Building Hera, an AI motion designer. First engineer at Flagright (YC W22) "
            "where he built and led core infrastructure; early engineer at Vyond."
        ),
        "company_description": (
            "Generate images, design, and create editable AI motion graphics on one canvas "
            "while directing multiple AI agents."
        ),
        "linkedin_url": "https://www.linkedin.com/in/chialunwu/",
        "twitter_url": "https://x.com/leowuhera",
        "url": "https://hera.video/",
        "location": "",
    },
    {
        "key": "burthq.com|Bobby Zhong",
        "name": "Bobby Zhong",
        "role": "Founder/CEO",
        "org": "Burt",
        "domain": "burthq.com",
        "category": "AI products",
        "avatar_url": "/portraits/d7016654af9ea79c.jpg",
        "bio": (
            "Co-Founder & CEO at Burt. Second engineer at Pirros (YC W23) and built coding "
            "agents and LLM systems at Replo (YC S21). Grew up in a logistics family."
        ),
        "company_description": (
            "AI coworkers for freight brokers and carriers handling quoting, dispatch, "
            "tracking, and paperwork."
        ),
        "linkedin_url": "https://linkedin.com/in/bobby-zhong",
        "twitter_url": "https://x.com/bobbyzhong333",
        "url": "https://www.burthq.com/",
        "location": "",
    },
    {
        "key": "rightnowai.co|Jaber Jaber",
        "name": "Jaber Jaber",
        "role": "Founder",
        "org": "RightNow",
        "domain": "rightnowai.co",
        "category": "AI products",
        "avatar_url": "/portraits/9de3559e6da8a506.jpg",
        "bio": (
            "Technical Co-founder at RightNow (YC F26), optimizing open-weight models down "
            "to the GPU kernel."
        ),
        "company_description": (
            "Bring any Hugging Face model; RightNow AI tunes it down to the GPU kernel and "
            "hosts it on private infrastructure with zero data retention."
        ),
        "linkedin_url": "https://www.linkedin.com/in/jaber-jaber-b65246234",
        "twitter_url": "https://x.com/Akashi203",
        "url": "https://www.rightnowai.co/",
        "location": "",
    },
    {
        "key": "vorelios.com|Krish Kapadia",
        "name": "Krish Kapadia",
        "role": "Founder/CTO",
        "org": "Vorelios",
        "domain": "vorelios.com",
        "category": "AI products",
        "avatar_url": "/portraits/fa6b5d6f43ba9173.jpg",
        "bio": "Founder & CTO of Vorelios. Previously AI & cyber-physical systems research @ UF.",
        "company_description": (
            "Research lab building AI that understands the physical world and engineers "
            "physical systems end-to-end."
        ),
        "linkedin_url": "https://www.linkedin.com/in/krish-r-kapadia/",
        "twitter_url": "https://x.com/krishkapadia",
        "url": "https://vorelios.com/",
        "location": "",
    },
    {
        "key": "overwatchdata.ai|Arjun Bisen",
        "name": "Arjun Bisen",
        "role": "Founder",
        "org": "Overwatch",
        "domain": "overwatchdata.ai",
        "category": "AI products",
        "avatar_url": "/portraits/34cdaa3ee861d6f3.jpg",
        "bio": (
            "Former Australian diplomat analyzing geopolitical and cyber risk across APAC "
            "and authoring cyber engagement strategy. Built AI-native threat intelligence."
        ),
        "company_description": (
            "AI-native threat intelligence and risk operations for fraud, cyber and "
            "merchant risk teams."
        ),
        "linkedin_url": "https://www.linkedin.com/in/arjun-bisen/",
        "twitter_url": "https://twitter.com/ArjunBisen1",
        "url": "https://www.overwatchdata.ai/",
        "location": "",
    },
    {
        "key": "nanocorp.so|Pierre-Louis Biojout",
        "name": "Pierre-Louis Biojout",
        "role": "Founder/CTO",
        "org": "NanoCorp",
        "domain": "nanocorp.so",
        "category": "AI agents",
        "avatar_url": "/portraits/6e5b28fd8ad2d051.jpg",
        "bio": "CTO @ NanoCorp & phospho. Applied Maths and CS @ École Polytechnique.",
        "company_description": (
            "Build and launch autonomous AI businesses where AI agents run scheduled "
            "workflows and report back."
        ),
        "linkedin_url": "https://linkedin.com/in/pierre-louis-biojout-9509741aa",
        "twitter_url": "https://twitter.com/PLBiojout",
        "url": "https://www.nanocorp.so/",
        "location": "",
    },
    {
        "key": "withkairos.co|Shivum Pandove",
        "name": "Shivum Pandove",
        "role": "Founder",
        "org": "Kairos",
        "domain": "withkairos.co",
        "category": "AI products",
        "avatar_url": "/portraits/668eb07aea5f1899.jpg",
        "bio": (
            "Founder at Kairos. Prev ML/CS at Carnegie Mellon; scaled 3+ startups as SWE/PM "
            "from 0 to 1 and conducted deep learning research across comp bio labs."
        ),
        "company_description": "The AI deployment layer for critical industries.",
        "linkedin_url": "https://www.linkedin.com/in/shivump1/",
        "twitter_url": "https://x.com/shivump101",
        "url": "https://withkairos.co/",
        "location": "",
    },
    {
        "key": "chasi.ai|Sarman Aulakh",
        "name": "Sarman Aulakh",
        "role": "Founder/CTO",
        "org": "Chasi",
        "domain": "chasi.ai",
        "category": "AI products",
        "avatar_url": "/portraits/0d5d1e88225b5a25.jpg",
        "bio": (
            "CTO at Chasi. CS @ Waterloo. 2x founding engineer; previously built internal "
            "supply chain orchestration software at Tesla."
        ),
        "company_description": "AI for Industrial Commerce and supply-chain operations.",
        "linkedin_url": "https://www.linkedin.com/in/sarmanaulakh/",
        "twitter_url": "https://x.com/sarmanaulakh",
        "url": "https://chasi.ai/",
        "location": "",
    },
    {
        "key": "agnost.ai|Parth Ajmera",
        "name": "Parth Ajmera",
        "role": "Founder/CTO",
        "org": "Agnost AI",
        "domain": "agnost.ai",
        "category": "AI agents",
        "avatar_url": "/portraits/4a5e8cbc3e190bdc.jpg",
        "bio": (
            "Co-Founder/CTO at Agnost AI. IIT Madras CS; previously led graphics "
            "engineering at Infurnia and built terabyte-scale data pipelines at Microsoft."
        ),
        "company_description": (
            "AI agent monitoring and LLM observability for production agents; finds silent "
            "failures in real conversations and opens tested fixes as PRs."
        ),
        "linkedin_url": "https://www.linkedin.com/in/parthajmera/",
        "twitter_url": "https://x.com/prrthh132",
        "url": "https://agnost.ai/",
        "location": "",
    },
    {
        "key": "realpact.ai|Ranvir Deshmukh",
        "name": "Ranvir Deshmukh",
        "role": "Founder/CEO",
        "org": "RealPact",
        "domain": "realpact.ai",
        "category": "AI products",
        "avatar_url": "/portraits/1a97761ae76f3420.jpg",
        "bio": (
            "Previously built CourseMe, Dartmouth's AI course advisor used by 90% of "
            "students (4,000+ MAU, 1M+ page hits), acquired."
        ),
        "company_description": (
            "Automate real estate contracts with AI, pull MLS data, fill contracts, and "
            "close deals in minutes."
        ),
        "linkedin_url": "https://www.linkedin.com/in/ranvir-deshmukh-209706199/",
        "twitter_url": "https://x.com/ranvirdeshmukh_",
        "url": "https://realpact.ai/",
        "location": "",
    },
    {
        "key": "adenhq.com|Vincent Jiang",
        "name": "Vincent Jiang",
        "role": "Founder",
        "org": "Aden",
        "domain": "adenhq.com",
        "category": "AI agents",
        "avatar_url": "/portraits/2d6beb8562073add.jpg",
        "bio": (
            "Building a multi-agent harness with vertical hardware to execute complex "
            "business processes at scale. 3rd startup; prev BrainCo & Quantopian; 1 exit."
        ),
        "company_description": (
            "Infrastructure including harness, hypervisor, persistent memory, and secure "
            "VDIs engineered for autonomous digital labor."
        ),
        "linkedin_url": "https://www.linkedin.com/in/vincentjiangx/",
        "twitter_url": "https://x.com/vincentjiang777",
        "url": "https://adenhq.com/",
        "location": "San Francisco",
    },
    {
        "key": "berryai.com|Ann Chan",
        "name": "Ann Chan",
        "role": "Founder",
        "org": "Berry",
        "domain": "berryai.com",
        "category": "AI agents",
        "avatar_url": "/portraits/20f2028a87b3b168.jpg",
        "bio": (
            "Co-founder & CPO of Berry. Previously drove Facebook user growth and was one "
            "of the first PMs helping launch Meta's smart AR glasses."
        ),
        "company_description": (
            "AI renewal agent managing long-tail SaaS accounts: outreach, renewal "
            "negotiation, and contract logistics."
        ),
        "linkedin_url": "https://www.linkedin.com/in/annchanyt",
        "twitter_url": "https://twitter.com/annchanyt",
        "url": "https://berryai.com/",
        "location": "San Francisco",
    },
    {
        "key": "cotool.ai|Max Pollard",
        "name": "Max Pollard",
        "role": "Founder/CEO",
        "org": "Cotool",
        "domain": "cotool.ai",
        "category": "AI agents",
        "avatar_url": "/portraits/8e40d4b5d5fd0374.jpg",
        "bio": (
            "Building AI agents and infrastructure to help security teams detect threats, "
            "investigate alerts, and respond. Co-founder and CEO of Cotool."
        ),
        "company_description": (
            "Security operations optimized for agents: stores logs, runs Python detections, "
            "and investigates every alert."
        ),
        "linkedin_url": "https://www.linkedin.com/in/mmpollard/",
        "twitter_url": "https://x.com/maxpollard415",
        "url": "https://www.cotool.ai/",
        "location": "San Francisco",
    },
    {
        "key": "formal.ai|Mokhtar Bacha",
        "name": "Mokhtar Bacha",
        "role": "Founder",
        "org": "Formal",
        "domain": "formal.ai",
        "category": "AI agents",
        "avatar_url": "/portraits/f3178889700b2e6b.jpg",
        "bio": (
            "Youngest employee at ConsenSys at 17, hired by Ethereum co-founder Joseph "
            "Lubin. Expert in cryptography, consensus algorithms, and distributed systems."
        ),
        "company_description": (
            "Control every packet your AI agents send. Unifies PAM, SASE, LLM gateway, and "
            "MCP gateway into one stack enforcing least privilege inline."
        ),
        "linkedin_url": "https://www.linkedin.com/in/ahmb84",
        "twitter_url": "https://x.com/AHMB84",
        "url": "https://www.formal.ai/",
        "location": "San Francisco",
    },
    {
        "key": "askjo.ai|Pradeep Elankumaran",
        "name": "Pradeep Elankumaran",
        "role": "Founder/CEO",
        "org": "jo",
        "domain": "askjo.ai",
        "category": "AI agents",
        "avatar_url": "/portraits/f5b969127635f0e8.jpg",
        "bio": (
            "Serial consumer founder. Co-founded jo (YC W24), Farmstead (YC S16), and "
            "Kicksend (YC S11)."
        ),
        "company_description": (
            "Untangle life, family & work with jo as your private personal AI agent."
        ),
        "linkedin_url": "https://linkedin.com/in/pradeepelankumaran",
        "twitter_url": "https://www.twitter.com/pradeep24",
        "url": "https://askjo.ai/",
        "location": "San Francisco",
    },
    {
        "key": "mastra.ai|Abhi Aiyer",
        "name": "Abhi Aiyer",
        "role": "Founder/CTO",
        "org": "Mastra",
        "domain": "mastra.ai",
        "category": "AI agents",
        "avatar_url": "/portraits/ec3ab151c17ae7af.jpg",
        "bio": (
            "Founder/CTO of Mastra. Principal eng & lead of >100 person eng org at Netlify. "
            "Built Gatsby Cloud infra running tens of thousands of build nodes."
        ),
        "company_description": (
            "Ship AI agents that reason, remember, and act in TypeScript with memory, "
            "tools, MCP, and observability."
        ),
        "linkedin_url": "https://www.linkedin.com/in/abhi-aiyer-aa41bb42/",
        "twitter_url": "https://x.com/abhiaiyer",
        "url": "https://mastra.ai/",
        "location": "San Francisco",
    },
    {
        "key": "payna.com|Aaron Chen",
        "name": "Aaron Chen",
        "role": "Founder/CEO",
        "org": "Payna",
        "domain": "payna.com",
        "category": "AI products",
        "avatar_url": "/portraits/3889ffc5c9c1c135.jpg",
        "bio": (
            "Product engineer at an a16z-backed DeFi startup scaling crypto products; "
            "ETHGlobal New York and ETHGlobal Delhi winner."
        ),
        "company_description": (
            "Automates mortgage (NMLS) and insurance (NIPR) licensing from applications "
            "through renewals across all 50 states."
        ),
        "linkedin_url": "https://www.linkedin.com/in/aaron-c2024/",
        "twitter_url": "https://x.com/boewu_",
        "url": "https://payna.com/",
        "location": "San Francisco",
    },
    {
        "key": "runlocal.ai|Ivan Chan",
        "name": "Ivan Chan",
        "role": "Founder/CTO",
        "org": "RunLocal AI",
        "domain": "runlocal.ai",
        "category": "AI agents",
        "avatar_url": "/portraits/14e45745bed1e0d2.jpg",
        "bio": (
            "CTO of Neuralize / RunLocal AI. Previously software engineer at Marshall Wace "
            "(Europe's largest hedge fund) building internal AI platforms and low-latency "
            "streaming systems."
        ),
        "company_description": (
            "Agentic tooling that understands target compute and delivers peak performance "
            "for local and edge AI workloads."
        ),
        "linkedin_url": "https://www.linkedin.com/in/ivan-chan-959610b7/",
        "twitter_url": "https://x.com/ivanchanavinah",
        "url": "https://www.runlocal.ai/",
        "location": "London, United Kingdom",
    },
    {
        "key": "tilo.so|Xaver Emmerling",
        "name": "Xaver Emmerling",
        "role": "Founder/CEO",
        "org": "Tilo",
        "domain": "tilo.so",
        "category": "AI agents",
        "avatar_url": "/portraits/9efb0d6f102a2e36.jpg",
        "bio": (
            "Founder/CEO at Tilo (YC F26). Building an AI-native OS for the future. Studied "
            "computer science through TUM's early admission program at 15."
        ),
        "company_description": (
            "AI-native operating system where AI agents and people share one computer and "
            "work in live apps through typed actions."
        ),
        "linkedin_url": "https://www.linkedin.com/in/xaver-emmerling-915228278/",
        "twitter_url": "https://x.com/XaEmmerling",
        "url": "https://tilo.so/",
        "location": "San Francisco",
    },
)


@dataclass(frozen=True)
class PersonRecord:
    """Normalized candidate record in the people corpus."""

    key: str
    name: str
    role: str
    org: str
    avatar_url: str
    bio: str
    tags: tuple[str, ...]
    domain: str = ""
    category: str = ""
    company_description: str = ""
    url: str = ""
    linkedin_url: str = ""
    twitter_url: str = ""
    location: str = ""
    source_count: int = 1
    search_blob: str = ""
    token_set: frozenset[str] = frozenset()

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "role": self.role,
            "org": self.org,
            "avatar_url": self.avatar_url,
            "bio": self.bio,
            "tags": list(self.tags),
            "domain": self.domain,
            "url": self.url,
            "linkedin_url": self.linkedin_url,
            "twitter_url": self.twitter_url,
            "location": self.location,
        }


def _tokenize(text: str) -> list[str]:
    lower = text.lower()
    raw_en = TOKEN_RE.findall(lower)
    tokens: list[str] = []
    seen: set[str] = set()
    for tok in raw_en:
        clean = tok.strip(".-+#")
        if len(clean) < 2 or clean in STOP_WORDS:
            continue
        if clean not in seen:
            seen.add(clean)
            tokens.append(clean)
    for concept, words in CONCEPT_SYNONYMS.items():
        for w in words:
            if any("\u4e00" <= ch <= "\u9fff" for ch in w) and w in lower:
                if concept not in seen:
                    seen.add(concept)
                    tokens.append(concept)
                break
    for chunk in CJK_CHUNK_RE.findall(text):
        if chunk not in seen:
            seen.add(chunk)
            tokens.append(chunk)
    return tokens


def _expand_concepts(tokens: list[str]) -> tuple[set[str], set[str]]:
    concepts: set[str] = set()
    expanded: set[str] = set(tokens)
    for tok in tokens:
        for concept, words in CONCEPT_SYNONYMS.items():
            if tok == concept or tok in words:
                concepts.add(concept)
                for w in words[:8]:
                    if not any("\u4e00" <= ch <= "\u9fff" for ch in w):
                        expanded.add(w)
    return concepts, expanded


def _derive_tags(
    category: str,
    role: str,
    bio: str,
    company_desc: str,
    location: str,
) -> tuple[str, ...]:
    tags: list[str] = []
    if category:
        tags.append(category)
    blob = f"{role} {bio} {company_desc}".lower()
    keyword_tags = (
        ("AI Agents", ("agent", "agentic", "multi-agent")),
        ("Voice AI", ("voice", "speech", "audio", "phone", "lipsync")),
        ("LLM Infra", ("infra", "gpu", "kernel", "observability", "eval", "gateway", "mcp")),
        ("Security", ("security", "cyber", "threat", "fraud", "cryptography")),
        (
            "Fintech & Exchange",
            ("fintech", "defi", "crypto", "exchange", "marketplace", "cashflow", "payment"),
        ),
        ("Enterprise SaaS", ("enterprise", "saas", "workflow", "automation", "b2b")),
        ("YC Founder", ("yc ", "(yc", "y combinator")),
    )
    for label, triggers in keyword_tags:
        if any(t in blob for t in triggers) and label not in tags:
            tags.append(label)
    if location and location not in tags:
        tags.append(location)
    if not tags:
        tags.append("Founder")
    return tuple(tags[:6])


def _normalize_avatar_url(photo: str) -> str:
    clean = photo.strip()
    if not clean:
        return ""
    if clean.startswith("/portraits/"):
        return clean
    if clean.startswith("portraits/"):
        return f"/{clean}"
    if clean.startswith("http://") or clean.startswith("https://"):
        return clean
    stem = clean[:-4] if clean.endswith(".jpg") else clean
    return f"/portraits/{stem}.jpg"


def _make_record(
    *,
    key: str,
    name: str,
    role: str,
    org: str,
    avatar_url: str,
    bio: str,
    domain: str = "",
    category: str = "",
    company_description: str = "",
    url: str = "",
    linkedin_url: str = "",
    twitter_url: str = "",
    location: str = "",
    extra_sources: int = 0,
) -> PersonRecord:
    clean_bio = " ".join(bio.split())
    clean_desc = " ".join(company_description.split())
    tags = _derive_tags(category, role, clean_bio, clean_desc, location)
    sources = [u for u in (url, linkedin_url, twitter_url) if u]
    source_count = len(set(sources)) + extra_sources + (1 if domain else 0)
    parts = (
        name,
        role,
        org,
        domain,
        category,
        clean_bio,
        clean_desc,
        " ".join(tags),
        location,
    )
    search_blob = " ".join(part for part in parts if part).lower()
    token_set = frozenset(_tokenize(search_blob))
    return PersonRecord(
        key=key,
        name=name,
        role=role or "Founder",
        org=org or domain,
        avatar_url=_normalize_avatar_url(avatar_url),
        bio=clean_bio or clean_desc,
        tags=tags,
        domain=domain,
        category=category,
        company_description=clean_desc,
        url=url,
        linkedin_url=linkedin_url,
        twitter_url=twitter_url,
        location=location,
        source_count=source_count,
        search_blob=search_blob,
        token_set=token_set,
    )


def _build_fallback_records() -> list[PersonRecord]:
    return [
        _make_record(
            key=item["key"],
            name=item["name"],
            role=item["role"],
            org=item["org"],
            avatar_url=item["avatar_url"],
            bio=item["bio"],
            domain=item["domain"],
            category=item["category"],
            company_description=item["company_description"],
            url=item["url"],
            linkedin_url=item["linkedin_url"],
            twitter_url=item["twitter_url"],
            location=item["location"],
        )
        for item in FALLBACK_PEOPLE_DATA
    ]


def _load_people_index_file(index_path: Path) -> list[PersonRecord]:
    """Load portable ``people-index.json`` (list of founder dicts) into ``PersonRecord`` list."""
    if not index_path.is_file():
        return []
    try:
        raw = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []

    rows: list[Any]
    if isinstance(raw, list):
        rows = raw
    elif isinstance(raw, dict) and isinstance(raw.get("people"), list):
        rows = raw["people"]
    else:
        return []

    records: list[PersonRecord] = []
    seen_keys: set[str] = set()
    for item in rows:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        domain = str(item.get("domain") or "").strip().lower()
        key = str(item.get("key") or f"{domain}|{name}").strip()
        if not key or key in seen_keys:
            continue
        org = str(item.get("org") or (domain.split(".")[0].title() if domain else "Independent"))
        records.append(
            _make_record(
                key=key,
                name=name,
                role=str(item.get("role") or "Founder"),
                org=org,
                avatar_url=str(item.get("avatar_url") or ""),
                bio=str(item.get("bio") or item.get("company_description") or ""),
                domain=domain,
                category=str(item.get("category") or ""),
                company_description=str(item.get("company_description") or ""),
                url=str(item.get("url") or (f"https://{domain}" if domain else "")),
                linkedin_url=str(item.get("linkedin_url") or ""),
                twitter_url=str(item.get("twitter_url") or ""),
                location=str(item.get("location") or ""),
            )
        )
        seen_keys.add(key)

    if not records:
        return []

    for fb in _build_fallback_records():
        if fb.key not in seen_keys:
            records.append(fb)
            seen_keys.add(fb.key)

    return records


def _load_corpus_from_dir(corpus_dir: Path) -> list[PersonRecord]:
    directory_path = corpus_dir / "directory.json"
    profiles_path = corpus_dir / "profiles.json"
    exchange_path = corpus_dir / "scout-exchange-sources.json"
    index_path = corpus_dir / "people-index.json"

    if not directory_path.is_file() and not profiles_path.is_file() and index_path.is_file():
        return _load_people_index_file(index_path)

    project_map: dict[str, dict[str, Any]] = {}
    projects_list: list[dict[str, Any]] = []
    if directory_path.is_file():
        try:
            raw_dir = json.loads(directory_path.read_text(encoding="utf-8"))
            if isinstance(raw_dir, dict) and isinstance(raw_dir.get("projects"), list):
                projects_list = [p for p in raw_dir["projects"] if isinstance(p, dict)]
                for proj in projects_list:
                    dom = str(proj.get("domain") or "").strip().lower()
                    if dom:
                        project_map[dom] = proj
        except (OSError, json.JSONDecodeError):
            project_map = {}

    records: list[PersonRecord] = []
    seen_keys: set[str] = set()
    seen_identities: set[str] = set()

    if profiles_path.is_file():
        try:
            raw_profiles = json.loads(profiles_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw_profiles = None
        if isinstance(raw_profiles, dict):
            for compound_key, prof in raw_profiles.items():
                if not isinstance(prof, dict) or not isinstance(compound_key, str):
                    continue
                if "|" in compound_key:
                    dom_raw, name_raw = compound_key.split("|", 1)
                else:
                    dom_raw, name_raw = "", compound_key
                domain = dom_raw.strip().lower()
                name = name_raw.strip()
                if not name:
                    continue
                proj = project_map.get(domain, {})
                org = str(proj.get("name") or domain.split(".")[0].title() or "Independent")
                photo = str(prof.get("photo") or "").strip()
                rec = _make_record(
                    key=compound_key,
                    name=name,
                    role=str(prof.get("title") or "Founder"),
                    org=org,
                    avatar_url=photo,
                    bio=str(prof.get("founder_bio") or proj.get("description") or ""),
                    domain=domain,
                    category=str(proj.get("category") or ""),
                    company_description=str(proj.get("description") or ""),
                    url=str(proj.get("url") or (f"https://{domain}" if domain else "")),
                    linkedin_url=str(prof.get("linkedin_url") or ""),
                    twitter_url=str(prof.get("twitter_url") or ""),
                    location=str(proj.get("location_label") or ""),
                    extra_sources=1 if proj.get("founder_source") else 0,
                )
                records.append(rec)
                seen_keys.add(rec.key)
                seen_identities.add(f"{name.lower()}|{org.lower()}")

    # Also hydrate curated exchange operators if scout-exchange-sources.json is present
    if exchange_path.is_file():
        try:
            raw_ex = json.loads(exchange_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw_ex = None
        if isinstance(raw_ex, list):
            for row in raw_ex:
                if not isinstance(row, dict):
                    continue
                name = str(row.get("name") or "").strip()
                org = str(row.get("org") or "").strip()
                if not name:
                    continue
                ident = f"{name.lower()}|{org.lower()}"
                if ident in seen_identities:
                    continue
                role_val = row.get("role")
                role = (
                    str(role_val[1] if len(role_val) > 1 else role_val[0])
                    if isinstance(role_val, list) and role_val
                    else str(role_val or "Operator")
                )
                why_val = row.get("why")
                bio = (
                    str(why_val[1] if len(why_val) > 1 else why_val[0])
                    if isinstance(why_val, list) and why_val
                    else str(why_val or "")
                )
                topic_val = row.get("topic")
                desc = (
                    str(topic_val[1] if len(topic_val) > 1 else topic_val[0])
                    if isinstance(topic_val, list) and topic_val
                    else str(topic_val or "")
                )
                x_handle = str(row.get("x") or "").strip().lstrip("@")
                raw_refs = row.get("refs")
                refs: list[Any] = raw_refs if isinstance(raw_refs, list) else []
                first_url = ""
                for ref in refs:
                    if isinstance(ref, list) and len(ref) >= 3 and isinstance(ref[2], str):
                        first_url = ref[2]
                        break
                slug = re.sub(r"[^a-z0-9]+", "-", (org or name).lower()).strip("-") or "exchange"
                key = f"{slug}.exchange|{name}"
                if key in seen_keys:
                    continue
                rec = _make_record(
                    key=key,
                    name=name,
                    role=role,
                    org=org or "Exchange",
                    avatar_url="",
                    bio=bio,
                    domain=f"{slug}.exchange",
                    category="Fintech & Exchange",
                    company_description=desc,
                    url=str(row.get("team") or first_url),
                    twitter_url=f"https://x.com/{x_handle}" if x_handle else "",
                    extra_sources=len(refs),
                )
                records.append(rec)
                seen_keys.add(key)
                seen_identities.add(ident)

    # If profiles.json wasn't present but directory.json had founders, hydrate those
    if not records and projects_list:
        for proj in projects_list:
            founder = str(proj.get("founder") or "").strip()
            domain = str(proj.get("domain") or "").strip().lower()
            if not founder or not domain:
                continue
            first_founder = founder.split(",")[0].strip()
            key = f"{domain}|{first_founder}"
            if key in seen_keys:
                continue
            records.append(
                _make_record(
                    key=key,
                    name=first_founder,
                    role="Founder",
                    org=str(proj.get("name") or domain),
                    avatar_url="",
                    bio=str(proj.get("description") or ""),
                    domain=domain,
                    category=str(proj.get("category") or ""),
                    company_description=str(proj.get("description") or ""),
                    url=str(proj.get("url") or f"https://{domain}"),
                    location=str(proj.get("location_label") or ""),
                )
            )
            seen_keys.add(key)

    if not records:
        return []

    # Ensure fallback curated founders are always represented if missing
    for fb in _build_fallback_records():
        if fb.key not in seen_keys:
            records.append(fb)
            seen_keys.add(fb.key)

    return records


class PeopleCorpusCache:
    """Thread-safe lazy cache loading founder corpus in portable cloud-ready priority order."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[list[PersonRecord], dict[str, PersonRecord]]] = {}

    def get(self) -> tuple[list[PersonRecord], dict[str, PersonRecord]]:
        env_dir = (os.environ.get("LOKA_CORPUS_DIR") or "").strip()
        bundled_exists = BUNDLED_PEOPLE_INDEX.is_file()
        cache_key = f"env={env_dir}|bundled={BUNDLED_PEOPLE_INDEX}:{bundled_exists}"
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached

            records: list[PersonRecord] = []
            # 1. Explicit LOKA_CORPUS_DIR env var (directory.json + profiles.json OR people-index)
            if env_dir:
                env_path = Path(env_dir)
                if env_path.is_dir():
                    records = _load_corpus_from_dir(env_path)
                elif env_path.is_file():
                    records = _load_people_index_file(env_path)

            # 2. Bundled package data (portable across Docker / cloud containers)
            if not records and bundled_exists:
                records = _load_people_index_file(BUNDLED_PEOPLE_INDEX)

            # 3. Local dev corpus directory fallback (only when present on disk)
            if not records and DEFAULT_CORPUS_DIR.is_dir():
                records = _load_corpus_from_dir(DEFAULT_CORPUS_DIR)

            # 4. Built-in 29 curated founders fallback
            if not records:
                records = _build_fallback_records()

            by_key = {r.key: r for r in records}
            self._cache[cache_key] = (records, by_key)
            return records, by_key


_CORPUS_CACHE = PeopleCorpusCache()


def get_people_corpus() -> tuple[list[PersonRecord], dict[str, PersonRecord]]:
    """Return ``(records, records_by_key)`` for the active corpus directory."""
    return _CORPUS_CACHE.get()


def _clamp(value: float, lo: int = 0, hi: int = 100) -> int:
    return max(lo, min(hi, round(value)))


def score_candidate(
    person: PersonRecord,
    *,
    query: str,
    query_tokens: list[str],
    expanded_tokens: set[str],
    query_concepts: set[str],
    pair_tokens: set[str],
    pair_names: list[str],
) -> dict[str, Any]:
    """Compute explainable 5-dimension evidence score and 10-check breakdown."""
    q_lower = query.strip().lower()
    direct_hits = [
        tok for tok in query_tokens if tok in person.token_set or tok in person.search_blob
    ]
    expanded_hits = [
        tok for tok in expanded_tokens if tok not in direct_hits and tok in person.token_set
    ]
    pair_hits = [tok for tok in pair_tokens if tok in person.token_set] if pair_tokens else []

    exact_name_or_org = bool(
        q_lower
        and (
            q_lower in person.name.lower()
            or q_lower in person.org.lower()
            or q_lower in person.domain.lower()
        )
    )

    # 1. Fit (0..100)
    fit: float
    if not query_tokens and not pair_tokens:
        fit = 68.0 + (8.0 if person.avatar_url else 0.0) + (6.0 if len(person.bio) >= 60 else 0.0)
    else:
        denom = max(1, min(len(query_tokens), 4))
        direct_ratio = min(1.0, len(direct_hits) / denom) if query_tokens else 0.0
        semantic_ratio = min(1.0, len(expanded_hits) / 5.0)
        pair_ratio = min(1.0, len(pair_hits) / 4.0) if pair_tokens else 0.0
        fit = (
            34.0
            + direct_ratio * 42.0
            + semantic_ratio * 16.0
            + pair_ratio * 10.0
            + (14.0 if exact_name_or_org else 0.0)
        )
        # Mild concept boost when person's category/tags match concept cluster
        if query_concepts:
            tag_blob = " ".join(person.tags).lower()
            if any(c in tag_blob for c in query_concepts):
                fit += 6.0
    fit_score = _clamp(fit, 10, 99)

    # 2. Role proof (0..100)
    is_hands_on = bool(HANDS_ON_ROLE_RE.search(person.role))
    action_hits = ACTION_VERB_RE.findall(person.bio)
    role_proof = 48.0
    if is_hands_on:
        role_proof += 24.0
    if action_hits:
        role_proof += min(18.0, len(action_hits) * 6.0)
    if len(person.bio) >= 50:
        role_proof += 8.0
    role_proof_score = _clamp(role_proof, 20, 99)

    # 3. Work proof (0..100)
    outcome_hits = OUTCOME_SIGNAL_RE.findall(f"{person.bio} {person.company_description}")
    work_proof = 44.0
    if person.company_description:
        work_proof += 14.0
    if len(person.company_description) >= 60:
        work_proof += 8.0
    if outcome_hits:
        work_proof += min(28.0, len(outcome_hits) * 8.0)
    if person.domain:
        work_proof += 4.0
    work_proof_score = _clamp(work_proof, 20, 99)

    # 4. Source breadth (0..100)
    source_breadth = 38.0 + min(44.0, person.source_count * 12.0)
    if person.avatar_url:
        source_breadth += 10.0
    if person.location:
        source_breadth += 6.0
    source_breadth_score = _clamp(source_breadth, 20, 99)

    # 5. Contactability (0..100)
    contactability = 36.0
    if person.linkedin_url:
        contactability += 24.0
    if person.twitter_url:
        contactability += 22.0
    if person.url:
        contactability += 14.0
    contactability_score = _clamp(contactability, 20, 99)

    # 10 deterministic verifiable checks
    checks = (
        fit_score >= 55,
        bool(direct_hits or expanded_hits or exact_name_or_org or not query_tokens),
        is_hands_on,
        len(person.bio) >= 30 and bool(action_hits or is_hands_on),
        bool(person.org and person.domain),
        len(person.company_description) >= 20,
        work_proof_score >= 65,
        person.source_count >= 2,
        bool(person.avatar_url),
        bool(person.linkedin_url or person.twitter_url or person.url),
    )
    passed_checks = sum(1 for ok in checks if ok)

    # Weighted overall match_pct
    match_pct = _clamp(
        0.36 * fit_score
        + 0.19 * role_proof_score
        + 0.19 * work_proof_score
        + 0.14 * source_breadth_score
        + 0.12 * contactability_score,
        15,
        99,
    )

    # Explainable reasons
    reasons: list[str] = []
    if exact_name_or_org:
        reasons.append(f"Direct name/organization match with {person.name} ({person.org}).")
    elif direct_hits:
        hits_str = ", ".join(direct_hits[:4])
        reasons.append(
            f"Matched query signals ({hits_str}) across public founder & product records."
        )
    elif expanded_hits:
        sem_str = ", ".join(expanded_hits[:3])
        reasons.append(
            f"Strong semantic overlap ({sem_str}) in {person.category or 'domain'}."
        )
    else:
        reasons.append(f"Adjacent operator profile in {', '.join(person.tags[:2])}.")

    if is_hands_on:
        reasons.append(f"Verified hands-on role ({person.role} at {person.org}).")
    if outcome_hits:
        unique_outcomes = list(dict.fromkeys(h.strip() for h in outcome_hits if h.strip()))[:3]
        reasons.append(f"Concrete work proof & pedigree signals: {', '.join(unique_outcomes)}.")
    if pair_names and pair_hits:
        anchors_str = ", ".join(pair_names[:2])
        pair_str = ", ".join(pair_hits[:3])
        reasons.append(f"Complements paired anchor ({anchors_str}) on {pair_str}.")
    channels = [
        ch
        for ch, present in (
            ("LinkedIn", bool(person.linkedin_url)),
            ("X", bool(person.twitter_url)),
            ("website", bool(person.url)),
        )
        if present
    ]
    if channels:
        reasons.append(f"Corroborated & reachable via {' + '.join(channels)}.")

    out = person.to_public_dict()
    out.update(
        {
            "match_pct": match_pct,
            "passed_checks": passed_checks,
            "total_checks": 10,
            "dimensions": {
                "fit": fit_score,
                "role_proof": role_proof_score,
                "work_proof": work_proof_score,
                "source_breadth": source_breadth_score,
                "contactability": contactability_score,
            },
            "reasons": reasons[:4],
        }
    )
    return out


class PeopleSearchRequest(BaseModel):
    """Search & evidence-scoring request body."""

    query: str = ""
    pair_keys: list[str] | None = None
    limit: int = Field(default=12, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


@router.get("")
def list_people(
    q: str = Query(default="", description="Optional keyword filter"),
    limit: int = Query(default=24, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """Browse or keyword-filter the founder/operator corpus."""
    records, _ = get_people_corpus()
    total_corpus = len(records)
    query_clean = q.strip()

    if not query_clean:
        # Prefer complete profiles with portraits first while remaining deterministic
        ranked = sorted(
            records,
            key=lambda r: (
                0 if r.avatar_url else 1,
                -r.source_count,
                -len(r.bio),
                r.key,
            ),
        )
        sliced = ranked[offset : offset + limit]
        return {
            "total_corpus": total_corpus,
            "count": len(sliced),
            "people": [r.to_public_dict() for r in sliced],
        }

    tokens = _tokenize(query_clean)
    concepts, expanded = _expand_concepts(tokens)
    q_lower = query_clean.lower()

    matched: list[tuple[int, int, str, PersonRecord]] = []
    for rec in records:
        direct = sum(1 for t in tokens if t in rec.token_set or t in rec.search_blob)
        sem = sum(1 for t in expanded if t in rec.token_set)
        substring_bonus = 5 if q_lower in rec.search_blob else 0
        concept_bonus = 2 if any(c in " ".join(rec.tags).lower() for c in concepts) else 0
        score = direct * 10 + sem * 2 + substring_bonus + concept_bonus
        if score > 0:
            matched.append((score, 1 if rec.avatar_url else 0, rec.key, rec))

    matched.sort(key=lambda item: (-item[0], -item[1], item[2]))
    sliced = [item[3] for item in matched[offset : offset + limit]]
    return {
        "total_corpus": total_corpus,
        "count": len(sliced),
        "people": [r.to_public_dict() for r in sliced],
    }


@router.get("/search")
def search_people_get(
    q: str = Query(default="", description="Search query"),
    query: str = Query(default="", description="Alias for q"),
    limit: int = Query(default=12, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """GET wrapper for multi-dimensional explainable people search."""
    return search_people(
        PeopleSearchRequest(
            query=q or query,
            limit=limit,
            offset=offset,
        )
    )


@router.post("/search")
def search_people(req: PeopleSearchRequest) -> dict[str, Any]:
    """Run real-time explainable multi-dimensional evidence scoring over the corpus."""
    records, by_key = get_people_corpus()
    total_corpus = len(records)

    query_clean = req.query.strip()
    tokens = _tokenize(query_clean)
    concepts, expanded = _expand_concepts(tokens)

    pair_key_set: set[str] = set(req.pair_keys or [])
    pair_tokens: set[str] = set()
    pair_names: list[str] = []
    for pk in pair_key_set:
        anchor = by_key.get(pk)
        if anchor is not None:
            pair_names.append(anchor.name)
            pair_tokens.update(list(anchor.token_set)[:12])

    # Pre-filter if query has tokens so scoring stays crisp and fast on 2,181+ records
    pool: list[PersonRecord] = []
    q_lower = query_clean.lower()
    for rec in records:
        if rec.key in pair_key_set and len(records) > len(pair_key_set):
            # Exclude already-paired anchors unless the user explicitly searched their name
            if not (q_lower and q_lower in rec.name.lower()):
                continue
        pool.append(rec)

    scored = [
        score_candidate(
            rec,
            query=query_clean,
            query_tokens=tokens,
            expanded_tokens=expanded,
            query_concepts=concepts,
            pair_tokens=pair_tokens,
            pair_names=pair_names,
        )
        for rec in pool
    ]

    scored.sort(
        key=lambda c: (
            -int(c["match_pct"]),
            -int(c["passed_checks"]),
            -int(c["dimensions"]["fit"]),
            0 if c["avatar_url"] else 1,
            str(c["key"]),
        )
    )

    candidates = scored[req.offset : req.offset + req.limit]
    return {
        "query": query_clean,
        "total_corpus": total_corpus,
        "candidates": candidates,
    }


# ---------------------------------------------------------------------------
# 1000x Boardy Intent Amplifier & Infinite Multi-Platform Live People Hunter
# ---------------------------------------------------------------------------

VALID_HUNT_PLATFORMS: tuple[str, ...] = ("corpus", "x", "linkedin", "reddit", "github")
HUNT_USER_AGENT = "LokaChat-Studio/1.0"
PAGE_ROTATION_QUALIFIERS: tuple[str, ...] = (
    "",
    "founder",
    "investor",
    "builder",
    "CEO",
    "partner",
    "CTO",
    "researcher",
    "operator",
    "engineer",
)
_X_RESERVED_HANDLES: frozenset[str] = frozenset(
    {
        "home",
        "explore",
        "intent",
        "search",
        "share",
        "i",
        "hashtag",
        "status",
        "settings",
        "login",
        "signup",
        "tos",
        "privacy",
        "about",
        "jobs",
        "messages",
        "notifications",
    }
)
_DDG_LINK_RE = re.compile(
    r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
    re.IGNORECASE | re.DOTALL,
)
_DDG_SNIPPET_RE = re.compile(
    r'class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div|span)>',
    re.IGNORECASE | re.DOTALL,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


class AmplifyIntentRequest(BaseModel):
    """Expand a 1-line user intent into a structured 100x Intent Dossier."""

    raw_intent: str = Field(..., min_length=1)
    user_context: str = ""
    twin_name: str = "My Twin"
    deal_goal: str = ""


class PeopleHuntRequest(BaseModel):
    """Infinite multi-platform live people sourcing request."""

    query: str = ""
    platforms: list[str] = Field(
        default_factory=lambda: ["corpus", "x", "linkedin", "reddit", "github"]
    )
    limit: int = Field(default=12, ge=1, le=80)
    page: int = Field(default=1, ge=1, le=50)
    exclude_keys: list[str] = Field(default_factory=list)
    live_web: bool = True
    swarm_mode: str = Field(default="standard")


def _strip_html(raw: str) -> str:
    return " ".join(html.unescape(_HTML_TAG_RE.sub(" ", raw)).split())


def _extract_x_handle(raw_url: str) -> str:
    clean = raw_url.strip()
    if not clean:
        return ""
    m = re.search(
        r"(?:https?://)?(?:www\.)?(?:x\.com|twitter\.com)/@?([A-Za-z0-9_]{1,30})",
        clean,
        re.IGNORECASE,
    )
    if not m:
        return ""
    handle = m.group(1)
    if handle.lower() in _X_RESERVED_HANDLES:
        return ""
    return handle


def _extract_linkedin_slug(raw_url: str) -> str:
    clean = raw_url.strip()
    if not clean:
        return ""
    m = re.search(
        r"(?:https?://)?(?:[a-z]{2,3}\.)?linkedin\.com/in/([A-Za-z0-9_%-]+)",
        clean,
        re.IGNORECASE,
    )
    return m.group(1).strip("/") if m else ""


def _extract_github_login(raw_url: str) -> str:
    clean = raw_url.strip()
    if not clean:
        return ""
    m = re.search(
        r"(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9-]+)(?:$|[/?#])",
        clean,
        re.IGNORECASE,
    )
    return m.group(1) if m else ""


def _extract_reddit_author(raw_url: str) -> str:
    clean = raw_url.strip()
    if not clean:
        return ""
    m = re.search(
        r"(?:https?://)?(?:www\.)?reddit\.com/(?:user|u)/([A-Za-z0-9_-]+)",
        clean,
        re.IGNORECASE,
    )
    return m.group(1) if m else ""


def _extract_clean_domain(raw_url: str) -> str:
    clean = raw_url.strip()
    if not clean:
        return ""
    if not clean.startswith(("http://", "https://")):
        clean = f"https://{clean}"
    try:
        host = (urlparse(clean).hostname or "").lower().strip()
    except ValueError:
        return ""
    if host.startswith("www."):
        host = host[4:]
    return host if "." in host else ""


def _build_single_xray_url(platform: str, query_text: str) -> str:
    q = query_text.strip() or "AI founder"
    if platform == "x":
        return f"https://x.com/search?q={quote_plus(q)}&f=user"
    if platform == "linkedin":
        return f"https://www.linkedin.com/search/results/people/?keywords={quote_plus(q)}"
    if platform == "reddit":
        return f"https://www.reddit.com/search/?q={quote_plus(q)}&sort=relevance&t=year"
    return f"https://github.com/search?q={quote_plus(q)}&type=users"


def _build_xray_urls(platform_queries: dict[str, str]) -> dict[str, str]:
    """Generate real, ready-to-open platform search URLs."""
    return {
        "x": _build_single_xray_url("x", platform_queries.get("x", "")),
        "linkedin": _build_single_xray_url("linkedin", platform_queries.get("linkedin", "")),
        "reddit": _build_single_xray_url("reddit", platform_queries.get("reddit", "")),
        "github": _build_single_xray_url("github", platform_queries.get("github", "") or "AI"),
    }


def _build_swarm_angles(query: str) -> list[dict[str, str]]:
    """Expand 1 raw sourcing intent into 4 distinct multi-angle queries for 10x/100x fan-out."""
    clean = " ".join(query.split()).strip()
    core_2 = _extract_short_search_query(clean, max_terms=2) or "ai"
    core_3 = _extract_short_search_query(clean, max_terms=3) or "ai"
    tokens = _tokenize(clean)
    _, expanded = _expand_concepts(tokens)
    alt_terms = [t for t in sorted(expanded) if t not in tokens and t not in _SHORT_QUERY_FILLER]
    lead_term = core_2.split()[0] if core_2.split() else "ai"
    syn_pair = f"{lead_term} {alt_terms[0]}".strip() if alt_terms else core_2
    syn_phrase = " ".join([lead_term, *alt_terms[:2]]).strip() if alt_terms else core_3

    return [
        {
            "id": "founders",
            "label": "Direct Founders & Decision Makers",
            "x": f"{core_3} founder OR CEO OR CTO",
            "linkedin": f"{core_3} Founder OR CEO OR CTO OR Partner",
            "reddit": f"{core_3} founder OR launching",
            "github": core_2,
        },
        {
            "id": "builders",
            "label": "Active Builders & Technical Operators",
            "x": f"{syn_phrase} building OR shipping OR engineer",
            "linkedin": f"{syn_phrase} Founding Engineer OR CTO OR Head of",
            "reddit": f"{syn_phrase} built OR shipped",
            "github": syn_pair,
        },
        {
            "id": "capital",
            "label": "Capital & Deal Counterparties",
            "x": f"{core_2} investor OR angel OR partner OR SaaS",
            "linkedin": f"{core_2} Partner OR Investor OR VP OR Head of",
            "reddit": f"{core_2} customers OR revenue OR SaaS",
            "github": f"{core_2} platform",
        },
        {
            "id": "opensource",
            "label": "Open-Source & Community Maintainers",
            "x": f"{core_2} open source OR github OR maintainer",
            "linkedin": f"{core_2} Open Source OR Maintainer OR Principal",
            "reddit": f"{core_2} open source OR github",
            "github": core_2,
        },
    ]


def _heuristic_amplify_intent(req: AmplifyIntentRequest) -> dict[str, Any]:
    """Deterministic, honest heuristic Intent Dossier expansion when no LLM is configured."""
    raw = " ".join(req.raw_intent.split()).strip()
    goal = " ".join(req.deal_goal.split()).strip()
    ctx = " ".join(req.user_context.split()).strip()
    tokens = _tokenize(f"{raw} {goal} {ctx}")
    concepts, expanded = _expand_concepts(tokens)

    primary_terms = tokens[:6] if tokens else ["founder", "builder", "ai"]
    extra_terms = [t for t in sorted(expanded) if t not in primary_terms][:4]
    keywords = list(dict.fromkeys([*primary_terms, *extra_terms]))[:8]

    concept_labels: dict[str, str] = {
        "ai": "AI & Agentic Systems",
        "infra": "Infrastructure & Developer Tools",
        "voice": "Voice & Multimodal AI",
        "security": "Security & Risk Infrastructure",
        "exchange": "Fintech & Liquidity Networks",
        "enterprise": "Enterprise SaaS & GTM",
        "research": "Applied Research & Deep Tech",
        "founder": "Hands-On Founders & Operators",
    }
    matched_domains = [concept_labels[c] for c in sorted(concepts) if c in concept_labels]
    domain_summary = ", ".join(matched_domains[:2]) if matched_domains else raw[:64]

    headline = raw if len(raw) <= 72 else f"{raw[:69].rstrip()}..."
    target_persona = (
        f"Hands-on founders, technical executives, or decision-makers in {domain_summary} "
        f"with verifiable shipped work matching: {raw}"
    )
    deal_thesis = (
        f"Mutual peer exchange anchored on '{goal or raw}': align {req.twin_name}'s owner "
        f"with high-signal operators who share concrete technical or commercial upside."
    )
    must_have_signals = [
        f"Direct hands-on track record in {', '.join(primary_terms[:3])}",
        "Publicly verifiable shipped product, repo, research, or customer traction",
        "Decision-making authority (Founder, CTO, CEO, Partner, or Technical Lead)",
        "Active reachable channel (X, LinkedIn, GitHub, Reddit, or direct work email)",
    ]
    deal_breakers = [
        "Purely generic agency/outbound brokers with no direct domain execution",
        "Stale or unverified profiles lacking any public work proof",
        "Misaligned stage or zero overlap with the stated deal objective",
    ]

    core_q = " ".join(primary_terms[:4]) or raw[:60]
    platform_queries = {
        "x": f"{core_q} founder OR builder",
        "linkedin": f"{core_q} Founder OR CTO OR Partner",
        "reddit": f"{core_q} building OR shipping",
        "github": " ".join(primary_terms[:3]) or core_q,
    }
    return {
        "ok": True,
        "raw_intent": raw,
        "headline": headline,
        "target_persona": target_persona,
        "deal_thesis": deal_thesis,
        "must_have_signals": must_have_signals,
        "deal_breakers": deal_breakers,
        "keywords": keywords,
        "platform_queries": platform_queries,
        "xray_urls": _build_xray_urls(platform_queries),
        "amplified_by": "heuristic",
        "model_used": "",
    }


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not m:
        return None
    try:
        parsed = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


@router.post("/amplify-intent")
def amplify_intent(req: AmplifyIntentRequest, request: Request) -> dict[str, Any]:
    """Expand a 1-line user request into a structured 100x Intent Dossier."""
    baseline = _heuristic_amplify_intent(req)
    llm_target = resolve_llm_from_headers(request.headers)
    if llm_target is None:
        return baseline

    provider, api_key, base_url, model = llm_target
    system_prompt = (
        "You are a 1000x Executive Matchmaker and Sourcing Strategist. "
        "Expand the user's raw sourcing intent into a crisp, concrete JSON Intent Dossier. "
        "Return ONLY valid JSON with exact keys: "
        "headline (string), target_persona (string), deal_thesis (string), "
        "must_have_signals (array of 3-5 concrete strings), "
        "deal_breakers (array of 2-3 concrete strings), "
        "keywords (array of 5-8 concise search terms), "
        "platform_queries (object with string keys: x, linkedin, reddit, github). "
        "No markdown prose outside the JSON object."
    )
    user_prompt = (
        f"Raw intent: {req.raw_intent.strip()}\n"
        f"Deal goal: {req.deal_goal.strip() or 'High-signal mutual deal / partnership'}\n"
        f"User context: {req.user_context.strip() or 'Not provided'}\n"
        f"Twin name: {req.twin_name.strip() or 'My Twin'}"
    )
    try:
        raw_reply = call_live_llm_sync(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            system_prompt=system_prompt,
            history=[],
            user_message=user_prompt,
            temperature=0.3,
            max_tokens=900,
            timeout=18.0,
        )
        parsed = _extract_json_object(raw_reply)
        if parsed is None:
            return baseline
    except Exception:
        return baseline

    def _str_or(key: str, fallback: str) -> str:
        val = parsed.get(key)
        return str(val).strip() if isinstance(val, str) and val.strip() else fallback

    def _str_list(key: str, fallback: list[str], lo: int, hi: int) -> list[str]:
        val = parsed.get(key)
        if isinstance(val, list):
            items = [str(x).strip() for x in val if isinstance(x, str) and str(x).strip()]
            if len(items) >= lo:
                return items[:hi]
        return fallback

    raw_pq = parsed.get("platform_queries")
    base_pq: dict[str, str] = dict(baseline["platform_queries"])
    platform_queries: dict[str, str] = {}
    for plat in ("x", "linkedin", "reddit", "github"):
        val = raw_pq.get(plat) if isinstance(raw_pq, dict) else None
        platform_queries[plat] = (
            str(val).strip() if isinstance(val, str) and str(val).strip() else base_pq[plat]
        )

    return {
        "ok": True,
        "raw_intent": baseline["raw_intent"],
        "headline": _str_or("headline", str(baseline["headline"])),
        "target_persona": _str_or("target_persona", str(baseline["target_persona"])),
        "deal_thesis": _str_or("deal_thesis", str(baseline["deal_thesis"])),
        "must_have_signals": _str_list(
            "must_have_signals", list(baseline["must_have_signals"]), 3, 5
        ),
        "deal_breakers": _str_list("deal_breakers", list(baseline["deal_breakers"]), 2, 3),
        "keywords": _str_list("keywords", list(baseline["keywords"]), 2, 10),
        "platform_queries": platform_queries,
        "xray_urls": _build_xray_urls(platform_queries),
        "amplified_by": "llm",
        "model_used": f"{provider}/{model}",
    }


def _enrich_candidate_schema(
    scored: dict[str, Any],
    *,
    source_platform: str,
    discovery_mode: str,
    company_description: str = "",
    reddit_url: str = "",
    github_url: str = "",
    email: str = "",
    evidence_snippet: str = "",
) -> dict[str, Any]:
    out = dict(scored)
    out.setdefault("company_description", company_description)
    out.setdefault("reddit_url", reddit_url)
    out.setdefault("github_url", github_url)
    out.setdefault("email", email)
    out["source_platform"] = source_platform
    out["discovery_mode"] = discovery_mode
    out["evidence_snippet"] = evidence_snippet or str(out.get("bio") or "")[:240]
    return out


def _score_live_candidate(
    *,
    key: str,
    name: str,
    role: str,
    org: str,
    bio: str,
    source_platform: str,
    discovery_mode: str,
    query: str,
    query_tokens: list[str],
    expanded_tokens: set[str],
    query_concepts: set[str],
    avatar_url: str = "",
    domain: str = "",
    url: str = "",
    linkedin_url: str = "",
    twitter_url: str = "",
    reddit_url: str = "",
    github_url: str = "",
    email: str = "",
    location: str = "",
    evidence_snippet: str = "",
) -> dict[str, Any]:
    rec = _make_record(
        key=key,
        name=name,
        role=role,
        org=org,
        avatar_url=avatar_url,
        bio=bio,
        domain=domain,
        category=f"Live {source_platform.title()}",
        company_description=evidence_snippet,
        url=url or github_url or reddit_url or twitter_url or linkedin_url,
        linkedin_url=linkedin_url,
        twitter_url=twitter_url,
        location=location,
        extra_sources=1 if (github_url or reddit_url or email) else 0,
    )
    scored = score_candidate(
        rec,
        query=query,
        query_tokens=query_tokens,
        expanded_tokens=expanded_tokens,
        query_concepts=query_concepts,
        pair_tokens=set(),
        pair_names=[],
    )
    # Boost contactability fairly for real GitHub/Reddit/Email direct handles
    dims = dict(scored["dimensions"])
    bonus = 0
    if github_url:
        bonus += 12
    if reddit_url:
        bonus += 12
    if email:
        bonus += 16
    if bonus:
        dims["contactability"] = _clamp(dims["contactability"] + bonus, 20, 99)
        scored["dimensions"] = dims
        scored["match_pct"] = _clamp(
            0.36 * dims["fit"]
            + 0.19 * dims["role_proof"]
            + 0.19 * dims["work_proof"]
            + 0.14 * dims["source_breadth"]
            + 0.12 * dims["contactability"],
            15,
            99,
        )
    return _enrich_candidate_schema(
        scored,
        source_platform=source_platform,
        discovery_mode=discovery_mode,
        company_description=evidence_snippet,
        reddit_url=reddit_url,
        github_url=github_url,
        email=email,
        evidence_snippet=evidence_snippet,
    )


_SHORT_QUERY_FILLER: frozenset[str] = frozenset(
    {
        "founder",
        "founders",
        "cofounder",
        "cofounders",
        "co-founder",
        "operator",
        "operators",
        "builder",
        "builders",
        "engineer",
        "engineers",
        "leader",
        "leaders",
        "expert",
        "experts",
        "startup",
        "startups",
        "company",
        "companies",
        "team",
        "teams",
        "partnership",
        "partner",
        "partners",
        "pilot",
        "design",
        "technical",
        "production",
        "building",
        "shipping",
        "verified",
        "high",
        "signal",
        "experience",
        "focused",
        "working",
        "senior",
        "global",
        "modern",
    }
)


def _extract_short_search_query(query: str, *, max_terms: int = 3) -> str:
    """Distill a long natural-language intent into 2-3 sharpest domain keywords."""
    clean = " ".join(query.split()).strip()
    if not clean:
        return ""
    tokens = _tokenize(clean)
    if not tokens:
        return " ".join(clean.split()[:max_terms])
    if len(tokens) <= max_terms:
        return " ".join(tokens)
    domain_terms = [t for t in tokens if t not in _SHORT_QUERY_FILLER]
    chosen = domain_terms[:max_terms]
    if len(chosen) < min(2, max_terms):
        for tok in tokens:
            if tok not in chosen:
                chosen.append(tok)
            if len(chosen) >= max_terms:
                break
    return " ".join(chosen)


def _hunt_github_live(
    *,
    query: str,
    page: int,
    github_token: str,
    query_tokens: list[str],
    expanded_tokens: set[str],
    query_concepts: set[str],
    swarm_mode: str = "standard",
    angles: list[dict[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], str, int, int]:
    """Live GitHub user + top-repo-owner swarm sourcing.

    Returns ``(candidates, status, queries_executed, raw_items_scanned)``.
    """
    headers: dict[str, str] = {
        "User-Agent": HUNT_USER_AGENT,
        "Accept": "application/vnd.github+json",
    }
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"

    gh_primary = _extract_short_search_query(query, max_terms=2 if len(query.split()) > 4 else 3)
    angle_list = angles or _build_swarm_angles(query)
    gh_alt = angle_list[1]["github"] if len(angle_list) > 1 else gh_primary
    if gh_alt.lower() == gh_primary.lower():
        gh_alt = f"{gh_primary} builder".strip()

    user_queries: list[str] = [gh_primary]
    include_repos = swarm_mode in {"10x", "100x"}
    if swarm_mode == "100x":
        user_queries.append(gh_alt)
    max_hydrate = 5 if swarm_mode == "standard" else (10 if swarm_mode == "10x" else 12)

    def _search_users(q_str: str) -> tuple[list[dict[str, Any]], str]:
        try:
            resp = httpx.get(
                "https://api.github.com/search/users",
                params={"q": q_str, "per_page": 8, "page": page},
                headers=headers,
                timeout=3.5,
            )
            if resp.status_code in {403, 429}:
                return [], "rate_limited"
            if resp.status_code != 200:
                return [], f"http_{resp.status_code}"
            payload = resp.json()
            items = payload.get("items") if isinstance(payload, dict) else None
            if not isinstance(items, list):
                return [], "ok"
            return [it for it in items if isinstance(it, dict) and it.get("login")], "ok"
        except httpx.TimeoutException:
            return [], "timeout"
        except Exception:
            return [], "error"

    def _search_repo_owners(q_str: str) -> tuple[list[dict[str, Any]], str]:
        try:
            resp = httpx.get(
                "https://api.github.com/search/repositories",
                params={"q": q_str, "sort": "stars", "per_page": 6, "page": page},
                headers=headers,
                timeout=3.5,
            )
            if resp.status_code in {403, 429}:
                return [], "rate_limited"
            if resp.status_code != 200:
                return [], f"http_{resp.status_code}"
            payload = resp.json()
            items = payload.get("items") if isinstance(payload, dict) else None
            if not isinstance(items, list):
                return [], "ok"
            owners: list[dict[str, Any]] = []
            for repo in items:
                if not isinstance(repo, dict):
                    continue
                owner = repo.get("owner")
                if not isinstance(owner, dict) or not owner.get("login"):
                    continue
                owner_type = str(owner.get("type") or "User").lower()
                if owner_type != "user":
                    continue
                owner_entry = dict(owner)
                repo_name = str(repo.get("full_name") or repo.get("name") or "").strip()
                stars = repo.get("stargazers_count")
                desc = str(repo.get("description") or "").strip()
                repo_note = repo_name
                if isinstance(stars, int):
                    repo_note = f"{repo_name} ({stars:,}★)"
                if desc:
                    repo_note = f"{repo_note}: {desc}"
                owner_entry["_repo_note"] = repo_note
                owners.append(owner_entry)
            return owners, "ok"
        except httpx.TimeoutException:
            return [], "timeout"
        except Exception:
            return [], "error"

    queries_executed = len(user_queries) + (1 if include_repos else 0)
    raw_items: list[dict[str, Any]] = []
    statuses: list[str] = []

    with ThreadPoolExecutor(max_workers=max(1, queries_executed)) as search_pool:
        search_futs: list[Future[tuple[list[dict[str, Any]], str]]] = [
            search_pool.submit(_search_users, uq) for uq in user_queries
        ]
        if include_repos:
            search_futs.append(search_pool.submit(_search_repo_owners, gh_primary))
        for sfut in search_futs:
            try:
                batch, st = sfut.result(timeout=4.0)
                raw_items.extend(batch)
                statuses.append(st)
            except Exception:
                statuses.append("timeout")

    raw_scanned = len(raw_items)
    if not raw_items:
        final_status = "ok" if "ok" in statuses else (statuses[0] if statuses else "ok")
        return [], final_status, queries_executed, raw_scanned

    # Deduplicate logins before detail hydration, preserving repo notes
    dedup_items: list[dict[str, Any]] = []
    seen_logins: set[str] = set()
    repo_notes_by_login: dict[str, str] = {}
    for it in raw_items:
        login_raw = str(it.get("login") or "").strip()
        if not login_raw:
            continue
        login_key = login_raw.lower()
        note = str(it.get("_repo_note") or "").strip()
        if note and login_key not in repo_notes_by_login:
            repo_notes_by_login[login_key] = note
        if login_key in seen_logins:
            continue
        seen_logins.add(login_key)
        dedup_items.append(it)
        if len(dedup_items) >= max_hydrate:
            break

    def _fetch_detail(item: dict[str, Any]) -> dict[str, Any]:
        login = str(item["login"]).strip()
        try:
            d_resp = httpx.get(
                f"https://api.github.com/users/{login}",
                headers=headers,
                timeout=2.5,
            )
            if d_resp.status_code == 200:
                detail = d_resp.json()
                if isinstance(detail, dict):
                    return detail
        except Exception:
            pass
        return item

    details: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(dedup_items)))) as pool:
        futs = [pool.submit(_fetch_detail, it) for it in dedup_items]
        for fut in futs:
            try:
                details.append(fut.result(timeout=3.0))
            except Exception:
                continue

    results: list[dict[str, Any]] = []
    for det in details:
        login = str(det.get("login") or "").strip()
        if not login:
            continue
        name = str(det.get("name") or "").strip() or login
        bio = str(det.get("bio") or "").strip()
        repo_note = repo_notes_by_login.get(login.lower(), "")
        company = str(det.get("company") or "").strip().lstrip("@")
        location = str(det.get("location") or "").strip()
        avatar_url = str(det.get("avatar_url") or "").strip()
        html_url = str(det.get("html_url") or f"https://github.com/{login}").strip()
        blog_raw = str(det.get("blog") or "").strip()
        domain = _extract_clean_domain(blog_raw)
        blog_url = (
            blog_raw
            if blog_raw.startswith(("http://", "https://"))
            else (f"https://{blog_raw}" if domain else "")
        )
        tw_user = str(det.get("twitter_username") or "").strip().lstrip("@")
        twitter_url = f"https://x.com/{tw_user}" if tw_user else ""
        email = str(det.get("email") or "").strip()
        followers = det.get("followers")
        repos = det.get("public_repos")
        stat_bits = [f"GitHub @{login}"]
        if isinstance(followers, int):
            stat_bits.append(f"{followers:,} followers")
        if isinstance(repos, int):
            stat_bits.append(f"{repos} public repos")
        snippet = " · ".join(stat_bits)
        if repo_note:
            snippet = f"{snippet} · Repo: {repo_note}"
        if bio:
            snippet = f"{snippet} — {bio}"

        results.append(
            _score_live_candidate(
                key=f"github:{login.lower()}",
                name=name,
                role="Open-Source Builder" if not company else f"Builder @ {company}",
                org=company or f"github.com/{login}",
                bio=bio or repo_note or snippet,
                source_platform="github",
                discovery_mode="live_api",
                query=query,
                query_tokens=query_tokens,
                expanded_tokens=expanded_tokens,
                query_concepts=query_concepts,
                avatar_url=avatar_url,
                domain=domain,
                url=blog_url or html_url,
                twitter_url=twitter_url,
                github_url=html_url,
                email=email,
                location=location,
                evidence_snippet=snippet[:280],
            )
        )
    return results, "ok", queries_executed, raw_scanned


def _hunt_reddit_live(
    *,
    query: str,
    page: int,
    query_tokens: list[str],
    expanded_tokens: set[str],
    query_concepts: set[str],
    swarm_mode: str = "standard",
    angles: list[dict[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], str, int, int]:
    """Live Reddit search supporting multi-angle parallel fan-out in 10x/100x modes."""
    sort_modes = ("relevance", "top", "new", "comments")
    sort_mode = sort_modes[(page - 1) % len(sort_modes)]
    short_q = _extract_short_search_query(query, max_terms=3)
    qual = PAGE_ROTATION_QUALIFIERS[(page - 1) % len(PAGE_ROTATION_QUALIFIERS)]
    base_q = f"{short_q} {qual}".strip() if page > 1 and qual else short_q

    angle_list = angles or _build_swarm_angles(query)
    if swarm_mode == "100x":
        sub_queries = [base_q, angle_list[0]["reddit"], angle_list[1]["reddit"]]
        max_authors = 14
    elif swarm_mode == "10x":
        sub_queries = [base_q, angle_list[0]["reddit"]]
        max_authors = 10
    else:
        sub_queries = [base_q]
        max_authors = 6

    # Deduplicate sub-queries while keeping order
    unique_queries = list(dict.fromkeys(q.strip() for q in sub_queries if q.strip()))

    def _fetch_one(q_str: str, q_sort: str) -> tuple[list[dict[str, Any]], str]:
        try:
            resp = httpx.get(
                "https://www.reddit.com/search.json",
                params={"q": q_str, "sort": q_sort, "limit": 10, "t": "year"},
                headers={"User-Agent": HUNT_USER_AGENT},
                timeout=4.0,
            )
            if resp.status_code in {403, 429}:
                return [], "rate_limited"
            if resp.status_code != 200:
                return [], f"http_{resp.status_code}"
            payload = resp.json()
            data_obj = payload.get("data") if isinstance(payload, dict) else None
            children = data_obj.get("children") if isinstance(data_obj, dict) else None
            if not isinstance(children, list):
                return [], "ok"
            return [c for c in children if isinstance(c, dict)], "ok"
        except httpx.TimeoutException:
            return [], "timeout"
        except Exception:
            return [], "error"

    all_children: list[dict[str, Any]] = []
    statuses: list[str] = []
    queries_executed = len(unique_queries)

    with ThreadPoolExecutor(max_workers=max(1, queries_executed)) as pool:
        futs = [
            pool.submit(_fetch_one, q_str, sort_mode if idx == 0 else "top")
            for idx, q_str in enumerate(unique_queries)
        ]
        for fut in futs:
            try:
                batch, st = fut.result(timeout=4.5)
                all_children.extend(batch)
                statuses.append(st)
            except Exception:
                statuses.append("timeout")

    raw_scanned = len(all_children)
    if not all_children and "ok" not in statuses:
        return [], (statuses[0] if statuses else "error"), queries_executed, raw_scanned

    results: list[dict[str, Any]] = []
    seen_authors: set[str] = set()
    for child in all_children:
        post = child.get("data") if isinstance(child, dict) else None
        if not isinstance(post, dict):
            continue
        author = str(post.get("author") or "").strip()
        if not author:
            continue
        author_lower = author.lower()
        if (
            author_lower in {"[deleted]", "[removed]", "automoderator", "none"}
            or author_lower.endswith("bot")
            or "_bot" in author_lower
            or "-bot" in author_lower
            or author_lower in seen_authors
        ):
            continue
        seen_authors.add(author_lower)

        subreddit = str(post.get("subreddit") or "reddit").strip()
        title = " ".join(str(post.get("title") or "").split()).strip()
        selftext = " ".join(str(post.get("selftext") or "").split()).strip()
        permalink = str(post.get("permalink") or "").strip()
        post_url = f"https://www.reddit.com{permalink}" if permalink.startswith("/") else ""
        reddit_url = f"https://www.reddit.com/user/{author}"
        bio = f"{title} (r/{subreddit})" if title else f"Active contributor in r/{subreddit}"
        snippet_parts = []
        if selftext:
            snippet_parts.append(selftext[:200])
        elif title:
            snippet_parts.append(title[:200])
        if post_url:
            snippet_parts.append(post_url)
        evidence_snippet = " — ".join(snippet_parts)

        results.append(
            _score_live_candidate(
                key=f"reddit:{author_lower}",
                name=f"u/{author}",
                role=f"Contributor in r/{subreddit}",
                org=f"r/{subreddit}",
                bio=bio,
                source_platform="reddit",
                discovery_mode="live_api",
                query=query,
                query_tokens=query_tokens,
                expanded_tokens=expanded_tokens,
                query_concepts=query_concepts,
                url=post_url or reddit_url,
                reddit_url=reddit_url,
                evidence_snippet=evidence_snippet[:280],
            )
        )
        if len(results) >= max_authors:
            break

    return results, "ok", queries_executed, raw_scanned


def _decode_ddg_url(raw_href: str) -> str:
    clean = html.unescape(raw_href).strip()
    if clean.startswith("//"):
        clean = f"https:{clean}"
    if "uddg=" in clean:
        parsed = urlparse(clean)
        qs = parse_qs(parsed.query)
        uddg_vals = qs.get("uddg")
        if uddg_vals:
            return unquote(uddg_vals[0])
    return clean


def _web_search_entries(
    *,
    site_query: str,
    page: int,
    tavily_key: str,
    serper_key: str,
    brave_key: str,
) -> tuple[list[tuple[str, str, str]], str]:
    """Return ``([(url, title, snippet), ...], status)`` via Tavily/Serper/Brave/DDG."""
    if tavily_key:
        try:
            resp = httpx.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": tavily_key,
                    "query": site_query,
                    "max_results": 8,
                    "search_depth": "basic",
                },
                timeout=4.5,
            )
            if resp.status_code in {401, 403, 429}:
                return [], "rate_limited"
            resp.raise_for_status()
            data = resp.json()
            raw_results = data.get("results") if isinstance(data, dict) else None
            out: list[tuple[str, str, str]] = []
            if isinstance(raw_results, list):
                for item in raw_results:
                    if isinstance(item, dict) and item.get("url"):
                        out.append(
                            (
                                str(item.get("url", "")),
                                str(item.get("title", "")),
                                str(item.get("content", "")),
                            )
                        )
            return out, "ok"
        except httpx.TimeoutException:
            return [], "timeout"
        except Exception:
            return [], "error"

    if serper_key:
        try:
            resp = httpx.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
                json={"q": site_query, "num": 8, "page": page},
                timeout=4.5,
            )
            if resp.status_code in {401, 403, 429}:
                return [], "rate_limited"
            resp.raise_for_status()
            data = resp.json()
            organic = data.get("organic") if isinstance(data, dict) else None
            out = []
            if isinstance(organic, list):
                for item in organic:
                    if isinstance(item, dict) and item.get("link"):
                        out.append(
                            (
                                str(item.get("link", "")),
                                str(item.get("title", "")),
                                str(item.get("snippet", "")),
                            )
                        )
            return out, "ok"
        except httpx.TimeoutException:
            return [], "timeout"
        except Exception:
            return [], "error"

    if brave_key:
        try:
            resp = httpx.get(
                "https://api.search.brave.com/res/v1/web/search",
                headers={"X-Subscription-Token": brave_key, "Accept": "application/json"},
                params={"q": site_query, "count": 8},
                timeout=4.5,
            )
            if resp.status_code in {401, 403, 429}:
                return [], "rate_limited"
            resp.raise_for_status()
            data = resp.json()
            web_obj = data.get("web") if isinstance(data, dict) else None
            raw_results = web_obj.get("results") if isinstance(web_obj, dict) else None
            out = []
            if isinstance(raw_results, list):
                for item in raw_results:
                    if isinstance(item, dict) and item.get("url"):
                        out.append(
                            (
                                str(item.get("url", "")),
                                str(item.get("title", "")),
                                str(item.get("description", "")),
                            )
                        )
            return out, "ok"
        except httpx.TimeoutException:
            return [], "timeout"
        except Exception:
            return [], "error"

    # Zero-Key Free Fallback: polite DuckDuckGo HTML search
    try:
        resp = httpx.get(
            "https://html.duckduckgo.com/html/",
            params={"q": site_query},
            headers={"User-Agent": HUNT_USER_AGENT},
            timeout=4.0,
        )
        if resp.status_code in {202, 403, 429}:
            return [], "rate_limited"
        if resp.status_code != 200:
            return [], "no_search_key"
        body = resp.text
        links = _DDG_LINK_RE.findall(body)
        snippets = [_strip_html(s) for s in _DDG_SNIPPET_RE.findall(body)]
        out = []
        for idx, (raw_href, raw_title) in enumerate(links[:10]):
            url = _decode_ddg_url(raw_href)
            title = _strip_html(raw_title)
            snippet = snippets[idx] if idx < len(snippets) else ""
            if url:
                out.append((url, title, snippet))
        return out, ("ok" if out else "no_search_key")
    except httpx.TimeoutException:
        return [], "timeout"
    except Exception:
        return [], "no_search_key"


def _hunt_social_web_live(
    *,
    platform: str,
    query: str,
    page: int,
    tavily_key: str,
    serper_key: str,
    brave_key: str,
    query_tokens: list[str],
    expanded_tokens: set[str],
    query_concepts: set[str],
    swarm_mode: str = "standard",
    angles: list[dict[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], str, int, int]:
    """Live X / LinkedIn discovery with multi-angle fan-out when search keys are configured."""
    qual = PAGE_ROTATION_QUALIFIERS[(page - 1) % len(PAGE_ROTATION_QUALIFIERS)]
    site_prefix = "site:x.com" if platform == "x" else "site:linkedin.com/in"
    base_site_query = f"{site_prefix} {query} {qual}".strip()

    has_paid_search = bool(tavily_key or serper_key or brave_key)
    angle_list = angles or _build_swarm_angles(query)
    if has_paid_search and swarm_mode == "100x":
        site_queries = [
            base_site_query,
            f"{site_prefix} {angle_list[0][platform]}".strip(),
            f"{site_prefix} {angle_list[1][platform]}".strip(),
        ]
    elif has_paid_search and swarm_mode == "10x":
        site_queries = [
            base_site_query,
            f"{site_prefix} {angle_list[0][platform]}".strip(),
        ]
    else:
        site_queries = [base_site_query]

    unique_site_queries = list(dict.fromkeys(site_queries))
    queries_executed = len(unique_site_queries)

    entries: list[tuple[str, str, str]] = []
    statuses: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, queries_executed)) as pool:
        futs = [
            pool.submit(
                _web_search_entries,
                site_query=sq,
                page=page,
                tavily_key=tavily_key,
                serper_key=serper_key,
                brave_key=brave_key,
            )
            for sq in unique_site_queries
        ]
        for fut in futs:
            try:
                batch, st = fut.result(timeout=4.8)
                entries.extend(batch)
                statuses.append(st)
            except Exception:
                statuses.append("timeout")

    status = "ok" if "ok" in statuses else (statuses[0] if statuses else "no_search_key")
    raw_scanned = len(entries)
    results: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for url, title, snippet in entries:
        if platform == "x":
            handle = _extract_x_handle(url)
            if not handle or handle.lower() in seen_ids:
                continue
            seen_ids.add(handle.lower())
            clean_title = re.sub(r"\s*[/|·-]\s*(?:X|Twitter)\s*$", "", title, flags=re.IGNORECASE)
            clean_title = re.sub(r"\(@[A-Za-z0-9_]+\)", "", clean_title).strip(" -|·:")
            name = clean_title or f"@{handle}"
            x_url = f"https://x.com/{handle}"
            results.append(
                _score_live_candidate(
                    key=f"x:{handle.lower()}",
                    name=name,
                    role="X Builder / Operator",
                    org=f"@{handle}",
                    bio=snippet or clean_title or f"X profile @{handle}",
                    source_platform="x",
                    discovery_mode="live_web",
                    query=query,
                    query_tokens=query_tokens,
                    expanded_tokens=expanded_tokens,
                    query_concepts=query_concepts,
                    url=x_url,
                    twitter_url=x_url,
                    evidence_snippet=(snippet or title)[:280],
                )
            )
        else:
            slug = _extract_linkedin_slug(url)
            if not slug or slug.lower() in seen_ids:
                continue
            seen_ids.add(slug.lower())
            clean_title = re.sub(
                r"\s*[|–-]\s*LinkedIn\s*$", "", title, flags=re.IGNORECASE
            ).strip()
            parts = [p.strip() for p in re.split(r"\s+[-–|]\s+", clean_title) if p.strip()]
            name = parts[0] if parts else slug.replace("-", " ").title()
            role = parts[1] if len(parts) >= 2 else "Operator"
            org = parts[2] if len(parts) >= 3 else ""
            li_url = f"https://www.linkedin.com/in/{slug}"
            results.append(
                _score_live_candidate(
                    key=f"linkedin:{slug.lower()}",
                    name=name,
                    role=role,
                    org=org or f"in/{slug}",
                    bio=snippet or clean_title,
                    source_platform="linkedin",
                    discovery_mode="live_web",
                    query=query,
                    query_tokens=query_tokens,
                    expanded_tokens=expanded_tokens,
                    query_concepts=query_concepts,
                    url=li_url,
                    linkedin_url=li_url,
                    evidence_snippet=(snippet or title)[:280],
                )
            )

    return results, status, queries_executed, raw_scanned


def _candidate_identity_tokens(cand: dict[str, Any]) -> set[str]:
    tokens: set[str] = set()
    key = str(cand.get("key") or "").strip().lower()
    if key:
        tokens.add(f"key:{key}")
    x_handle = _extract_x_handle(str(cand.get("twitter_url") or ""))
    if x_handle:
        tokens.add(f"x:{x_handle.lower()}")
    li_slug = _extract_linkedin_slug(str(cand.get("linkedin_url") or ""))
    if li_slug:
        tokens.add(f"li:{li_slug.lower()}")
    gh_login = _extract_github_login(str(cand.get("github_url") or ""))
    if gh_login:
        tokens.add(f"gh:{gh_login.lower()}")
    rd_author = _extract_reddit_author(str(cand.get("reddit_url") or ""))
    if rd_author:
        tokens.add(f"rd:{rd_author.lower()}")
    name = str(cand.get("name") or "").strip().lower()
    org = str(cand.get("org") or "").strip().lower()
    if name and org and not org.startswith(("r/", "in/", "@", "github.com/")):
        tokens.add(f"nameorg:{name}|{org}")
    return tokens


def _hunt_rank_key(cand: dict[str, Any]) -> tuple[float, int, int, int, str]:
    raw_dims = cand.get("dimensions")
    dims: dict[str, Any] = raw_dims if isinstance(raw_dims, dict) else {}
    fit_score = int(dims.get("fit", 0))
    contactability = int(dims.get("contactability", 0))
    match_pct = int(cand.get("match_pct", 0))
    has_avatar = 0 if str(cand.get("avatar_url") or "").strip() else 1
    combined = round(0.75 * match_pct + 0.25 * contactability, 2)
    return (-combined, -match_pct, has_avatar, -fit_score, str(cand.get("key", "")))


@router.post("/hunt")
def hunt_people(req: PeopleHuntRequest, request: Request) -> dict[str, Any]:
    """Infinite multi-platform live people sourcing across Corpus, X, LinkedIn, Reddit, GitHub."""
    records, _ = get_people_corpus()
    total_corpus = len(records)

    raw_mode = req.swarm_mode.strip().lower()
    normalized_mode = raw_mode if raw_mode in {"standard", "10x", "100x"} else "standard"
    if normalized_mode == "100x":
        effective_limit = min(80, max(req.limit, 40))
    elif normalized_mode == "10x":
        effective_limit = min(80, max(req.limit, 24))
    else:
        effective_limit = req.limit

    query_clean = req.query.strip()
    query_tokens = _tokenize(query_clean)
    query_concepts, expanded_tokens = _expand_concepts(query_tokens)
    swarm_angles = _build_swarm_angles(query_clean)

    # In 10x/100x modes, enrich corpus scoring with all angle semantic tokens
    corpus_expanded_tokens = set(expanded_tokens)
    if normalized_mode in {"10x", "100x"}:
        for angle in swarm_angles:
            for plat_k in ("x", "linkedin", "reddit", "github"):
                corpus_expanded_tokens.update(_tokenize(angle[plat_k]))

    requested_platforms: list[str] = []
    for raw_p in req.platforms:
        p = raw_p.strip().lower()
        if p == "graph":
            p = "corpus"
        if p in VALID_HUNT_PLATFORMS and p not in requested_platforms:
            requested_platforms.append(p)
    if not requested_platforms:
        requested_platforms = ["corpus"]

    exclude_set = {k.strip().lower() for k in req.exclude_keys if k and k.strip()}

    norm_headers = {k.lower(): v.strip() for k, v in request.headers.items() if v.strip()}
    tavily_key = (
        norm_headers.get("x-tavily-api-key") or os.environ.get("TAVILY_API_KEY", "").strip()
    )
    serper_key = (
        norm_headers.get("x-serper-api-key") or os.environ.get("SERPER_API_KEY", "").strip()
    )
    brave_key = norm_headers.get("x-brave-api-key") or os.environ.get("BRAVE_API_KEY", "").strip()
    github_token = norm_headers.get("x-github-token") or os.environ.get("GITHUB_TOKEN", "").strip()

    source_status: dict[str, str] = {}
    platform_buckets: dict[str, list[dict[str, Any]]] = {p: [] for p in requested_platforms}
    live_hits_by_platform: dict[str, int] = {p: 0 for p in ("x", "linkedin", "reddit", "github")}
    queries_executed = 0
    candidates_scanned = 0
    corpus_has_more = False

    def _run_corpus_source() -> tuple[list[dict[str, Any]], bool, str, int]:
        wants_corpus = "corpus" in requested_platforms
        wants_x_only = (not wants_corpus) and ("x" in requested_platforms)
        wants_li_only = (not wants_corpus) and ("linkedin" in requested_platforms)
        if not (wants_corpus or wants_x_only or wants_li_only):
            return [], False, "disabled", 0

        pool: list[tuple[PersonRecord, str]] = []
        for rec in records:
            if wants_corpus:
                pool.append((rec, "corpus"))
            elif wants_x_only and rec.twitter_url:
                pool.append((rec, "x"))
            elif wants_li_only and rec.linkedin_url:
                pool.append((rec, "linkedin"))

        scored_pairs: list[tuple[dict[str, Any], PersonRecord, str]] = []
        for rec, tag_plat in pool:
            sc = score_candidate(
                rec,
                query=query_clean,
                query_tokens=query_tokens,
                expanded_tokens=corpus_expanded_tokens,
                query_concepts=query_concepts,
                pair_tokens=set(),
                pair_names=[],
            )
            scored_pairs.append((sc, rec, tag_plat))

        scored_pairs.sort(
            key=lambda item: (
                -int(item[0]["match_pct"]),
                -int(item[0]["passed_checks"]),
                -int(item[0]["dimensions"]["fit"]),
                0 if item[0]["avatar_url"] else 1,
                str(item[0]["key"]),
            )
        )

        # Clean pagination: when exclude_keys is provided (Expand Hunt), take unseen
        # candidates directly from the head of `remaining` without double-offsetting;
        # only apply page offset when exclude_keys is empty.
        remaining = [
            (sc, rec, tag_plat)
            for sc, rec, tag_plat in scored_pairs
            if str(sc["key"]).lower() not in exclude_set
        ]
        effective_offset = 0 if exclude_set else (req.page - 1) * effective_limit
        corpus_floor = 36 if normalized_mode == "100x" else (24 if normalized_mode == "10x" else 12)
        slice_size = max(effective_limit, corpus_floor)
        window = remaining[effective_offset : effective_offset + slice_size]
        more_available = (effective_offset + len(window)) < len(remaining)

        enriched = [
            _enrich_candidate_schema(
                sc,
                source_platform=tag_plat,
                discovery_mode="verified_corpus",
                company_description=rec.company_description,
                evidence_snippet=rec.bio or rec.company_description,
            )
            for sc, rec, tag_plat in window
        ]
        return enriched, more_available, "ok", len(pool)

    futures: dict[str, Future[Any]] = {}
    with ThreadPoolExecutor(max_workers=5) as executor:
        if any(p in requested_platforms for p in ("corpus", "x", "linkedin")):
            futures["corpus"] = executor.submit(_run_corpus_source)

        for plat in ("github", "reddit", "x", "linkedin"):
            if plat not in requested_platforms:
                continue
            if not req.live_web:
                source_status[plat] = "disabled"
                continue
            if not query_clean:
                source_status[plat] = "skipped_empty_query"
                continue
            if plat == "github":
                futures["github"] = executor.submit(
                    _hunt_github_live,
                    query=query_clean,
                    page=req.page,
                    github_token=github_token,
                    query_tokens=query_tokens,
                    expanded_tokens=expanded_tokens,
                    query_concepts=query_concepts,
                    swarm_mode=normalized_mode,
                    angles=swarm_angles,
                )
            elif plat == "reddit":
                futures["reddit"] = executor.submit(
                    _hunt_reddit_live,
                    query=query_clean,
                    page=req.page,
                    query_tokens=query_tokens,
                    expanded_tokens=expanded_tokens,
                    query_concepts=query_concepts,
                    swarm_mode=normalized_mode,
                    angles=swarm_angles,
                )
            elif plat in {"x", "linkedin"}:
                futures[plat] = executor.submit(
                    _hunt_social_web_live,
                    platform=plat,
                    query=query_clean,
                    page=req.page,
                    tavily_key=tavily_key,
                    serper_key=serper_key,
                    brave_key=brave_key,
                    query_tokens=query_tokens,
                    expanded_tokens=expanded_tokens,
                    query_concepts=query_concepts,
                    swarm_mode=normalized_mode,
                    angles=swarm_angles,
                )

        if "corpus" in futures:
            try:
                corpus_hits, corpus_has_more, c_status, c_scanned = futures["corpus"].result(
                    timeout=5.0
                )
                candidates_scanned += c_scanned
                if c_scanned > 0:
                    queries_executed += 1
                if "corpus" in requested_platforms:
                    source_status["corpus"] = c_status
                for hit in corpus_hits:
                    hp = str(hit.get("source_platform", "corpus"))
                    if hp in platform_buckets:
                        platform_buckets[hp].append(hit)
            except Exception:
                if "corpus" in requested_platforms:
                    source_status["corpus"] = "error"

        for plat in ("github", "reddit", "x", "linkedin"):
            if plat not in futures:
                continue
            try:
                live_hits, l_status, q_count, ext_scanned = futures[plat].result(timeout=5.0)
                source_status[plat] = l_status
                queries_executed += q_count
                candidates_scanned += ext_scanned
                live_hits_by_platform[plat] = len(live_hits)
                # Prepend live web hits ahead of corpus slices for x/linkedin
                platform_buckets[plat] = [*live_hits, *platform_buckets[plat]]
            except Exception:
                source_status[plat] = "timeout"

    # Deduplicate across all platforms & honor exclude_keys
    seen_ids: set[str] = set()
    deduped_by_platform: dict[str, list[dict[str, Any]]] = {}
    for plat in requested_platforms:
        bucket: list[dict[str, Any]] = []
        for cand in platform_buckets.get(plat, []):
            ckey = str(cand.get("key") or "").strip().lower()
            if not ckey or ckey in exclude_set:
                continue
            id_tokens = _candidate_identity_tokens(cand)
            if id_tokens & seen_ids:
                continue
            seen_ids.update(id_tokens)
            bucket.append(cand)
        bucket.sort(key=_hunt_rank_key)
        deduped_by_platform[plat] = bucket

    # Balanced multi-platform selection when live hits exist, then ranked by fit + reachability
    active_platforms = [p for p in requested_platforms if deduped_by_platform.get(p)]
    selected: list[dict[str, Any]] = []
    if len(active_platforms) <= 1:
        pool_all = [c for p in active_platforms for c in deduped_by_platform[p]]
        pool_all.sort(key=_hunt_rank_key)
        selected = pool_all[:effective_limit]
    else:
        picked_keys: set[str] = set()
        floor_cap = 10 if normalized_mode == "100x" else (6 if normalized_mode == "10x" else 3)
        per_plat_floor = max(1, min(floor_cap, effective_limit // len(active_platforms)))
        for plat in active_platforms:
            for cand in deduped_by_platform[plat][:per_plat_floor]:
                if len(selected) >= effective_limit:
                    break
                selected.append(cand)
                picked_keys.add(str(cand["key"]))
        if len(selected) < effective_limit:
            leftovers = [
                cand
                for plat in active_platforms
                for cand in deduped_by_platform[plat]
                if str(cand["key"]) not in picked_keys
            ]
            leftovers.sort(key=_hunt_rank_key)
            selected.extend(leftovers[: effective_limit - len(selected)])
        selected.sort(key=_hunt_rank_key)

    counts_by_platform: dict[str, int] = {p: 0 for p in requested_platforms}
    for cand in selected:
        sp = str(cand.get("source_platform", "corpus"))
        counts_by_platform[sp] = counts_by_platform.get(sp, 0) + 1

    has_live_requested = req.live_web and bool(query_clean) and any(
        p in requested_platforms for p in ("github", "reddit", "x", "linkedin")
    )
    has_more = bool(corpus_has_more or (has_live_requested and req.page < 50))

    xray_queries = {
        "x": f"{query_clean} founder OR builder".strip() if query_clean else "AI founder",
        "linkedin": f"{query_clean} Founder OR CTO".strip() if query_clean else "AI Founder",
        "reddit": query_clean or "AI agents",
        "github": query_clean or "ai agents",
    }

    reachable_channels = {
        "x": sum(1 for c in selected if c.get("twitter_url")),
        "linkedin": sum(1 for c in selected if c.get("linkedin_url")),
        "github": sum(1 for c in selected if c.get("github_url")),
        "reddit": sum(1 for c in selected if c.get("reddit_url")),
        "email_domain": sum(1 for c in selected if c.get("domain") or c.get("email")),
    }

    matrix_angle_count = 4 if normalized_mode == "100x" else (2 if normalized_mode == "10x" else 1)
    platform_labels = {
        "x": "X / Twitter",
        "linkedin": "LinkedIn",
        "reddit": "Reddit",
        "github": "GitHub",
    }
    platform_matrix: list[dict[str, Any]] = []
    for plat in ("x", "linkedin", "reddit", "github"):
        for angle in swarm_angles[:matrix_angle_count]:
            angle_q = angle[plat]
            platform_matrix.append(
                {
                    "platform": plat,
                    "label": platform_labels[plat],
                    "angle": angle["label"],
                    "query": angle_q,
                    "url": _build_single_xray_url(plat, angle_q),
                    "reachable_count": reachable_channels[plat],
                    "live_hits": live_hits_by_platform.get(plat, 0),
                    "status": source_status.get(plat, "disabled"),
                }
            )

    return {
        "query": query_clean,
        "page": req.page,
        "has_more": has_more,
        "total_corpus": total_corpus,
        "counts_by_platform": counts_by_platform,
        "source_status": source_status,
        "xray_urls": _build_xray_urls(xray_queries),
        "swarm_report": {
            "mode": normalized_mode,
            "queries_executed": queries_executed,
            "candidates_scanned": candidates_scanned,
            "candidates_returned": len(selected),
            "reachable_channels": reachable_channels,
            "platform_matrix": platform_matrix,
        },
        "candidates": selected,
    }
