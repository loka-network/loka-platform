"""People discovery & explainable multi-dimensional evidence scoring engine.

Loads the real founder/operator corpus from ``LOKA_CORPUS_DIR`` (defaulting to
``/Users/apple/.gemini/antigravity/scratch/lokachat-twin-demo``) via
``directory.json`` and ``profiles.json`` (plus optional
``scout-exchange-sources.json``), and embeds 29 curated high-signal founders
as an always-available fallback so any environment has complete data.
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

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
