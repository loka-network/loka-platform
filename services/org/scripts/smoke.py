"""Walk a running org service through the whole flow, the way a department and an agent would.

    python3 services/org/scripts/smoke.py                       # http://localhost:8200
    python3 services/org/scripts/smoke.py http://host:8200 "一家跨境电商，有运营部、客服部和仓储部"

Standard library only, so it runs on the host with no install. Every run creates a fresh
organisation (smoke-<random>) and leaves it behind: published versions are frozen by design.

1. generate a draft from one sentence (through the model)
2. a department head adds an object and two actions to their own section   -> 200
3. the same head edits a skeleton type the organisation owns               -> 403, with reasons
4. a save made on an out-of-date copy                                      -> 409
5. the administrator publishes v1
6. an agent reads its role, then checks three acts -> allowed / refused / incomplete
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
import uuid
from typing import Any

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8200").rstrip("/")
SENTENCE = sys.argv[2] if len(sys.argv) > 2 else "一家卖企业软件的公司，有销售部、市场部和研发部"
failed: list[str] = []


def call(method: str, path: str, token: str | None = None,
         body: dict[str, Any] | None = None) -> tuple[int, Any]:
    req = urllib.request.Request(BASE + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None)
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, raw.decode(errors="replace")


def step(title: str, ok: bool, detail: Any = "") -> None:
    print(f"{'✅' if ok else '❌'} {title}")
    if detail:
        text = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False,
                                                                 indent=2)
        print("   " + text.replace("\n", "\n   "))
    if not ok:
        failed.append(title)


def need(title: str, ok: bool, detail: Any = "") -> None:
    step(title, ok, detail)
    if not ok:
        print("\nstopped: the steps after this one depend on it")
        sys.exit(1)


# ── 0. service and organisation ─────────────────────────────────────────────────────────────
status, health = call("GET", "/health")
need("服务在线", status == 200 and health.get("ok"), health)
need("配了模型（一句话生成要用）", bool(health.get("model")))

org = f"smoke-{uuid.uuid4().hex[:6]}"
status, created = call("POST", "/v1/orgs", body={"name": "冒烟测试公司", "org_id": org})
need(f"建组织 {org}", status == 201, created if status != 201 else "")
admin = created["admin_token"]

# ── 1. one sentence -> draft ────────────────────────────────────────────────────────────────
print(f"\n一句话：{SENTENCE}\n（模型生成中，可能要几十秒）")
status, draft = call("POST", f"/v1/orgs/{org}/ontology/generate", admin,
                     {"description": SENTENCE})
need("一句话生成草稿", status == 201, draft if status != 201 else {
    code: {"名称": d["name"], "负责人": d["head"], "角色": list(d["roles"])}
    for code, d in draft["departments"].items()
})

# A department with a second role if there is one: the head approves what the other role may not.
depts = draft["departments"]
dept = next((c for c, d in depts.items() if len(d["roles"]) > 1), next(iter(depts)))
head = depts[dept]["head"]
doer = next((r for r in depts[dept]["roles"] if r != head), head)
print(f"\n接下来用「{depts[dept]['name']}」({dept})：负责人 {head}，执行角色 {doer}")

status, member = call("POST", f"/v1/orgs/{org}/members", admin,
                      {"department": dept, "label": "冒烟测试负责人"})
need(f"给 {dept} 负责人发令牌", status == 201, member if status != 201 else "")
lead = member["token"]

# ── 2. the head fills in their own section ──────────────────────────────────────────────────
yaml = draft["ontology_yaml"]
entity = (f"\n  SmokeQuote:\n    owner: {dept}\n    has:\n"
          f"      quote_id: {{type: string, required: true, doc: \"报价单号\"}}\n"
          f"      discount_pct: {{type: double, doc: \"折扣，百分比\"}}\n")
verbs = (f"\n  - sig:    \"offer_smoke_quote(subject: {doer}, object: SmokeQuote)\"\n"
         f"    owner:  {dept}\n    act:    communicative\n    guard:  \"discount_pct <= 15\"\n"
         f"    effect: \"向客户报价；超过 15% 要负责人批\"\n")
if doer != head:
    verbs += (f"\n  - sig:    \"approve_smoke_quote(subject: {head}, object: SmokeQuote)\"\n"
              f"    owner:  {dept}\n    act:    institutional\n"
              f"    guard:  \"discount_pct <= 30\"\n    effect: \"批准折扣\"\n")
edited = yaml.replace("\nverbs:", entity + "\nverbs:", 1).rstrip("\n") + "\n" + verbs

status, saved = call("PUT", f"/v1/orgs/{org}/ontology/draft", lead,
                     {"ontology_yaml": edited, "base_revision": draft["revision"]})
need("负责人改自己部门：新增报价单和两个动作", status == 200,
     saved if status != 200 else [f"{c['change']} {c['kind']} {c['name']}"
                                  for c in saved["changes"]])

# ── 3. ...and is refused outside it ─────────────────────────────────────────────────────────
trespass = edited.replace(
    '      employee_id: {type: string, required: true, doc: "员工编号"}',
    '      employee_id: {type: string, required: true, doc: "员工编号"}\n'
    '      salary: {type: double, doc: "工资"}', 1)
status, refused = call("PUT", f"/v1/orgs/{org}/ontology/draft", lead,
                       {"ontology_yaml": trespass, "base_revision": saved["revision"]})
step("负责人改组织骨架（给 Employee 加工资字段）被拒", status == 403,
     refused.get("detail", refused) if isinstance(refused, dict) else refused)

# ── 4. a stale save does not overwrite ──────────────────────────────────────────────────────
status, stale = call("PUT", f"/v1/orgs/{org}/ontology/draft", lead,
                     {"ontology_yaml": edited, "base_revision": draft["revision"]})
step("拿旧版本保存被拒（防止互相覆盖）", status == 409,
     stale.get("detail", stale) if isinstance(stale, dict) else stale)

# ── 5. publish ──────────────────────────────────────────────────────────────────────────────
status, _ = call("POST", f"/v1/orgs/{org}/ontology/publish", lead, {"version": "v1"})
step("部门负责人不能发布", status == 403)
status, pub = call("POST", f"/v1/orgs/{org}/ontology/publish", admin, {"version": "v1"})
need("管理员发布 v1", status == 200, pub if status != 200 else "")

# ── 6. what an agent does, with a read-only agent token ─────────────────────────────────────
status, issued = call("POST", f"/v1/orgs/{org}/members", admin,
                      {"department": "agent", "label": "冒烟测试 agent"})
need("发 agent 令牌（只读）", status == 201, issued if status != 201 else "")
bot = issued["token"]
status, _ = call("GET", f"/v1/orgs/{org}/ontology", bot)
step("agent 令牌能读已发布版本", status == 200)
status, _ = call("POST", f"/v1/orgs/{org}/ontology/publish", bot, {"version": "v9"})
step("agent 令牌不能发布", status == 403)

status, contract = call("GET", f"/v1/orgs/{org}/ontology/roles/{doer}", bot)
step(f"agent 读角色 {doer} 能做什么", status == 200, contract if status != 200 else {
    "能做": [a["action"] for a in contract["may_do"]],
    "不能做": [a["action"] for a in contract["may_not_do"]],
})


def check(values: dict[str, Any], want: str, title: str) -> None:
    status, out = call("POST", f"/v1/orgs/{org}/ontology/check", bot,
                       {"role": doer, "action": "offer_smoke_quote", "values": values})
    ok = status == 200 and out.get("verdict") == want
    shown = out if status != 200 else {k: out[k] for k in ("verdict", "reasons", "needs",
                                                           "alternatives") if out.get(k)}
    step(title, ok, shown)


check({"discount_pct": 10}, "allowed", f"{doer} 报 10% 折扣 → 允许")
check({"discount_pct": 20}, "refused", f"{doer} 报 20% 折扣 → 拒绝，并指出谁能批")
check({}, "incomplete", f"{doer} 报价但没给折扣 → 信息不全，不放行")

verdict = "全部通过" if not failed else f"{len(failed)} 项没通过：" + "、".join(failed)
print(f"\n组织 {org}，{verdict}")
sys.exit(1 if failed else 0)
