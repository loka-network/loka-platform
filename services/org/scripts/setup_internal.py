"""Set up the internal organisation: five roles, a first set of permissions each, published.

    python3 services/org/scripts/setup_internal.py        # localhost:8200, org "internal"
    python3 services/org/scripts/setup_internal.py http://host:8200 my-org

Standard library only. Prints the administrator token and an agent token once — keep them.
Department heads are not issued here: each team fills in its own head later with
POST /v1/orgs/{org}/members, and from then on only that person edits that role.

Each role's first permissions come from one sentence below, through the model, as a proposal
that this script confirms on the administrator's behalf. A role whose proposal fails is left
empty and reported; the rest are still published.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from typing import Any

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8200").rstrip("/")
ORG = sys.argv[2] if len(sys.argv) > 2 else "internal"

ROLES = [
    ("ops", "运营", "Operator",
     "运营负责活动和内容：可以创建和发布活动、发布内容、给用户发通知。"
     "单个活动预算超过 50000 元不能自己发布，要先审批。"),
    ("financing", "融资", "Financier",
     "融资负责对接投资人：可以登记投资人、给投资人发送项目介绍、安排会议。"
     "投资人没有签保密协议时，不能发送财务数据。"),
    ("sales", "销售", "Salesperson",
     "销售负责客户：可以登记和跟进客户、给客户报价，报价折扣不超过 15%。"
     "客户信用分低于 60 时不能签合同。"),
    ("rnd", "研发", "Engineer",
     "研发负责产品开发：可以评估需求、排期、提交代码、发布版本。"
     "还有未解决的阻塞问题时不能发布上线。"),
    ("recruiting", "招聘", "Recruiter",
     "招聘负责招人：可以发布职位、筛选简历、安排面试、发 offer。"
     "候选人背景调查没通过时不能发 offer。"),
]


def call(method: str, path: str, token: str | None = None,
         body: dict[str, Any] | None = None) -> tuple[int, Any]:
    req = urllib.request.Request(BASE + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None)
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, raw.decode(errors="replace")


def die(msg: str, detail: Any = "") -> None:
    print(f"❌ {msg}\n   {detail}")
    sys.exit(1)


status, created = call("POST", "/v1/orgs", body={"name": "公司内部", "org_id": ORG})
if status != 201:
    die(f"建组织 {ORG} 失败（已存在就换个名字：脚本第二个参数）", created)
admin = created["admin_token"]
print(f"✅ 建组织 {ORG}")

departments = [{"code": c, "name": n, "roles": [{"code": r, "name": n, "head": True}]}
               for c, n, r, _ in ROLES]
status, draft = call("POST", f"/v1/orgs/{ORG}/ontology/generate", admin,
                     {"departments": departments})
if status != 201:
    die("生成 5 个角色失败", draft)
print("✅ 5 个角色：" + "、".join(f"{n}（{r}）" for _, n, r, _ in ROLES))

empty: list[str] = []
for code, name, _role, sentence in ROLES:
    print(f"\n… {name}：模型生成权限中（几十秒）")
    status, p = call("POST", f"/v1/orgs/{ORG}/ontology/sections/{code}/propose", admin,
                     {"description": sentence})
    if status != 200:
        print(f"⚠️  {name} 生成失败，先留空：{p}")
        empty.append(name)
        continue
    status, saved = call("PUT", f"/v1/orgs/{ORG}/ontology/draft", admin,
                         {"ontology_yaml": p["proposal_yaml"],
                          "base_revision": p["base_revision"]})
    if status != 200:
        print(f"⚠️  {name} 写入失败，先留空：{saved}")
        empty.append(name)
        continue
    print(f"✅ {name}：" + "，".join(f"{c['change']} {c['kind']} {c['name']}"
                                    for c in p["changes"]))
    for n in p["notes"]:
        print(f"   注：{n}")

status, pub = call("POST", f"/v1/orgs/{ORG}/ontology/publish", admin, {})
if status != 200:
    die("发布失败", pub)
print(f"\n✅ 发布 {pub['version']}")

status, issued = call("POST", f"/v1/orgs/{ORG}/members", admin,
                      {"department": "agent", "label": "分身系统"})
if status != 201:
    die("发 agent 令牌失败", issued)

print("\n══════════ 每个角色现在的权限 ══════════")
for _code, name, role, _ in ROLES:
    _, c = call("GET", f"/v1/orgs/{ORG}/ontology/roles/{role}", issued["token"])
    print(f"\n【{name}】{role}")
    for a in c.get("may_do", []):
        cond = f"（条件：{a['guard']}）" if a["guard"] else ""
        print(f"  能做  {a['action']}{cond}  {a['effect']}")
    for n in c.get("norms", []):
        print(f"  红线  {n['name']}：{n['why'] or n['when']}")

print(f"""
══════════ 交给对方 ══════════
服务地址     {BASE}
组织 id      {ORG}
角色代码     {', '.join(r for _, _, r, _ in ROLES)}
部门代码     {', '.join(c for c, _, _, _ in ROLES)}
agent 令牌   {issued['token']}      ← 给分身系统，只读

══════════ 自己留着，别外传 ══════════
管理员令牌   {admin}      ← 登记负责人、发布都要用
""")
if empty:
    print("没生成出来的角色：" + "、".join(empty) + "。可以用 sections/{部门}/propose 再试一次。")
