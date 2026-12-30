# Twin Backend 接口文档 v0.1

> 分身猜一件事 → 当场把猜测锁死 → 到期自己去对账 → 把对错记进自己的战绩。
> 这个服务就是那本账。

**本文档里所有响应都是从真实服务上跑出来的，不是手写的示例。**

---

## 一、先跑起来

### 最快：不要数据库、不要模型

```bash
cd services/twin
pip install -e .
uvicorn loka_twin.app:app --port 8100
curl localhost:8100/health
```

```json
{
  "status": "ok",
  "version": "0.1.0",
  "store": "MemoryStore",
  "judge_backend": "stub",
  "judge_model": "stub",
  "overdue_unsettled": 0
}
```

**`store: MemoryStore` = 重启就全没了。`judge_backend: stub` = 判断是假的。**
前端可以照着开发，因为接口形状是真的。

### 带数据库

```bash
docker compose -f infra/docker-compose.yml up -d postgres twin
```

建表是服务启动时自动做的（`loka_twin/migrations/001_init.sql`，随包一起安装），不用手动跑。

### 接上模型

```bash
LOKA_LLM_BASE_URL=http://模型机:8000/v1 \
LOKA_LLM_MODEL_JUDGE=Qwen3-4B \
uvicorn loka_twin.app:app --port 8100
```

`/health` 里的 `judge_backend` 会变成 `chat`。**不改一行代码。**

### 环境变量一共就这几个

| 变量 | 不设会怎样 |
|---|---|
| `LOKA_TWIN_DSN` | 用内存，重启丢数据 |
| `LOKA_LLM_BASE_URL` | 用 stub，判断是假的 |
| `LOKA_LLM_MODEL_JUDGE` | 回落到 `LOKA_LLM_MODEL`，再回落到 `Qwen3-4B` |
| `LOKA_LLM_API_KEY` | 用 `EMPTY`（vLLM 不校验） |
| `LOKA_NOSTR_RELAYS` | relay 列表为空；v1 本来也不广播 |

---

## 二、四个概念，大白话

| 词 | 是什么 |
|---|---|
| **context 情境** | 用户电脑上压出来的几百字。原始文件和 diff 不上传。 |
| **judgment 判断** | 分身的一次猜测。**不管说没说出口，都会被锁死。** |
| **seal 封存** | 猜测的哈希（加了随机盐）。防止它事后改口。 |
| **settlement 对账** | 到期去看猜对没有。**没对账的过期条目必须为零。** |

### ⚠️ 最容易误会的一点

> **「它想了 48 次，只说了 1 次」——那 48 次全都是 judgment，全都锁死了，全都会对账。**
> **说出口只是其中一个字段 `spoke: true`。**

前端那个「今天我还想了 47 次没说出口」，数据就是 `spoke: false` 的 judgment。

---

## 三、接口清单

| 方法 | 路径 | 干什么 | 前端用在哪 |
|---|---|---|---|
| GET | `/health` | 服务状态 | 运维 |
| POST | `/v1/twins` | 创建分身（出密钥+猜本体） | 注册页 |
| GET | `/v1/twins/{id}` | 分身信息、冷启动状态 | 首页顶部 |
| POST | `/v1/twins/{id}/grants` | 授权一个范围 | 授权页 |
| GET | `/v1/twins/{id}/grants` | 看已授权 | 设置页 |
| GET | `/v1/twins/{id}/ontology` | 它猜你是什么结构 | **第 15 天确认页** |
| PUT | `/v1/twins/{id}/ontology` | 用户改两行 | 同上 |
| POST | `/v1/contexts` | **整条流水线** | 端上 observer |
| GET | `/v1/twins/{id}/today` | 今天说了什么 | **主屏** |
| GET | `/v1/twins/{id}/thoughts` | 憋着没说的 | **主屏折叠区** |
| GET | `/v1/judgments/{id}` | 一条判断详情 | 展开"为什么" |
| POST | `/v1/judgments/{id}/settle` | 对账 | 到期卡片 |
| POST | `/v1/twins/{id}/settle-run` | 跑一轮对账 | 定时任务 |
| GET | `/v1/twins/{id}/record` | 战绩 + 校准曲线 | **战绩页** |
| GET | `/v1/twins/{id}/asks` | 它想问你的 | 卡片 |
| POST | `/v1/asks/{id}/answer` | 回答它 | 卡片按钮 |
| POST | `/v1/twins/{id}/roles/resolve` | 确认/否认新角色 | 弹窗 |
| GET | `/v1/twins/{id}/usage` | 花了多少 | 账单页 |
| POST | `/v1/judgments/{id}/anchor` | 记录发布位置 | v1 不用 |

交互式文档：服务起来后开 `http://localhost:8100/docs`。

---

## 四、逐个接口

### 1. 创建分身

```http
POST /v1/twins
{ "display_name": "小张", "cold_start_days": 14 }
```

```json
{
  "twin_id": "twin_602ed5f9",
  "display_name": "小张",
  "identity": {
    "nostr_pubkey": "d103fcc46c90fa45866819d9cd023c6ea921ea7c9a967f9d8bc4251b4bda1de9",
    "npub": "npub16yple3rvjraytpngr8vu6q3ud65jr6nun2t8l8vtcsj3kj76rh5srnmh49",
    "eth_address": "0xA24FaA309ad6ab6545Ce5754BE7999aB77B5c6Bf",
    "chain_id": null,
    "key_custody": "managed",
    "wallet_state": "created"
  },
  "ontology_version": 1,
  "cold_start_days": 14
}
```

**关于地址：**
- **一把 secp256k1 私钥，同时导出 nostr 公钥和以太坊地址。** 不是两套密钥。
- **私钥不返回，前端也绝不存。** `key_custody: managed` 表示服务端托管，以后换 MPC 只改这个值。
- `chain_id: null` = v1 不绑链。`wallet_state: created` = 建好了但没启用。
- `seed` 参数只用于 demo（给定 seed 出固定地址），生产不要传。

**创建时同时做了一件事：给了它一份猜出来的 ontology（4 个角色 + 2 条规矩）。用户不填表。**

---

### 2. 授权 —— ⚠️ 必须和登录、签名分开

```http
POST /v1/twins/twin_602ed5f9/grants
{ "scope": "work_dir", "granted": true }
```

```json
{
  "twin_id": "twin_602ed5f9",
  "grants": [
    { "scope": "work_dir", "granted_at": "2026-11-05T07:58:25.887586Z", "revoked_at": null },
    { "scope": "git",      "granted_at": "2026-11-05T07:58:25.898317Z", "revoked_at": null }
  ]
}
```

> **白皮书明确要求：账户登录、资料授权、资产签名是三个不同动作，注册不自动开放资料也不自动允许交易。**
> **前端不要做成"一次授权全开"。一次一个 scope。**

常用 scope：`work_dir` `git` `calendar` `sign`

---

### 3. 看它猜的本体 —— 第 15 天那一屏

```http
GET /v1/twins/twin_602ed5f9/ontology
```

```json
{
  "version": 1,
  "source": "guessed",
  "roles": [
    { "id": "explorer",  "label": "想试新东西的",   "stance": "还有希望",     "loud_when": "刚读完一篇好论文" },
    { "id": "executor",  "label": "想跑完手上的",   "stance": "不想承认白费", "loud_when": "已经投进去之后" },
    { "id": "skeptic",   "label": "觉得这事不行的", "stance": "早该停了",     "loud_when": "投得越多声音越小" },
    { "id": "publisher", "label": "要凑出论文的",   "stance": "得有东西能写", "loud_when": "临近 deadline" }
  ],
  "rules": [
    { "id": "r1", "text": "投入超过两周，怀疑者的声音必须被放大",
      "check": { "question": "这件事投入超过两周了吗？" } }
  ],
  "permissions": {
    "can_read":  ["~/work/**", "git", "calendar"],
    "cannot_do": ["替我回消息", "对外接单", "动钱"]
  }
}
```

**前端怎么画：**

```
看了你两周，我觉得你身上有四个不太一样的劲儿：
  · 想试新东西的    刚读完一篇好论文时最强     ← label + loud_when
  · 想做完手上的    已经投进去之后
  · 觉得这事不行的  投得越多声音越小
  · 要凑出论文的    临近 deadline
准吗？   [挺准的]  [改一改]  [不太对]
```

> **界面上一个字都不要出现 "ontology"、"角色配置"、"权限管理"。**
> **`source: "guessed"` 就是告诉你：这是猜的，得让用户点头。**

点「改一改」才出编辑框，改完 `PUT` 回来，`source` 变 `user_edited`，`version` +1。

**版本永远只增不改**——因为每条判断都记了它是从哪一版出的题。

---

### 4. ★ POST /v1/contexts —— 整条流水线

**端上的 observer 调这一个接口，里面跑完 6 步：出题 → 判断 → 校准 → 决定说不说 → 封存 → 入库。**

```http
POST /v1/contexts
{
  "twin_id": "twin_602ed5f9",
  "state_text": "老张，ML 研究员。14:30 起了第 41 组实验。configs/train.yaml 今天改了 7 次，全是超参。model.py 和 assumption 注释没动。项目已投入 21 天。前 40 组里有 9 组同样开头，其中 8 组最终没进论文。",
  "features": {
    "edits_today": 7,
    "days_invested": 21,
    "basis": "前 40 组里这样开头的 9 组，8 组没进论文",
    "no_intervention": "他会继续跑到第 50 组"
  },
  "trigger": "run_started"
}
```

**`features` 里有两个字段会被直接用上，别漏：**
- `basis` → 进它说的那句话（"依据是……"）
- `no_intervention` → 不介入基线，算账单要用

**响应（它决定开口的情况）：**

```json
{
  "context_id": "ctx_68a00579",
  "judgment_id": "j_39f00559d8",
  "domain": "判断一件事会不会白做",
  "conclusion": "这件事做完不会被用上",
  "confidence": 0.6584,
  "confidence_raw": 0.6584,
  "confidence_state": "provisional",
  "spoke": true,
  "tone": "ask",
  "silence_reason": null,
  "utterance": "这件事做完不会被用上，是吗？我押七成。依据是前 40 组里这样开头的 9 组，8 组没进论文。12 月 05 日到期，到时候你打我脸。（我还在学怎么估自己的把握，这个数先别太当真。）",
  "seal_hash": "ac094cd48de0152f29b78ab464f4d615c934093606930bcc64300016b2beef1d",
  "due_at": "2026-12-05T07:58:25.957049Z",
  "ontology_version": 1,
  "judge_backend": "stub",
  "questions": [ ... ]
}
```

**响应（它决定憋着的情况）：**

```json
{
  "spoke": false,
  "tone": "silent",
  "silence_reason": "就算说对了，也不值得打断你",
  "utterance": null,
  "seal_hash": "ac094cd4...",      ← 照样锁死
  "confidence": 0.3307
}
```

#### 口吻是怎么定的

| 把握 | tone | 前端 |
|---|---|---|
| ≥ 0.93 | `assert` | 直接说，陈述句 |
| 0.60 – 0.93 | `ask` | 问句，带问号 |
| < 0.60 | `silent` | 不推送，只进折叠区 |

**另外三种一律 `silent`，`silence_reason` 会说是哪一种：**
- 冷启动期内 → `"还在看，没到开口的时候"`
- 今天已说满 `daily_speak_cap` → `"今天已经打扰你 3 次了，这条留着"`
- 值不值得打断 < 0.5 → `"就算说对了，也不值得打断你"`

> **频率不是定时器，是门槛。** 用户调"多久说一次"，调的是这几个阈值，不是 interval。

#### `questions` 字段 —— ★ 这里能看出 ontology 到底起了什么作用

```json
[
  { "id": "rule_r1", "text": "这件事投入超过两周了吗？",
    "options": ["是","否","说不清"], "from": "rule:r1",
    "rule_text": "投入超过两周，怀疑者的声音必须被放大" },

  { "id": "why", "text": "他为什么还在做这件事？",
    "options": ["还有希望","不想承认白费","早该停了","得有东西能写","说不清"],
    "option_role_ids": ["explorer","executor","skeptic","publisher"],
    "from": "roles:explorer,executor,skeptic,publisher" },

  { "id": "useful", "text": "这件事做完会被用上吗？",
    "options": ["会","不会","说不清"], "from": "bank" },

  { "id": "worth", "type": "score", "text": "现在打断他，值不值得？",
    "options": ["不值","一般","值","非常值","说不清"], "ordered": 4, "from": "bank" },

  { "id": "avoiding", "type": "open_choice", "text": "他在躲什么？",
    "options": null, "from": "model" }
]
```

`from` 有四种，**意思完全不同**：

| `from` | 选项哪来的 | 用户能改吗 |
|---|---|---|
| `roles:...` | **用户的角色表** | ✅ 改角色，选项就变 |
| `rule:r1` | 用户给自己定的规矩 | ✅ 删规矩，这题就不问了 |
| `bank` | 产品写死的 | ❌ 不能动 |
| `model` | **模型自己现造的** | 高频的会沉淀成新角色 |

**所有封闭题最后一个选项永远是「说不清」**——不留这个，模型会被逼着编一个理由说给用户听。

---

### 5. 主屏：今天

```http
GET /v1/twins/twin_602ed5f9/today
```

```json
{
  "date": "2026-11-05",
  "said": [
    { "judgment_id": "j_39f00559d8", "at": "...", "tone": "ask",
      "text": "这件事做完不会被用上，是吗？我押七成。……",
      "confidence": 0.6584, "confidence_state": "provisional",
      "due_at": "2026-12-05T07:58:25Z", "seal_hash": "ac094cd4..." }
  ],
  "thought_but_held": 6,
  "open_asks": [],
  "pending_roles": []
}
```

**`thought_but_held: 6` 就是那行「今天我还想了 6 次，没说出口」。**

> **这一行是整个产品的灵魂，别省。**
> 只显示"说了 1 条" = 推送机器人。
> 显示"想了 7 次说了 1 条" = 有分寸的同事。

---

### 6. 折叠区：憋着的

```http
GET /v1/twins/twin_602ed5f9/thoughts?days=1
```

```json
{
  "count": 6,
  "thoughts": [
    { "judgment_id": "j_...", "at": "...", "conclusion": "这件事做完不会被用上",
      "confidence": 0.44, "held_because": "把握只有 44%，不够说出口",
      "seal_hash": "...", "due_at": "..." },
    { "conclusion": "这件事做完不会被用上", "confidence": 0.10,
      "held_because": "把握只有 10%，不够说出口" },
    { "conclusion": "这件事做完不会被用上", "confidence": 0.71,
      "held_because": "值不值得打断你，我拿不准" }
  ]
}
```

**注意：这些也有 `seal_hash` 和 `due_at`——它们也会对账。**
这是校准数据的主要来源，尤其在冷启动那两周。

---

### 7. 判断详情 + 封存核验

```http
GET /v1/judgments/j_39f00559d8?reveal=true
```

`reveal=true` 会多返回 `seal_salt` 和 `sealed_payload`。**任何人都能自己验：**

```python
import hashlib, json
body = json.dumps(sealed_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
assert hashlib.sha256((seal_salt + body).encode()).hexdigest() == seal_hash
```

实测：原样一致 ✅ ；把 `confidence` 改成 0.99 后立刻对不上 ❌

> **这就是"它不能事后改口"的物理保证。** 数据库那边还有一层：`judgments` 表上有触发器，UPDATE 和 DELETE 直接抛异常。

---

### 8. 对账

```http
POST /v1/judgments/j_39f00559d8/settle
{ "correct": true, "evidence": "30 天后没有出现在论文里" }
```

同一条重复对账返回 **409**。

**三种结果，别混：**

| `outcome` | `correct` | 什么时候 |
|---|---|---|
| `passed` | `true` / `false` | 查到了，能下结论 |
| `needs_evidence` | `null` | 到期 7 天还没拿到证据 |
| `withdrawn` | `null` | 这个问题不成立了 |

> **查不了 ≠ 猜错了。** `needs_evidence` 和 `withdrawn` 都不进校准曲线。

#### 定时任务

```http
POST /v1/twins/{id}/settle-run
```

```json
{ "due": 3, "asked": 2, "marked_needs_evidence": 1, "overdue_unsettled": 0 }
```

**`overdue_unsettled` 跑完必须是 0。** 建议每天跑一次。

---

### 9. 战绩

```http
GET /v1/twins/twin_602ed5f9/record
```

```json
{
  "domains": [
    { "domain": "判断一件事会不会白做",
      "judged": 9, "settled": 1, "correct": 1, "hit_rate": 1.0,
      "ece": 0.34, "calibration_state": "provisional", "curve": [],
      "qualified_to_advise": false,
      "threshold": { "min_settled": 50, "max_ece": 0.08 } }
  ],
  "overdue_unsettled": 0
}
```

- **战绩按领域分开算，没有总分。** "它准不准"这个问题必须带领域。
- `calibration_state`：`provisional`（样本 < 30）→ `calibrated`
- `qualified_to_advise`：够不够格给别人当顾问（≥50 条对账 且 ECE ≤ 0.08）
- `curve`：校准曲线，`[{lo, hi, y, n}]`，前端可以画成"它说 0.7 的时候实际 0.67"

---

### 10. 它主动问你

```http
GET /v1/twins/{id}/asks
POST /v1/asks/{ask_id}/answer   { "answer": "你猜错了" }
```

到期对账时它会自动生成一条 ask：

```json
{ "ask_id": "ask_...", "judgment_id": "j_...",
  "question": "这件事做完不会被用上——我猜对了吗？",
  "options": ["你猜对了", "你猜错了", "还说不好"],
  "reason": "30 天内是否被用于论文、下一步实验或汇报" }
```

**回答「你猜对了/你猜错了」会自动完成对账**，返回里带 `settlement`。

**前端四条规矩：**
1. 永远用按钮，不要输入框
2. `reason` 一定要显示——告诉用户它为什么问
3. 永远留一个拒绝选项
4. 一天最多弹一次

---

### 11. 新角色回流

当模型自己造的某个选项被选中 ≥5 次，`today` 的 `pending_roles` 会出现：

```json
{ "option_text": "怕承认自己错了", "hit_count": 6,
  "question": "我发现你身上还有一个我之前没数到的劲儿：「怕承认自己错了」。要记下来吗？" }
```

```http
POST /v1/twins/{id}/roles/resolve
{ "option_text": "怕承认自己错了", "role_id": "afraid" }    ← 接受
{ "option_text": "怕承认自己错了", "role_id": null }        ← 拒绝，以后不再问
```

接受后 ontology 版本 +1，**下一次出题这个选项就在里面了**（测试里验证过）。

> **这是整个产品里唯一会修改 ontology 的路径。用户体验到的只是"点了个头"。**

---

### 12. 用量

```http
GET /v1/twins/{id}/usage
```

```json
{ "calls": 9, "tokens_in": 378, "tokens_out": 0, "amount": 0.0 }
```

**输入输出 token 分开记**（白皮书要求）。这张表从第一天就记，因为补不回来。

---

## 五、前端三屏对应关系

```
┌─ 主屏 ────────────────────────┐
│  GET /v1/twins/{id}           │ ← 顶部：名字、冷启动状态
│  GET /v1/twins/{id}/today     │ ← said[] 画卡片
│                               │ ← thought_but_held 画折叠行 ★
│                               │ ← open_asks 画问句卡片
│                               │ ← pending_roles 画弹窗
└───────────────────────────────┘
         ↓ 点开折叠行
┌─ 折叠区 ──────────────────────┐
│  GET /v1/twins/{id}/thoughts  │ ← 它憋着的那些 + held_because
└───────────────────────────────┘
         ↓ 点某条卡片的"为什么"
┌─ 详情 ────────────────────────┐
│  GET /v1/judgments/{id}       │ ← questions + results + seal
└───────────────────────────────┘

┌─ 战绩页 ──────────────────────┐
│  GET /v1/twins/{id}/record    │ ← 按领域；curve 画校准图
└───────────────────────────────┘
```

---

## 六、现在是 stub，这意味着什么

**`judge_backend: "stub"` 的时候：**

| 真的 | 假的 |
|---|---|
| ✅ 接口形状 | ❌ 把握度的数值 |
| ✅ 出题逻辑（ontology 真的在驱动） | ❌ 它选了哪个选项 |
| ✅ 阈值分流、封存、对账、校准算法 | ❌ 结论对不对 |
| ✅ 地址、密钥、哈希 | |

**前端照着开发没问题。** 接上模型之后，接口一个字段都不会变。

另外：`confidence_state` 在样本不够 30 条之前都是 `provisional`，**那句话会自动带上「我还在学怎么估自己的把握，这个数先别太当真」**。这个提示前端别去掉。

---

## 七、v1 没做的（都是故意的）

| 没做 | 为什么 |
|---|---|
| **分身不做事** | 白皮书里有"执行系统"。一旦它能动手，`permissions` 就从展示变成必须强制校验，安全等级完全不同。**要产品拍板。** |
| **不往 nostr 广播** | 现在还没有"别人"需要验证。密钥已经生成、每条判断都带着、`anchor` 接口已经留好。 |
| **裁决用代码不用模型** | 客观题（"进没进论文"）代码查得准、免费、可复现。等到条件变主观，再上第三个模型。 |
| **不接平台 ontology 服务** | 那边建的是领域本体（概念/关系/属性 + CΩ 校验），这边是一个人的四张表。形状不同，硬接是错的。版本管理的规矩照搬了。 |
| **没有向量库** | 模型吃的是几百字情境，不是检索结果。"改了 7 次"是 SQL 数出来的。等用户开始问"我上个月说的那个想法"再做。 |

---

## 八、自检

```bash
cd services/twin
pytest tests -q        # 33 passed
```

其中四条是底线，挂了就别部署：

- `test_eip55_matches_the_spec_examples` — 地址算错 = 钱打错
- `test_editing_a_role_changes_what_is_asked` — 挂了说明 ontology 是摆设
- `test_calibration_lowers_ece` — 挂了说明校准没用
- `test_no_commitment_comes_due_without_a_mark_against_it` — 挂了说明账是假的

## Delegated event receipts and owner reports

POST /v1/open/twin/events requires twin:events:write. The OAuth grant
determines the destination and the client. A successful response includes
record_id and twin_id. HTTP 503 means storage could not be confirmed.
Partner records use speaker=partner and do not enter owner fact extraction.
Only the lokaworld client submitting simulation_report receives the
world_report channel. Other client events use oauth_event.

GET /v1/scout/oauth-apps/reports requires a personal owner session. It
returns twin_id and up to ten World reports from the latest 200 records
of the owner's current Twin, newest first. Each entry contains record_id,
created_at and text. No caller-supplied subject is accepted. Existing
reports remain available to the owner after a grant is revoked. Historical
records lacking partner provenance are excluded.
