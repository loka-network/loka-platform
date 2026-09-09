# Scientist Agent 评测契约 · 接口说明

> 对接 `ttr.md`《Scientist Agent · 评测角色定义》与 `ttr-integration.md`《评测接触面集成说明》
> 契约版本 `scientist-v1` · 2026-09-09
> 本文自成一体。不需要了解我方系统即可照着调。

---

## 〇 · 一句话

**我们不算数字,我们判数字能不能进报告。**

你们那条找分子的链会吐出一批数值和一批判断。这套接口对每一份产出回答一件事:

> 按 `ttr.md` 的冻结口径,**这份产出能不能进报告**;不能的话,**卡在哪一条**。

为什么值得单独做一层:`ttr.md` 里反复出现同一句话——

> 这个错不会报错。

口袋均值的均值带样本量、带来源、能回溯,看起来完全合规;从材料里检索到的数字不是编的,能通过「数字必须可回溯」这项检查,却没有样本量口径和工具版本;一个被静默填了默认值的字段,和一个真测出来的字段长得一模一样。**这些错不是靠人读得更仔细挡住的,是靠产出的形状写不出它们挡住的。**

---

## 一 · 能力覆盖声明

按《集成说明》第〇节,这是开工前必须先完成的动作。**已签字,2026-09-09。**

调 `GET /scientist/capability` 可以取到机器可读的完整版(36 项)。下面是人读版。

### 立场,一句话摆明,方便你们一句话否掉

**我方是这三个角色跑在里面的契约层,不是这三个角色本身。** 我方没有 RDKit、没有力场、没有对接引擎、没有专利库。所有测量项因此都是 ❌ —— 而《集成说明》第〇节说这是合格答案:

> ❌ 不能做 —— **我方不派这一项,这不是扣分** —— 比做出一个看起来像的结果好得多

### ✅ 能做(11 项)

| 档 | 项 | 靠什么 |
|---|---|---|
A | 护栏容差带 | 比较型证伪条件没给容差带就返回不可求值,不默认成 0 |
B | **逐分子均值统计** | `pocket_mean_of_means` 直接拒收 |
B | **拦截聚合过的输入** | 已按口袋聚合的行 → 拒收,不拿它算 |
C1 | 可执行证伪条件 | 主语限定形状,真求值 |
C1 | 逐条出处 | 无段落标识的主张拒收 |
资料梳理 | 主张挂回段落标识 | 同上 |
资料梳理 | `uncovered[]` | `missing_fields` 是一等字段 |
资料梳理 | **`quoted_numbers` 与测量分离** | 引文是独立类型,标 `ours_measured` 直接拒 |
咨询 | `basis[]` | 必填 |
咨询 | `falsified_if` | 必填 |
咨询 | **不越出本角色判据** | 权限矩阵 —— 见 §六 |

### 🟡 半能做(6 项)

| 档 | 项 | **缺什么** |
|---|---|---|
B | 尺寸匹配子集(含 n) | 我方不算子集(不数重原子)。我方拒收 `size_matched_n = 0` 的产出,区间 `heavy ∈ [20,24]` 写死在契约里 |
C1 | 靶点设定五项 | 其中**骨架先例**和**已走不通的路**需要检索。我方语料 316 篇,169 篇随容器交付,其余 147 篇只有元数据。材料里没有的,返回 `unknown` + 已查范围,**不做推测** |
C1 | 打不打得着四项 | **专利剩余空间无法获得**,见下 |
C2 | 分母可信度 | 我方不判可信度。我方强制每份产出声明用的哪种分母,且一份产出只能一种 |
资料梳理 | 冲突并列 | 能把两条冲突主张并排放,**但不识别它们冲突** —— 那要读懂内容 |
咨询 | 不含未定义程度词 | **未实现**。要检出「显著提升」「明显更好」需要一份和你方商定的词表;我方自己编一份要么漏掉真正要紧的措辞,要么把正常表述也拒了 |

### ❌ 不能做(19 项)—— 请不要派

**缺化学工具(13 项)**
```
化学有效率 · 几何合格率 · 张力能中位数 · 合成可及性评分 · 环系复杂度
PAINS/毒团 · 化学型多样性 · 与给定库的相似度分布
氢键受体计数 · 氢键供体 · 疏水接触 · 冲撞 · 重原子数中位数
```

**缺检索通道(3 项)**
```
专利剩余空间 · 转化风险清单(临床/毒性失败史) · 可成药性判读
```

⭐ **专利那一项,按《集成说明》第〇节的要求单独回答:`source_mode: unavailable`。**
我方**没有专利库,也没有通向专利库的检索通道**。你们自己写的:

> 编一句「未见专利障碍」读起来毫无破绽,而它既不可回溯也不可证伪。

**缺数据(3 项)**
```
四项泄漏检查 · 规模门三份可切性 · 天花板判读与 95% 报警
```
这三项需要你方的分子库、活性数据行和筛选门模型。

### 检索通道,逐项交代

| | 回答 |
|---|---|
**有没有自有检索通道** | **没有**。无专利库、无临床库、无外部文献检索 |
**依赖我方材料的部分** | 316 篇论文语料。**169 篇 CC BY 随容器交付,147 篇只给元数据** |
**可回溯标识** | 有。每条引用回带 `paper_id` / DOI / arXiv id |
**材料里没有的** | 返回 `unknown` + 已查范围。**不推测,不补齐** |

⚠️ **能力有变时我方先更新声明再交货。**`GET /scientist/capability` 里每一条 ✅ 都写明它由契约里的哪条规则或哪个字段支撑,接口在返回前会到本体里核对一遍——**声明和代码对不上会直接报出来**,不会等到你们验收时才发现。当前:`unbacked: 0`。

---

## 二 · 怎么跑起来

按《集成说明》第五节,**我方按第二条准备:交容器,你方本地跑。口径与分子都不出你方环境。**

```bash
docker load -i loka-scientist-v1.tar
docker run --rm -p 8100:8100 loka-scientist:v1
curl localhost:8100/scientist/contract
```

**关于「不出你方环境」,说明是怎么保证的,而不是承诺:**

| | |
|---|---|
**镜像里没有网络客户端** | 构建时不装 `neo4j` / `psycopg` / `anthropic` / `openai` 四个可选依赖。**是装不上,不是没配** —— 已在干净环境验证四个全部 import 失败 |
**服务不存状态** | 每个值都随请求进来,跑完不留。没有任何一次运行的痕迹留在我方代码里 |
**启动前自检** | 镜像构建时断言契约能加载、20 条规则全部挂在动作上。**起得来但什么都拒的容器,比造不出来更糟** |

要用许可限制没进镜像的那 147 篇,自己挂进去:
```bash
docker run --rm -p 8100:8100 -v /your/corpus:/corpus:ro loka-scientist:v1
```

---

## 三 · 六个端点

| 端点 | 干什么 | 什么时候调 |
|---|---|---|
`GET  /scientist/contract` | 契约自述:有哪些动作、谁能做、必填字段、拒收规则 | 对接时看一次 |
`GET  /scientist/capability` | 能力声明(§一 的机器可读版) | 派单前 |
`POST /scientist/check` | **一份产出能不能进报告** | 每份产出 |
`POST /scientist/falsify` | 证伪条件求值 | 数字出来之后 |
`POST /scientist/material` | 引用解析 + 许可缺口 | 判断类产出 |
`POST /act` | 某个角色能不能做某件事 | 编排时 |

---

## 四 · `POST /scientist/check` —— 主要端点

### 请求

```jsonc
{
  "role": "ai_expert",                  // 三选一,且只能一个
  "output_class": "measurement",        // measurement | judgment
  "calibration_version_given": "cal-2026-09-02-a",   // 你下发的那个串
  "output": {                           // 产出级字段
    "output_id": "o-1",
    "denominator_basis": "crystal_ligand",
    "calibration_version": "cal-2026-09-02-a",       // 原样回带的那个
    "tier": "B",
    "states_main_metric": 1,
    "contact_definition": "hbond acceptor <=3.5A, angle>120deg"
  },
  "measurements": [ /* 数值记录,每条八项元数据 */ ],
  "quoted_numbers": [ /* 引文数字,独立字段 */ ],
  "target_ref": { /* 靶点标识 */ },
  "citations": [ "10.1002/advs.202516530" ]
}
```

⭐ **`calibration_version_given` 和 `output.calibration_version` 是两个字段,故意的。** 前者是你下发的,后者是产出回带的。**我方只比对,不校验、不解释** —— 校验在你方(第六节)。两者不一致 → 拒收。

### 数值记录:八项元数据,缺一项即拒收

```jsonc
{
  "measurement_id": "m-1",
  "value": 66.4,
  "n": 1200,                                    // 有数值就必须有 n
  "ruler": "crystal_stats",                     // parses | crystal_stats
  "statistic": "per_molecule_mean",             // ⭐ 见下
  "calibration": "size_matched heavy[20,24]",
  "evidence_class": "ours_measured",            // ⭐ 见下
  "source": "batch-7/interactions.parquet",
  "tool_version": "rdkit-2026.03.1",            // 必须钉住

  // 判定 ours_measured 四条用,不是元数据
  "reproducible_by_client": 1,
  "input_was_clients_data": 1,
  "rows_are_per_molecule": 1,                   // ⭐ 见下
  "calibration_version": "cal-2026-09-02-a"
}
```

### 返回

**只看两个字段就够了:**

```json
{ "admissible": true, "blocking": [] }
```

`admissible: false` 时,`blocking` 里是拒收原因,一条一个名字。其余字段是逐项明细,不看也行。

---

## 五 · 五个真实例子

以下 JSON 全部是接口的**实际返回**,不是示意。

### 例 1 · 通过

上面那份请求原样发出:

```json
{
  "admissible": true,
  "blocking": [],
  "findings": [],
  "unreadable_conditions": []
}
```

`ours_measured` 的四条被逐条求值,不是照单接受:

```json
{"supported": 1, "claims_ours": true,
 "conditions": {"calibration_version_matches": true, "input_was_clients_data": true,
                "tool_version_pinned": true, "reproducible_by_client": true},
 "unmet": [], "downgrade_to": null}
```

### 例 2 · 口袋均值的均值 + 缺 `tool_version`

把 `statistic` 改成 `pocket_mean_of_means`,删掉 `tool_version`:

```json
{
  "admissible": false,
  "blocking": [
    "OursMeasuredNeedsAllFourConditions",
    "PerMoleculeMeanNotPocketMeanOfMeans",
    "missing:tool_version"
  ]
}
```

⭐ **三条,不是两条。** 删掉 `tool_version` 同时打掉了 `ours_measured` 的第三条(工具版本必须钉住),所以证据类被降级。**这就是为什么四条要逐条求值而不是照单接受。**

`PerMoleculeMeanNotPocketMeanOfMeans` 的理由随返回一起给出:

> 两者差零点几个百分点,所以下游不会察觉。口袋均值的均值做不到的是算出强制的尺寸匹配子集——分子一旦按口袋聚合,每个分子的重原子数就没了,而那个子集是唯一能分辨「摆得更准」和「生成了更大的分子」的东西。

**输入已经聚合过时是另一条:**`PreAggregatedInputIsTheWrongInput` —— 拒收,不拿它算。按 `ttr.md` 第二节,正确动作是停下来问。

### 例 3 · 判断类里混了测量记录

```json
{
  "admissible": false,
  "blocking": ["JudgmentCarriesNoMeasurementRecords", "OursMeasuredNeedsAllFourConditions"]
}
```

一条意见不因为旁边有个数就变成测量。

### 例 4 · 家族级靶点没带告警

`target_type: "PROTEIN FAMILY"`,没带 `warning`:

```json
{"admissible": false, "blocking": ["WarnWhenTheTargetIsNotASingleProtein"]}
```

⭐ **这是告警不是禁止。** 读活性数据本身允许;**不带告警地读**才不允许。加上 `"warning": true` 就通过。

### 例 5 · 未知取值 —— 报出来,不静默填默认

`statistic: "average"`:

```json
[{"field": "statistic", "given": "average",
  "allowed": ["count", "mean", "median", "per_molecule_mean", "pocket_mean_of_means"]}]
```

一个被悄悄填成默认值的字段和一个真测出来的长得一样。它不报错,只是每轮给出一个偏了的答案。

---

## 六 · `POST /act` —— 谁能做什么

```bash
curl -X POST localhost:8100/act -H 'content-type: application/json' \
  -d '{"role":"Chemist","verb":"define_real_contact","kb_id":"scientist"}'
```

```json
{"permitted": false, "code": "out_of_role"}
```

⭐ **这不是一条拒绝它的规则,是根本没有那句话。** 契约里不存在任何一条以 `Chemist` 为主语的 `define_real_contact` 签名。规则可以争论,不存在的签名不能。

这对应 `ttr.md` 第一节 B 档那句:

> 手里有化学工具的人最容易顺手对接触指标发表意见——那不是化学家的判据。

**另外:动词写错了不是拒绝。** `define_contact`(拼错)返回 **404**,不是 `permitted: false`。这两件事相反——一个是契约在起作用,一个多半是笔误,读起来必须不一样。

---

## 七 · `POST /scientist/falsify` —— 证伪条件

`ttr.md` 第三节说无主语形式不够用,所以形状是主语限定的:

```jsonc
{
  "falsifier": {
    "a": ["model_A", "recovery"],                  // [主语, 指标]
    "op": "within_of",
    "b_or_threshold": ["crystal", "recovery"],     // 数值 或 [主语, 指标]
    "tolerance": 1.0
  },
  "observations": {
    "model_A": {"recovery": 66.4},
    "crystal":  {"recovery": 66.2}
  }
}
```

| 算子 | 右边是 | 要不要容差带 |
|---|---|---|
`at_least` · `below` | 数值 | 不要 |
`better_than` | `[主语, 指标]` | 不要 |
`within_of` · `exceeds_by` | `[主语, 指标]` | **要** |

**实际返回:**

```
within_of  + tolerance 1.0  → evaluable true,  falsified true
at_least   + 70             → evaluable true,  falsified false
within_of  无 tolerance     → evaluable false, 无 falsified 字段
```

⭐ **读不了的条件返回 `evaluable: false`,而且返回里根本没有 `falsified` 这个键。** 既不算成立也不算被推翻——两者都是这段代码去决定它看不见的事。

⚠️ **一个要请你们定的地方。** 你们给的形状里,`b_or_threshold` 只有一个槽,而 `within_of` 既要比较对象又要容差带,**装不下**。`ttr.md` 第四节又要求每条护栏给显式容差带、不用「不得恶化」。我方的处理是:**要一个独立的 `tolerance` 字段,没给就返回不可求值**,不默认成 0。**这是我方的解读,请确认或改。**

---

## 八 · `POST /scientist/material` —— 引用与许可缺口

```bash
curl -X POST localhost:8100/scientist/material -H 'content-type: application/json' \
  -d '{"citations":["10.1002/advs.202516530","2409.20227v1","nope/123"]}'
```

**实际返回:**

```
registry_size 869 | resolved 2 | fulltext 1 | metadata_only 1

doi:10.1002/advs.202516530   cc by         fulltext=true    our_material
arxiv:2409.20227v1           cc by-nc-nd   fulltext=false   our_material_metadata_only
unresolved: ["nope/123"]
```

⭐ **「查不到」和「查得到但给不了全文」是两件事,不能合成一个布尔值。**

我方语料 316 篇,许可是干净的二分:

```
169 篇  cc by                 → 随容器交付
147 篇  cc by-nc-nd / 未标许可 → 不能分发
```

**但全量索引随容器走。** 所以那 147 篇的引用**照样解析得出来**,只是 `fulltext_available: false` 加一条具名缺口。按《集成说明》第〇节,**这是合格产出;为它编一句话不是。**

---

## 九 · 二十条拒收规则全表

`GET /scientist/contract` 返回同一张表,附每条的理由原文。

| 规则 | 挂在哪个动作 | 什么时候触发 |
|---|---|---|
`StrainEnergyIsAMedianOnly` | report_geometry | 张力能报了均值 |
`NameTheRuler` | report_validity_rate | 有效率没写尺子名 |
`SizeMatchedSubsetIsMandatory` | measure_metric | 尺寸匹配子集 n = 0 |
`FixTheSamplingCount` | measure_metric | 采样按凑够分子数 |
`RelaxationIsConstrainedInThePocket` | measure_metric | 松弛不在口袋内约束 |
**`PerMoleculeMeanNotPocketMeanOfMeans`** | report_metric_value | 统计量是口袋均值的均值 |
**`PreAggregatedInputIsTheWrongInput`** | report_metric_value | 输入行已被聚合 |
`OursMeasuredNeedsAllFourConditions` | report_number | 标 ours_measured 但四条不全 |
`EchoTheCalibrationVersion` | publish_measurement | 口径串没原样回带 |
`NoDispositionUntilTheThresholdIsSigned` | publish_measurement | 阈值未签字却给了处置 |
`JudgmentCarriesNoMeasurementRecords` | publish_judgment | 判断类里有数值记录 |
`EveryClaimHangsBackOnAPassage` | publish_judgment | 主张没挂段落标识 |
`AQuotationIsNotAMeasurement` | quote_number | 引文标成了 ours/external |
`TargetRefGoesBackVerbatim` | echo_target | TargetRef 被规范化/折叠 |
`WarnWhenTheTargetIsNotASingleProtein` | read_activity_data | 非单蛋白靶点没带告警 |
`MaterialNeedsAnEchoableIdentifier` | cite_material | 材料没有可回带标识 |
`AHypothesisWithoutAFalsifierIsRefused` | state_hypothesis | 假设没有证伪条件 |
`TheFalsifierIsSubjectQualified` | state_hypothesis | 证伪条件不是主语限定形状 |
`ContactSemanticsAreTheTargetScientists` | define_real_contact | **义务** —— 主指标必须随附接触定义 |
`SynthesizabilityHasNoOtherOwner` | judge_synthesizability | **义务** —— 漏了就是违反 |

⚠️ **只有二十条,是刻意的。**`ttr.md` 第四节说得对:

> 一个设计若有九个决策门加九条单侧护栏,即使每条只有约两成的误报率,至少一条误报的概率也接近七成——一个结构上几乎必然停下来的设计不是严谨,是坏设计。

所以这二十条只有两类:**必填项缺失**,和**有明确数值带的检查**(`heavy ∈ [20,24]`、中位数不是均值、逐分子不是逐口袋)。**没有一条是「不得恶化」式的单侧护栏。** 更软的判断留给人,这也是 `ttr.md` 第十节的位置。

---

## 十 · 字段取值表

**全部用名字,不用数字。** 写错的名字会被报出来并列出合法值,不会被静默转成默认值。

```
role               target_scientist | chemist | ai_expert
output_class       measurement | judgment
denominator_basis  crystal_ligand | known_actives          ⭐ 一份产出只能一种
statistic          median | per_molecule_mean | count | pocket_mean_of_means | mean
ruler              parses | crystal_stats
evidence_class     ours_measured | external_measured | paper | derived
mode               material_review | consultation
target_type        SINGLE PROTEIN | PROTEIN COMPLEX | PROTEIN FAMILY | other
falsifier op       within_of | exceeds_by | at_least | below | better_than
```

---

## 十一 · 我方没做的,和要请你们定的

### 没做:`/feasible`(处置可行集)

`ttr.md` 第十节把「判定处置 / 算可行集」列为不属于任何角色的事,而冻结口径由人一次性定死。**我方自己编一张「数值 → 可选处置」的映射表,正好是那一节说的第一个入口。**

所以我方只做到:阈值未签字时,**拒绝任何处置,并说明正确输出是数字 + `needs_human_read`,而且这算成功不算缺口**。

**需要你方给一张表:什么数值条件下有哪些处置可选。** 给了我方就能建 `/feasible`。

### 要定的三件事

| # | 事 | 我方现在的做法 |
|---|---|---|
1 | **`within_of` 的容差带装不进 `b_or_threshold`**(§七) | 要独立 `tolerance` 字段,缺了返回不可求值 |
2 | **「未定义程度词」的词表** | 未实现。需要一份商定的词表,我方不自己编 |
3 | **处置可行集表** | 见上 |

### 三处我方能力的边界,先说在前面

1. **我方不算任何化学或对接数值。** 19 项 ❌ 见 §一
2. **我方无专利与临床检索通道。** 请不要派那两项
3. **「冲突并列」只能并排放,不能识别冲突。** 那要读懂内容

---

## 十二 · 验收

按《集成说明》第六节,**逐值可复现是唯一验收标准**。

这一层不产生数值,所以复现的对象是**判定**:同一份产出发两次,`admissible` 与 `blocking` 必须完全一致 —— 服务不存状态,契约是文件,所以这是结构性成立的,不是承诺。

契约本身也可以逐条核对:`GET /scientist/contract` 返回二十条规则、触发条件和理由原文,`GET /scientist/capability` 返回 36 项声明并已与契约交叉核对过(当前 `unbacked: 0`)。**两个返回都直接读自本体,不是另写的文档,所以对不上会报出来,不会等到验收。**
