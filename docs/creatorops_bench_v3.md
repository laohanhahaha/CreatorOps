# CreatorOps-Bench 第三轮 · 核验泛化与自主分析

[逐对查看答案和证据](../backend/evals/results/creatorops_bench_v3/comparison.html) · [首次留出成绩](../backend/evals/results/creatorops_bench_v3/after_summary.json) · [当前代码回放](../backend/evals/results/creatorops_bench_v3/current/replay_summary.json) · [100 题组件检查](../backend/evals/results/creatorops_bench_v3/current/components.json) · [历史端到端基线](creatorops_bench.md)

**首次留出测试判对 150/240 对。** 一个问题有两份草稿，必须同时放行正确稿并拦截错误稿。旧版在同一批题上判对 30 对。看过失败案例后继续修改，回放能判对 200 对。后一个数字只用于跟踪已知问题。原来的 8 份草稿都来自同一个作者、同一份证据，单列为缺陷回归，简历中应去掉“核验准确率提升至 100%”的表述。

**[GPT-6.1 Sol 真实复测](creatorops_bench_sol.md)已完成。** [DeepSeek 预检曾返回 HTTP 402](../backend/evals/results/creatorops_bench_v3/preflight.json)，随后按相同计划使用新接口执行 158 个会话。首测通过 85/100，另测 35 道同题改写。模型和代码都与首轮不同，两次成绩分别保留。[交互报告](../backend/evals/results/creatorops_bench_v3/sol/explorer.html)支持对比问题、工具路径与交付结果。

## 1. 为什么要把正确稿和错误稿配对

如果核验器放行所有回答，单稿准确率在平衡样本中仍有 50%，成对判对数为零。全拦也一样。这里固定题目、账号、日期和本轮可用证据，一份如实回答，另一份改变方向、幅度、单位、引用、来源、因果、样本数或在后文加入矛盾。错期引用用真实存在的另一个窗口 E2，其他条件尽量相同。

[题集生成代码](../backend/evals/creatorops_bench/challenge_set.py)按固定种子 84517 在 KuaiRec 的 4 个时间窗口取样，保留前后期可计算、相对变化绝对值大于 0.1% 且小于 500% 的组合。排除了原 100 题的所有作者。每位作者只取一对，覆盖播放量、关联新增关注、完播率、点赞率、千播涨粉，每个指标和错误类型组合均平衡上升与下降。[固定输入](../backend/evals/results/creatorops_bench_v3/pairs.json)共 320 对、640 份草稿。80 对用于开发，其余 240 对使用另外三种主句写法，每种 80 对。

[执行器](../backend/evals/creatorops_bench/challenge.py)先用独立 SQL 校对真实分析算子生成的证据，然后把两份稿子分别提交给实际核验子图。没有模型调用，核验子图拿不到预期判定、分组或标准答案。比较前检查题集、作者、编号和证据指纹。旧版结果先保存，只查看开发集统计，完成第一版修改后再查看留出结果。题目模板和规则由同一开发过程编写，留出指作者互斥和分阶段查看结果，未做外部盲测。

| 版本 | 成对判对 / 240 | 漏放错误稿 / 240 | 误拦正确稿 / 240 | 单稿判对 / 480 |
|---|---:|---:|---:|---:|
| 本轮开始时的旧版 | 30（12.5%） | 190 | 20 | 270 |
| 首次留出测试 | 150（62.5%） | 90 | 0 | 390 |
| 看过失败案例后的同题回放 | 200（83.3%） | 40 | 0 | 440 |

首次结果相对旧版有 120 对由失败变为通过，反向变化 0 对。结果对表述非常敏感。首次三种主句分别判对 80、50、20 对。240 位作者中 204 位在本期只有一条样本作品。模板共享、单作品占比高、极端变化和零基数被排除，都限制了外推。JSON 中的 Wilson 区间仅按每位作者一次判定计算，不能覆盖模板聚类与分布偏差。零误拦也只适用于本组构造的正确稿。

**可复核的例子**　H086 的本期播放量为 24,268，上期为 16,398，相对上升 47.99%。把方向放到数字后面，写成“变动幅度是 47.99%，方向为回落”，首次版本仍放行。当前版本对方向在后、方向在标题和单指标问题做了补充。另对上一轮口径、排除样本与本期全量分别绑定证据，减少把历史对比误判为本轮错误的情况。遇到多份互相冲突、无法定位的比较证据会跳过相应数字检查，仍可能漏放。

当前回放剩余的 40 份漏放中，作品数表述占 20 份，历史样本误称实时占 10 份，过度因果断言占 10 份。应先增加自然表述、多个样本作品与独立标注，再用全新数据验证修改。原 8 份定向草稿仍为 [8/8](../backend/evals/results/creatorops_bench_v3/current/e5.json)，不并入此表。

## 2. 在历史模型长回答上改一个数字

另做了[首轮回答改数实验](../backend/evals/creatorops_bench/archive_pairs.py)和[追加回答改数实验](../backend/evals/creatorops_bench/secondary.py)。在有 SQL 匹配证据的答复中，找出带方向且符合目标指标的两位小数百分比，把绝对值增加 2.37，保留符号、上下文及其他数字。只改一个位置，同一句话可能在文中重复。这里单独看两条周期变化规则能否因改数而触发。

| 回答来源 | 合格对数 | 只在改错后触发 | 原文已触发 | 修改前后均未触发 |
|---|---:|---:|---:|---:|
| 用于排查的首轮首次回答，旧版 | 43 | 0 | 0 | 43 |
| 同一批首次回答，当前版本 | 43 | 24 | 0 | 19 |
| 首轮对照与重复、第二轮正常回答，当前版本 | 41 | 31 | 5 | 5 |

[结果明细](../backend/evals/results/creatorops_bench_v3/archive_sensitivity.json)按原文和改稿分开保存。首批 50 轮中排除 5 次兜底、1 次 SQL 或绑定不匹配、1 次无法定位明确的改数位置。追加 50 轮排除 8 次兜底和 1 次无法形成匹配改数。每批都涉及 18 位作者，题目与账号可能重复。追加集排除与首批完全相同的文本，最后一次标题与方向处理改动在追加集上没有带来新增识别。原文触发的 5 份仍需人工核实。

历史轨迹只保留压缩后的工具结果，缺少部分原始数值。若把大额数字等所有数据规则一起计入，追加集中已有 21 份原文触发拦截，只有 18 份在改错后新增拦截，另 2 份都放行。因此 31/41 只能说明周期规则的局部表现。这里没有人工标注每份长回答的全部事实，也没有重新调用模型生成答案。

## 3. 自主分析工具的选择和证据传递

[首轮轨迹统计](../backend/evals/results/creatorops_bench_v3/route_baseline.json)显示，复杂题的 20 次完整配置与 20 次固定规划对照中，模型均未提出自主分析调用。系统提示、工具说明与业务指引现已明确区分多步诊断和单项取数。主图保留模型自行选择与补查工具的能力。用户明确要求贡献拆解时，工具可通过 `contribution_dimension` 传入维度，首轮就对主指标拆解。只给分组维度时依然按信号决定是否追加下钻。

[固定工具调用回放](../backend/evals/creatorops_bench/projection.py)经过 Studio 主图和实际分析子图，读取下一步传给模型的工具消息。两版使用相同脚本，旧版未声明该分解参数，会忽略它。当前实现把对比和贡献证据排到前面，压缩重复的明细和上一期逐行列表，完整证据仍保留在图状态。检查程序在消息中查找所需字段数值和证据编号，只验证出现与否。

| 固定调用 | [修改前](../backend/evals/results/creatorops_bench_v3/projection_before.json) | [当前](../backend/evals/results/creatorops_bench_v3/current/projection_replay.json) |
|---|---:|---:|
| 复杂题动态规划，工具消息截断 | 13/20 | 0/20 |
| 复杂题动态规划，所需关键数值可见 | 18/20 | 20/20 |
| 复杂题动态规划，累计工具消息估算 tokens | 145,572 | 102,008 |
| 复杂题只执行首轮计划，SQL 核对所需证据齐全 | 14/20 | 20/20 |
| 基础题直接取数，启动自主规划 | 0/15 | 0/15 |

旧版 A02 和 A04 缺少可见的关键字段。动态组累计计划步数均为 109，固定首轮组由 66 步增为 72 步。工具预览估算长度减少约 29.9%，不等于远程整次会话节省相同比例的费用。旧版 E3 的[直接子图对照](../backend/evals/results/creatorops_bench_v3/current/e3.json)仍然沿用原始固定参数，不传新字段，单独保留。

[真实评测报告生成器](../backend/evals/creatorops_bench/report.py)增加模型提出、实际调用成功、产生非空计划、发生追加规划、产生计划且任务通过五个计数。复杂题和基础题分开统计。下次真实模型运行以用户任务通过、额外成本与基础题是否误用规划共同判断收益。

## 4. 原 100 题的本地组件复查

[本地执行器](../backend/evals/creatorops_bench/component_sweep.py)覆盖 100 个任务的 120 轮输入。数据分析与资格请求固定了工具和参数，检索直接使用原问。以下指标含义不同，不合成端到端分数。

- K 与 C 直接检索分别有 20/20 和 10/10 找齐预期文档。使用本地 CUDA Qwen3 向量、精确余弦、BM25、RRF 和 Qwen3 重排，未使用 Milvus。命中文档仍可能缺少具体字段。
- Q 与 C 的 17 轮资格计算均符合独立 SQL。故意连续三次提交错误数值后，15 道单项题交付了重新核验的摘要，两道复合题均没有被单项摘要替代。
- D 与 A 的固定工具查询分别有 15/15 和 20/20 获得所需证据。M 的 30 轮实际结果与保存的样本范围均符合预期。
- B01、B07 检索器把相关文档标为证据充分，仍需核查有没有所问的最低曝光样本量、每笔手续费。B09 修复了“不能等同于点击率”被当成肯定句的问题。B09 和 B10 均能拦截错误稿并放行更正稿。

[新增 33 项测试](../backend/tests/test_bench_challenge.py)。在包含历史题集和两个数据库副本的临时目录中运行[后端测试](../backend/evals/results/creatorops_bench_v3/current/pytest.txt)，218 项通过，1 项依赖在线 Milvus 的集成测试跳过。健康检查验证配置是否存在，不验证供应商余额。业务数据库文件指纹与本轮开始时一致。

## 5. 复现

从项目根目录进入后端。下面的命令只读取本地数据，默认回放命令会在指定结果目录写入结果。旧版和首次留出结果已冻结。源码指纹对应各自执行时的版本，运行当前代码只会得到新的回放。

```powershell
Set-Location backend
$py = '../.venv/Scripts/python.exe'
$env:HF_HUB_OFFLINE = '1'
$dir = 'evals/results/creatorops_bench_v3/current'
& $py -B -X utf8 -m pytest -q tests/test_bench_challenge.py tests/test_creatorops_bench.py
& $py -B -X utf8 -m evals.creatorops_bench.challenge_set
& $py -B -X utf8 -m evals.creatorops_bench.challenge --out $dir
& $py -B -X utf8 -m evals.creatorops_bench.archive_pairs --out $dir
& $py -B -X utf8 -m evals.creatorops_bench.secondary --out $dir
& $py -B -X utf8 -m evals.creatorops_bench.component_sweep --out $dir
& $py -B -X utf8 -m evals.creatorops_bench.comparison
```

[原始真实模型计划](../backend/evals/results/creatorops_bench_v3/live/manifest.json)固定 100 次首测、34 次对照和 24 次重复。该计划留档。以下命令在新目录中准备当前版本的计划，`--plan-only` 不产生调用费用。新接口的真实运行和复评方式见[复测说明](creatorops_bench_sol.md)。

```powershell
$run = 'evals/results/creatorops_bench_v3/new_plan'
& $py -B -X utf8 -m evals.creatorops_bench.live --plan-only --out $run --workers 6 --paired --repeats subset --budget 2
# 真实会话结束后再生成交互报告
if (Test-Path -LiteralPath "$run/runs.jsonl") {
    & $py -B -X utf8 -m evals.creatorops_bench.dashboard --out $run
}
```

## 6. 实习面试如何展示

打开 H086，展示同一份 SQL 证据下两种相反方向如何都被放行。再展示三种表述的分组结果，并说明为什么开发后回放只能证明这些已知案例的修复情况。最后用 A02 说明模型可见上下文和工具实际产出之间的差异。

简历可写成“搭建覆盖 7 类业务的 100 题 Agent 评测集，基于 320 位独立作者构造 640 份配对草稿，使用 SQL 复算和执行轨迹定位错期引用、方向误判与工具返回截断。另用 84 段历史模型回答进行单处数值扰动，分别记录新增拦截、原文拦截与漏放。”
