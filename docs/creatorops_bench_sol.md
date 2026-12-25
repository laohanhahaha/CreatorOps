# CreatorOps-Bench · GPT-6.1 Sol 真实会话复测

[逐题查看原题和改写题](../backend/evals/results/creatorops_bench_v3/sol/explorer.html) · [程序评分](../backend/evals/results/creatorops_bench_v3/sol/report.md) · [原始轨迹](../backend/evals/results/creatorops_bench_v3/sol/runs.jsonl) · [首次核验与组件实验](creatorops_bench_v3.md)

**100 道首测有 85 道通过硬性条件，含 82 道直接交付和 3 道经二次核验的规则摘要。** 首测、对照、重复共 158 个独立会话，全部完成，无会话级接口异常。预选的 12 道题里，8 道连续三次通过，剩下 4 道结果有波动。问题、参考答案和评分规则已用于开发，结果反映这组回归题的表现。

使用网关返回的模型标识 `gpt-6.1-sol`。与[原计划](../backend/evals/results/creatorops_bench_v3/live/manifest.json)逐字段核对，[主实验](../backend/evals/results/creatorops_bench_v3/sol/manifest.json)只替换模型，服务代码指纹为 `c6e3002292` 开头，保持 6 个并发、每轮 210 秒、只读数据库、本地 GPU 精确余弦与 BM25 混合检索和重排。保留[首轮 DeepSeek 结果](creatorops_bench.md) 63/100。两轮之间模型、网关、工具说明、资格补救和核验规则都发生过变化，不能把两次分数之差归因给任何一处改动。

## 首测的交付情况

| 业务 | 通过 | 观察 |
|---|---:|---|
| 知识问答 | 18/20 | K09、K11 因核验未通过给出通用兜底 |
| 资格判断 | 11/15 | 8 道直接通过，Q07、Q08、Q11 用规则摘要补救。另 4 道提前停止 |
| 基础数据 | 13/15 | D03、D08 被历史数据口径规则拦截后未重新提交 |
| 复杂分析 | 19/20 | A02 的表格合计正确，程序未识别表头和合计行的对应关系 |
| 多轮追问 | 10/10 | 30 轮查询与保存的筛选范围都一致，每题需连续通过三轮 |
| 复合请求 | 6/10 | C07 至 C10 均未交付完整答案 |
| 边界处理 | 8/10 | B05 把邀请失效时间答成人数上限。B09 未解释播放曝光比与封面点击率的区别 |

独立 SQL 对 65 轮数据分析均找到了符合范围和计算要求的证据，其中 63 轮最终绑定了正确证据。17 轮涉及资格计算，逐条件结果全部吻合，交付完整的有 11 轮。35 个首测任务曾触发核验阻断，最终 23 个通过。预选重复集的 K05、Q01、Q11、C01 至少一次失败。开放分析题的 14 份首测回答只计数值、证据等硬性条件，解释、建议和局限还没有独立人工评分。

**复核评分器**　A02 的组内效率和权重结构效应，SQL 结果约为 +0.262358、+0.734933。原题回答的合计行写了 +0.262 和 +0.735，符合三位小数要求。[评分器](../backend/evals/creatorops_bench/scoring.py)在数字附近寻找指标名，长表格中表头超出了匹配范围。两种配置的 A02 和固定组的 A04 都受此影响。保持原始判分，避免用看过的答案调整本轮成绩。

## 自主分析与对照

完整组和固定组各有 20 道复杂题，模型都主动提出并成功调用了自主分析，产生了非空计划。完整组 13 道确实追加了步骤，固定组为 0。15 道基础取数题没有启动自主分析。这里的固定组只限制每次自主分析的规划轮数，模型仍可自己额外调用其他工具。

| 同题对照 | 对照通过 | 完整通过 | 仅完整通过 | 仅对照通过 | 双侧精确 McNemar p |
|---|---:|---:|---|---|---:|
| 单轮检索与允许补检 | 8/14 | 9/14 | C01、C02 | C07 | 1.00 |
| 只执行首轮计划与允许追加计划 | 17/20 | 19/20 | A04、A09 | 无 | 0.50 |

完整组多通过的 A04、A09 **都没有实际追加规划步骤**。13 道实际追加步骤的题目在两组的通过判定相同。两组对照都不足以证明普遍收益。要单独检验动态规划，下一批应使用首轮证据明显不足、追加步骤才可能拿到关键证据的题目。

## 去掉工具提示后会怎样

原题的 20 道复杂题只有 6 种问法，都有“请自主做一次多步诊断”。在看到原题的复杂分析结果前，先写好[35 道改写](../backend/evals/creatorops_bench/wording.json)，每道题只换用户问题文字，保留作者、日期、指标、参考 SQL 和评分规则。按原题再改写的顺序分批调用，每题使用新会话。改写题由开发者构造，未随机交换先后顺序，也未重复采样。单次差异可能受模型波动影响。

| 场景 | 生成计划，原题 → 改写 | 实际追加步骤 | 通过硬性检查 | 两种都通过 |
|---|---:|---:|---:|---:|
| 复杂分析，20 对 | 20 → 16 | 13 → 12 | 19 → 19 | 18 |
| 基础取数，15 对 | 0 → 0 | 0 → 0 | 13 → 14 | 12 |

[配对明细](../backend/evals/results/creatorops_bench_v3/sol/wording_pairs.json)显示，改写后不再生成自主计划的 A02、A03、A04、A06 都直接使用了贡献分解算子，均通过。A02 改写后在正文中重复了表格合计，程序成功识别。A05 改写后写的是“同类视频转粉效率”，原评分器未匹配到组内效应，表内 −1.005、+0.103 与 SQL 相符。基础题 D03、D08 只有改写通过，D05 只有原题通过。两种问法的结果可在[交互报告](../backend/evals/results/creatorops_bench_v3/sol/explorer.html)中切换，顶部始终使用原题分数。

## 新回答的数字核验

沿用[之前的单点扰动实验](creatorops_bench_v3.md)，从复杂分析和多轮题首测中提取 50 段回答，涉及 20 位作者，每段只把一个经 SQL 确认的变化百分比绝对值增加 2.37，保留原符号、上下文和引用。仅观察周期变化两条规则，原文触发 0，改数后新增触发 32，漏放 18。若合并所有数据规则，原文触发 1、新增触发 31、均放行 18。[逐条记录](../backend/evals/results/creatorops_bench_v3/sol/sensitivity.json)基于压缩证据。作者、样本和问法有复用，这个实验衡量对单处改数的敏感性，无法估计所有事实的准确率。

为公平比较，只取两组各 20 道复杂题，排除原题额外的 30 轮多轮追问。周期规则在原题回答中识别 **14/20** 处改数，在[改写题回答](../backend/evals/results/creatorops_bench_v3/sol_wording/sensitivity.json)中识别 **5/20** 处，改数前这两条规则都没有触发。[互换输入问题的复查](../backend/evals/results/creatorops_bench_v3/sol/question_sensitivity.json)中，固定每组的回答、证据和改数位置，只互换传给核验器的问题文字，命中的题号完全不变。下一次应先核对回答中表头、指标别名、跨句方向与证据的对应关系，再用新的留出样本评估。

## 资格题提前停止的修复和限制

主实验中 Q01、Q02、Q10、Q13 都已取得正确资格计算结果，提交一至两次后被数字核验拦截，最后一次模型响应不再提交工具调用。旧逻辑只在达到纠错次数上限后尝试规则摘要。现在[安全兜底节点](../backend/src/creator_ops/nodes/studio_nodes.py)也处理资格数字被拒后紧接着停止提交的场景。程序丢弃未通过的草稿和自由文本，只对当前账号、当前日期、单一目的且规则一致的请求生成规则摘要，通过同一核验子图后才交付。没有提交过、没有证据或请求包含其他条件时仍保留相应限制。

[独立定向复测](../backend/evals/results/creatorops_bench_v3/sol_recovery/explorer.html)使用修复后版本 `fafcfc151a`，重跑 15 道资格题和 C09、C10。15 道资格题有 5 道直接交付、7 道达到三次拦截上限后补救、3 道通过新的提前停止路径补救（Q01、Q11、Q12）。两道复合题仍未交付，均未被单项摘要替代。新分支实际触发的题与首测失败题只重合 Q01，不能把所有分数变化归给修复。修复后未重跑其余 83 道，主实验保持 85/100。

[后端测试](../backend/evals/results/creatorops_bench_v3/sol_recovery/pytest.txt)在隔离数据库副本中通过 238 项，跳过依赖在线 Milvus 的 1 项。另以脚本模拟没有提交、被拒一次、被拒两次、被拒三次的停止路径。[提前停止测试](../backend/tests/test_eligibility_stop.py)核对错误稿没有进入答复、摘要必须重新核验、复合题仍单独处理。[改写实验测试](../backend/tests/test_bench_wording.py)覆盖问题、价格、题目指纹、配对方向和会话隔离。

## 费用和时延

| 批次 | 会话 | 对话轮次 | 本地记录的模型请求 | 总 tokens | 估算美元 |
|---|---:|---:|---:|---:|---:|
| 主实验 | 158 | 182 | 643 | 6,049,563 | 0.291191 |
| 同题改写 | 35 | 35 | 128 | 1,315,076 | 0.064602 |
| 修复后定向复测 | 17 | 17 | 75 | 589,243 | 0.019829 |
| 合计 | 210 | 234 | 846 | 7,953,882 | 0.375622 |

首测会话 P50 为 29.24 秒，P95 为 72.80 秒，包含六并发排队与本地检索。主实验的[估价假设](../backend/evals/results/creatorops_bench_v3/sol/pricing.json)按网关用量推算，每百万未缓存输入、缓存命中、输出 token 分别用 0.09、0.009、0.45 美元。新运行器允许只在本次实验内指定费率。网关分模型统计的请求增量与本地记录不符，例如主实验网关统计增加 1,005 次，本地记录 643 次。无法从余额变动中分离本次实际扣费。估算不含连通性测试和本地算力。

## 如何复核

下面的命令从项目根目录出发，读取已保存的轨迹和数据库，重新生成评分页和对照。不会向模型发请求。

```powershell
Set-Location backend
$py = '../.venv/Scripts/python.exe'
$dir = 'evals/results/creatorops_bench_v3'
& $py -B -X utf8 -m evals.creatorops_bench.dashboard --out "$dir/sol" --compare-wording "$dir/sol_wording"
& $py -B -X utf8 -m evals.creatorops_bench.dashboard --out "$dir/sol_wording"
& $py -B -X utf8 -m evals.creatorops_bench.dashboard --out "$dir/sol_recovery"
& $py -B -X utf8 -m evals.creatorops_bench.question_sensitivity "$dir/sol" "$dir/sol_wording"
```

若要对当前代码重新实测，可在后端目录内创建新计划。先在当前进程设置 `OPENAI_API_KEY`，保持密钥和自定义网关对应。以下计划只检查输入和日程。去掉 `--plan-only` 后会真实调用，并使用运行时版本，不能还原补救修复前的模型行为。历史记录和新结果放在不同目录。费用阈值按估算金额在会话之间检查，正在运行的请求可能超过阈值。

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:CREATOR_OPS_LLM_MODEL = 'openai/gpt-6.1-sol'
$env:CREATOR_OPS_LLM_BASE_URL = 'https://your-gateway.example/v1'
$options = @('--workers', '6', '--budget', '2', '--rates', '0.09', '0.009', '0.45')
& $py -B -X utf8 -m evals.creatorops_bench.live --plan-only --out "$dir/next_primary" --paired --repeats subset @options
& $py -B -X utf8 -m evals.creatorops_bench.live --plan-only --out "$dir/next_wording" --rephrased @options
```

新运行结束后，可用 `python -m evals.creatorops_bench.archive_pairs --source <新结果目录>` 在各批次分别生成改数实验记录，再用 `question_sensitivity` 互换问题复核。归档保留已交付的答复、证据摘要、请求用量和工具参数指纹，不包含密钥或被拦草稿。
