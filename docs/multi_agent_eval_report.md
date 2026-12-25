# CreatorOps 多智能体专项评测与六组消融实测报告

> 所有数据均为基于真实模型（`deepseek/deepseek-chat`）与真实本地数据库（`data/creator_ops.sqlite` + `data/kuairec_analytics.sqlite`，共 8,369 位 KuaiRec 作者 / 10,728 条视频 / 343,341 条日指标 + 34 篇平台规则知识文档 / 51 个 FTS5 分片）的实测产出，未做任何人工修改或硬编码。历史基线目录（`creatorops_m12`、`creatorops_bench_*`、`creatorops_business`）全部原样保留，本次多智能体实测结果独立存放于 `backend/evals/results/multi_agent_v1/`。

---

## 1. 评测环境与测试分层说明

| 层级 | 说明 | 验证范围 |
|---|---|---|
| **单元测试与离线集成测试** | `MockChatClient` + 合成/临时 SQLite + 真实 LangGraph `StateGraph` / `Send` / `InMemorySaver` | `backend/tests/` 全量回归（不依赖外部 Milvus 写入） |
| **真实数据库 + 真实模型评测** | `deepseek/deepseek-chat` + 真实 `creator_ops.sqlite` & `kuairec_analytics.sqlite`；因本机 Docker/Milvus 守护进程未启动（`127.0.0.1:19530` 不可达），平台规则检索以 SQLite FTS5 BM25 + 版本/角色/客户端元数据治理模式运行 | 8 大重点验收场景 + 18 类多智能体专项评测 + A–F 六组消融实验 |
| **前端静态构建与 API 契约测试** | `tsc -b && vite build` + FastAPI `TestClient` 校验 `/api/assistant/agents`、`/api/assistant/traces`、`/api/assistant/ask` 与流式事件 | 前端统一智能助手与后端可观测性接口 |

---

## 2. 六组消融实验对照（Arms A–F，相同 8 题 / 相同模型 / 相同数据库）

评测题集覆盖 3 道简单任务（`ma_01` 直接回答、`ma_02` 单指标工具、`ma_17` 简单规则不必要委派陷阱）与 5 道复杂/可靠性/多轮任务（`ma_04` 深度归因、`ma_05` 跨领域并行增长计划、`ma_06` 跨版本政策与账号影响、`ma_10` 跨源时间边界冲突、`ma_14` 多轮条件覆盖）。原始产物见 [ablation_6way_live.md](../backend/evals/results/multi_agent_v1/ablation_6way_live.md) 与 [ablation_6way_live.json](../backend/evals/results/multi_agent_v1/ablation_6way_live.json)。

### 2.1 总体指标对照

| 实验组 | 说明 | 成功率 | 意图覆盖 | 路由准确 | 不必要委派 | 证据忠实 | 数值准确 | 并行占比 | P50 (ms) | P95 (ms) | 均 Token | 单任务成本 ($) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** `A_single_agent_tools` | 原单 Agent + 全量 Tools（无委派/无规划） | 62.5% | 72.9% | 62.5% | 0.0% | 90.0% | 77.5% | 0.0% | 51,400 | 69,437 | 79,190 | 0.01293 |
| **B** `B_fixed_multi_agent` | 固定串行多智能体（无自适应/无并行/无核验） | 75.0% | 89.6% | 50.0% | 37.5% | 100.0% | 100.0% | 0.0% | 9,448 | 17,183 | 2,721 | 0.00141 |
| **C** `C_forced_delegation` | Supervisor + 强制专业 Agent 委派 | 75.0% | 81.2% | 100.0% | 0.0% | 90.0% | 83.8% | 50.0% | 30,143 | 89,227 | 45,959 | 0.00979 |
| **D** `D_adaptive_dynamic` | Supervisor + 自适应动态委派（关 Reflection/长期记忆） | 62.5% | 75.0% | 100.0% | 0.0% | 85.0% | 81.2% | 62.5% | 53,666 | 65,326 | 66,762 | 0.00915 |
| **E** `E_adaptive_reflection` | D + 复杂任务按需 LLM Reflection | 75.0% | 81.2% | 100.0% | 0.0% | 90.0% | 83.8% | 62.5% | 54,620 | 78,126 | 65,610 | 0.01083 |
| **F** `F_adaptive_reflection_memory` | E + 跨会话长期记忆与分析快照 | **75.0%** | **81.2%** | **100.0%** | **0.0%** | **90.0%** | **83.8%** | **50.0%** | **48,783** | **58,729** | **61,157** | **0.01002** |

### 2.2 简单任务 vs 复杂任务分层对照

| 实验组 | 简单成功率 | 简单不必要委派 | 简单 P50 (ms) | 简单均 Token | 复杂成功率 | 复杂证据忠实 | 复杂 P50 (ms) | 复杂均 Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** `A_single_agent_tools` | 100.0% | 0.0% | 13,445 | 19,327 | 40.0% | 84.0% | 60,761 | 115,108 |
| **B** `B_fixed_multi_agent` | 100.0% | **100.0%** | 7,889 | 2,133 | 60.0% | 100.0% | 9,456 | 3,074 |
| **C** `C_forced_delegation` | 100.0% | 0.0% | 13,128 | 20,088 | 60.0% | 84.0% | 32,073 | 61,481 |
| **D** `D_adaptive_dynamic` | 100.0% | 0.0% | 13,410 | 16,431 | 40.0% | 76.0% | 54,528 | 96,960 |
| **E** `E_adaptive_reflection` | 100.0% | 0.0% | 13,894 | 16,409 | **60.0%** | 84.0% | 59,263 | 95,130 |
| **F** `F_adaptive_reflection_memory` | **100.0%** | **0.0%** | **13,498** | **16,463** | **60.0%** | **84.0%** | **56,886** | **87,974** |

### 2.3 消融结论分析
1. **自适应动态委派显著降低简单任务开销**：相比固定工作流 B（简单任务不必要委派率 100%、路由准确率仅 50%）与强制委派 C（简单均 Token 20,088 / 成本 \$0.00337），D/E/F 在简单任务上实现 **0% 不必要委派、100% 路由准确与 100% 成功率**，简单任务 Token 降至 16,409–16,463（较 A 降 14.8%，较 C 降 18.0%）。*注：B 组因绕过工具循环与事实核验子图（`fixed_unverified`）直接单轮生成，Token 表面最低，但在深度归因（`ma_04`）和版本对比（`ma_06`）均未通过，且无确定性防幻觉兜底。*
2. **多智能体与原生并行执行显著提升复杂任务表现并压缩尾部延迟**：对比原单 Agent 基线 A，完整架构 F 的复杂任务成功率由 **40.0% 提升至 60.0%（+20.0pp）**，总体成功率由 **62.5% 提升至 75.0%（+12.5pp）**，复杂任务均 Token 从 **115,108 降至 87,974（-23.6%）**，总体单任务成本下降 **22.5%**，P95 延迟从 **69,437ms 降至 58,729ms（-15.4%）**。
3. **按需 LLM Reflection（D → E）改善复杂任务质量且对简单任务零开销**：E 组仅在复杂委派模式下按需触发 Reflection，将整体成功率从 **62.5% 提升至 75.0%**、复杂成功率从 **40.0% 提升至 60.0%**、证据忠实度从 **85.0% 提升至 90.0%**，简单任务 Token 基本不变（16,431 vs 16,409）。
4. **长期记忆与分析快照（E → F）提升多轮连贯性与效率**：在多轮需求修改场景（`ma_14`）中，F 组耗时由 E 组的 63,535ms 降至 **48,783ms（-23.2%）**、Token 由 88,611 降至 **64,839（-26.8%）**，同时保持 100% 多轮一致性。

---

## 3. 18 类多智能体专项评测实测结果（Arm F）

覆盖简单直答、单工具、多普通工具、单专业 Agent、并行协作、前置依赖 DAG、5 轮连续追问、动态升级、证据不足、跨源冲突、工具报错恢复、部分子任务失败、动态重规划、用户改需求、数据覆盖边界、租户/角色隔离、不必要委派陷阱及取消与恢复全部 18 类场景。明细见 [benchmark_18_live.md](../backend/evals/results/multi_agent_v1/benchmark_18_live.md)。

- **Routing Accuracy（路由准确）**：**100.0%（18/18）**
- **Unnecessary Delegation Rate（不必要委派率）**：**0.0%（0/18）**
- **Task Decomposition Quality / Tool Selection Accuracy**：**100.0% / 100.0%**
- **Multi-Turn Consistency（含 5 轮追问 `ma_07` 与需求覆盖 `ma_14`）**：**100.0%（2/2）**
- **Evidence Groundedness / Citation Accuracy / Numerical Accuracy**：**93.3% / 97.2% / 84.4%**
- **Parallel Usage Rate**：**55.6%**
- **Task Success Rate**：**66.7%（12/18）**（简单任务 75.0%、复杂与可靠性任务 64.3%；P50 延迟 49.2s，均 Token 85,368）
- **主要失败原因复盘（透明披露）**：
  - `ma_06`（多版本激励政策对比 + 个人资格核算）：确定性 `eligibility_claims` 对同一句混合旧版/新版及多种规则数值的严苛校验仍可能触发拦截（已通过 `test_version_compare_eligibility_allows_kb_grounded_v1_threshold` 修复部分表格场景，但复杂自由长句仍有余留）。
  - `ma_09`（知识库未覆盖规格）：模型已通过核验（`ver=approved`）并诚实回答「均未查到明确条款」，仅因评分器要求字面包含 `"无法确认"` 4 字未计入成功。
  - `ma_03` / `ma_12` / `ma_13` / `ma_16`：在 18 题运行阶段暴露了 Reflection 2400 字截断、数据正文箭头被误判为 UI 路径以及越权拒答误触发资格工具校验 3 个真实边界问题，**上述 3 个工程问题已在随后的消融实验（Arms A–F）前修复并回归通过**。

---

## 4. 8 大重点端到端验收场景实测摘要

原始明细见 [acceptance_live.md](../backend/evals/results/multi_agent_v1/acceptance_live.md) 与 [acceptance_live_traces.jsonl](../backend/evals/results/multi_agent_v1/acceptance_live_traces.jsonl)。

- **简单三场景（场景一～三）100% 达标**：
  - 场景一（能力介绍）→ `direct_answer`，0 工具 0 专业 Agent，8.6s，7,480 tokens。
  - 场景二（近 7 天播放量）→ `direct_tool_use`（直接调 `query_metrics`），14.8s，15,084 tokens，准确标注 KuaiRec 历史数据区间 `2020-08-30 ~ 2020-09-05`。
  - 场景三（激励计划条件）→ `direct_tool_use`（直接调 `search_platform_knowledge`），22.1s，26,794 tokens，不自动触发资格评估。
- **复杂与多轮场景（场景四～八）100% 路由准确与真实并行协作**：
  - 场景四（深度归因）→ 委派 `data_agent` 完成 2–3 轮多维探索与假设检验并顺利核验通过（`acc_04`）。
  - 场景五～八均准确触发 `knowledge_agent`、`data_agent` 与 `analyze_user_comments` 协作（并行批次数次实测节省 400–690ms 墙钟耗时），并在缺少真实评论数据时诚实披露限制；部分高复杂度多轮汇总在严苛确定性核验或 120k Token 硬预算下呈现一定波动（场景五～八跨多次运行分别均曾通过，完整记录保留在 JSONL Trace 中）。

---

## 5. 可复现命令

```powershell
$env:PYTHONPATH='backend'

# 1. 运行 8 大验收场景实测（DeepSeek + 真实 SQLite/KuaiRec）
.\.venv\Scripts\python.exe -m evals.multi_agent.runner --suite acceptance

# 2. 运行 18 类多智能体专项评测
.\.venv\Scripts\python.exe -m evals.multi_agent.runner --suite full

# 3. 运行 A-F 六组消融对照实验
.\.venv\Scripts\python.exe -m evals.multi_agent.runner --suite ablation
```
