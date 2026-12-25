# CreatorOps · LangGraph 统一多智能体与动态编排架构文档

> 本文档对应当前实际代码实现，描述 CreatorOps 升级为 **「Supervisor + Agents as Tools + LangGraph 动态多智能体编排」** 架构后的整体拓扑、自适应执行模式、专业智能体独立化、原生并行调度、状态与记忆分层、统一证据核验及可观测性体系。

---

## 1. 架构定位与演进背景

### 原单智能体架构的局限
1. **串行工具循环瓶颈**：旧版 `studio_graph.py` 中的 `dispatch_tools` 每次只弹出 `pending_tool_calls[0]` 串行执行，无法对同一轮多个独立工具或跨领域任务并行调度，复杂请求端到端延迟偏高。
2. **上下文与工具范围过载**：单 Agent 同时暴露 30+ 工具 schema，在复杂多轮推理中既放大每轮输入 Token 消耗，也导致知识检索、深度归因与资格核算缺乏独立上下文和专有预算隔离。
3. **跨领域复杂任务缺少按需规划与受控协作**：缺乏标准化的 `AgentTask` / `AgentResult` 通信协议、DAG 依赖检验、专业智能体受控 Handoff 与保留已完成结果的动态重新规划机制。
4. **业务入口与状态记忆割裂**：资格评估被过度强调为顶层核心业务系统与看板默认请求；评论分析独立在 `comment_graph` 中未纳入统一调度；跨会话长期记忆与共享跨智能体证据库缺失。

### 目标架构核心原则
- **1 个通用主智能体（Supervisor） + 2 个独立专业智能体（Knowledge Agent、Data Agent） + N 个可组合普通工具 + 统一 Skill / Memory / Evidence / Verification / Observability 基础设施**。
- **不做每次必调的前置 Router / Classifier / Planner 模型调用**：Supervisor 在原生 Tool Calling 推理中自主决定直接回答、调用普通工具或按需委派专业智能体，执行过程中可自然升级切换模式。
- **收敛业务边界**：
  - 资格评估（`evaluate_eligibility`）保留确定性规则引擎，收敛为按需调用的普通业务工具（且仅在模拟平台账号暴露，KuaiRec 历史账号默认屏蔽）。
  - 视频内容分析由 Supervisor + Data Agent + 现有视频语义检索协同完成，不强行拆独立 Content Agent。
  - 用户评论分析（`analyze_user_comments`）纳入统一按需调度，若与 KuaiRec 账号无可靠关联则如实返回数据限制，严禁虚构关联。
  - 运营策略由 Supervisor 基于多专业智能体共享证据综合推理输出，严禁虚构预计增长百分比。

---

## 2. 四种自适应执行模式

系统根据当轮实际工具与智能体调用轨迹由 `compute_execution_mode()` 动态计算执行模式，绝不在请求开始时锁死：

| 执行模式 | `execution_mode` | 适用场景 | 典型路径 |
|---|---|---|---|
| **模式一：直接回答** | `direct_answer` | 问候、能力介绍、已有上下文可直接作答 | `User → Supervisor → Verification → Final Answer` |
| **模式二：普通工具直调** | `direct_tool_use` | 单指标查询、周期对比、单点知识检索、多普通工具组合、按需资格核算/评论检查 | `User → Supervisor → Ordinary Tool(s) [Parallel Send] → Supervisor → Verification → Final Answer` |
| **模式三：单专业智能体委派** | `single_agent_delegation` | 播放/涨粉下滑深度归因与假设验证、多版本政策对比、多跳跨文档问答 | `User → Supervisor → Specialist Agent (Subgraph) → Supervisor → Verification → Final Answer` |
| **模式四：多智能体动态协作** | `multi_agent_collaboration` | 跨领域复合需求、前后置 DAG 依赖、并行知识+数据分析、受控 Handoff 与动态重规划 | `User → Supervisor → [Optional TaskPlan] → Parallel/Sequential Agents & Tools (Send) → Evidence Aggregation → [Optional Replan] → Verification → Final Answer` |

支持执行中自然升级：例如 Supervisor 先调用普通 `query_metrics` 或 `search_platform_knowledge`，发现异常或证据不足后继续委派 `delegate_to_data_agent` / `delegate_to_knowledge_agent`。

---

## 3. LangGraph 主图与并行编排拓扑

### 3.1 Studio Supervisor 主图（`graphs/studio_graph.py` + `agents/orchestrator.py`）

```mermaid
flowchart TD
    START([START]) --> prepare["prepare_context\n加载可信上下文、KB/数据版本快照、长期记忆与延续 AnalysisContext"]
    prepare --> reason["agent_reason (RetryPolicy)\n原生 Tool Calling 自主决策 + 软预算收尾"]
    reason -->|"纯文本直接答复 (无工具)"| verify[["verification_subgraph\n统一证据、数值、跨智能体冲突与按需 Reflection"]]
    reason -->|"工具调用 / 专业智能体委派 / TaskPlan"| dispatch["dispatch_tools\n权限/租户/委派深度/幂等校验 + 并发波次分片"]
    reason -->|"超硬预算/取消"| fallback["safe_fallback\n保留已完成可溯源子任务结果 + 明确未完成项"]

    dispatch -->|"单独 submit_assistant_answer"| verify
    dispatch -->|"LangGraph Send 并发扇出 (1..N)"| worker["execute_worker (并发 Worker)\n普通工具 / Knowledge Agent / Data Agent / TaskPlan / Comments"]
    worker -->|"Reducer 通道 worker_results"| agg["aggregate_workers\n按 call_index 还原顺序、合并共享 evidence_store、消除 E# 冲突、更新 TaskPlan & Handoff"]
    agg -->|"仍有剩余波次"| dispatch
    agg -->|"本轮波次全部汇聚完成"| reason

    verify -->|"approved / scoped_abstain / clarify"| finalize["finalize_answer\n流式输出已核验正文 + 仅写入显式偏好/已核验分析快照"]
    verify -->|"revise 且在预算内"| reason
    verify -->|"targeted_retrieve (最多一次)"| dispatch
    verify -->|"超纠错预算"| fallback
    fallback --> finalize
    finalize --> END([END])
```

### 3.2 并发安全与可靠性保证（`agents/orchestrator.py`）
- **原生 LangGraph `Send` + Reducer 聚合**：`dispatch_tools` 一次性通过 `Command(goto=[Send("execute_worker", payload), ...])` 将同一轮所有独立工具调用和专业智能体委派并发派发；每个 Worker 将结构化结果写入带 `_append_worker_results` Reducer 的 `worker_results` 通道（并在每轮开始用 `Overwrite([])` 复位）。
- **防冲突与保序**：每个 `Send` 携带递增 `call_index` 与独立 `evidence_seq_offset`；`aggregate_workers` 按 `call_index` 严格排序回写 `tool_call_id` 对应的 `tool` 消息，并对并发产生的 `E#` 数据证据 ID 自动去重重编号，确保零状态覆盖与零 `tool_call_id` 错位。
- **失败隔离、超时、并发上限与幂等恢复**：单 Worker 异常或 `asyncio.wait_for` 超时被隔离为结构化 `AgentResult(status="failed"|"timeout")`，不影响兄弟并行分支；并发宽度受 `max_parallel_workers`（默认 4）波次限流；`executed_tool_call_ids` 保障检查点恢复后不重复执行已完成调用；`cancel_event` 支持请求中途安全取消。
- **按需 DAG 规划与动态重新规划**：`create_task_plan` 仅在复合任务需要时由 Supervisor 自主调用，`validate_task_plan` 在执行前通过 Kahn 拓扑排序检测未知 Agent、循环依赖、重复 ID 和缺失前置任务；重规划 `update_plan_with_replan` 自动保留 `completed` 任务结果、仅跳过失效任务或追加替代任务。

---

## 4. 独立专业智能体（Agents as Tools）

所有专业智能体统一在 `agents/registry.py`（`AgentRegistry`）注册，声明 `agent_name`、`capabilities`、`input_schema`、`output_schema`、`allowed_tools`、`timeout_sec` 与 `execution_budget`，并通过 `AgentTask` / `AgentResult` 结构化通信（不传递冗长内部对话历史）。

### 4.1 Knowledge Agent（`agents/knowledge_agent.py`）

独立编译的 LangGraph `StateGraph`（`creator_ops_knowledge_agent`），具备独立 `KnowledgeAgentState`、系统提示词、工具范围与预算：

```mermaid
flowchart LR
    KS([START]) --> ku["understand_and_plan_knowledge\n子问拆解 / 多版本日期规划 / KuaiRec日期隔离"]
    ku --> kr["execute_knowledge_retrieval\n混合检索 + 元数据/角色/版本过滤 + 精排"]
    kr --> ke["assess_and_decide_knowledge\n证据充分性评估 / 改写 / 补检 / 无增益早停"]
    ke -->|"followup / rewrite / next_version"| kr
    ke -->|"stop"| ksynth["synthesize_knowledge_result\n上下文压缩 + UnifiedEvidence + Handoff(need_data)"]
    ksynth --> KE([END])
```

- 完整复用底层 `PlatformRAGPipeline`、版本隔离、角色权限、`policy_amendment` 优先级、历史版本时间切片（如对比 `v1` 与 `v2` 激励政策）与无增益早停。
- 当当前账号为 `kuairec_real`（2020 历史数据）时，平台规则检索自动使用 `repo.get_anchor_date()` 过滤现行条款，避免历史日期导致现行政策被错误过滤。
- 若目标同时涉及账号运营数据，自动附带 `HandoffRequest(kind="need_data")` 交由 Supervisor 统筹决策。

### 4.2 Data Agent（`agents/data_agent.py`）

独立编译的 LangGraph `StateGraph`（`creator_ops_data_agent`），具备独立 `DataAgentState`、系统提示词、受约束指标查询协议与预算：

```mermaid
flowchart LR
    DS([START]) --> dc["understand_and_check_coverage\n继承/覆盖 AnalysisContext + 数据覆盖检查"]
    dc -->|"无数据"| dsynth["synthesize_data_result\n提炼紧凑 Findings + 图表 + UnifiedEvidence + Handoff(need_knowledge)"]
    dc -->|"有数据"| dp["plan_analysis_iteration\n按观测信号/假设动态制定本轮分析动作"]
    dp -->|"有待执行步骤"| de["execute_analysis_wave\n按依赖波次并行执行安全参数化算子"]
    dp -->|"停止"| dsynth
    de --> do["observe_and_verify_hypotheses\n扫描异动/辛普森悖论/更新假设矩阵/决定追查或早停"]
    do -->|"plan (继续追查)"| dp
    do -->|"synthesize"| dsynth
    dsynth --> DE([END])
```

- 完整复用 KuaiRec 真实分析库（`data/kuairec_analytics.sqlite`）、27 项指标语义层、安全参数化 `SafeQueryBuilder`、11 个通用算子及视频语义检索（`find_similar_videos`）。
- 支持周期对比、趋势、分布、异常检测、加法/乘积/Kitagawa-Bennet Mix-vs-Rate 贡献度拆解与辛普森悖论检验、排除最差 N 条视频反事实重算（`exclude_worst_n`）及 `ranked_video_ids` 跨轮延续。
- 通过 `_distill_finding_summary` 剥离每条证据中重复的元数据与声明文本，向 Supervisor 返回紧凑可追溯的 `AgentResult`（完整 `DataEvidence` 与 `ChartSpec` 仍全量存入全局状态供核验和前端渲染）。

---

## 5. 统一工具、Skill、状态、记忆与核验体系

1. **Tool & Skill 三层解耦（`tools/` & `skills/` & `platform_skills/`）**：
   - `ToolRegistry` 支持 `category`（`ordinary` / `agent_delegation` / `planning` / `skill` / `submission`）、`allowed_agents`、`timeout_sec`、`max_retries` 与 `simulated_only`。
   - `ToolRegistry.for_agent("supervisor", data_source=...)` 严格按 Agent 职责与数据源裁剪暴露给模型的工具列表：KuaiRec 账号仅暴露 18 个核心工具（屏蔽模拟专用工具与 Data Agent 内部细分算子），大幅降低每轮工具 Schema Token 消耗和误调用率。
2. **五层记忆与状态治理（`state/studio.py` & `memory/`）**：
   - 短期会话记忆（`TenantScopedCheckpointer` + `delivered_history`）
   - 当前任务执行记忆（`execution_plan`、`task_results`、`tool_history`、`handoff_queue`）
   - 专业 Agent 局部工作记忆（`KnowledgeAgentState` / `DataAgentState` 隔离，仅通过紧凑 `AgentResult` 通信）
   - 跨会话长期用户记忆（`memory/long_term.py` SQLite 表 `creator_long_term_memory`，严格按 `creator_id` 隔离、TTL 过期、**仅允许 `user_explicit` 显式偏好与 `verified_tool` 已核验分析快照写入，拒绝将模型推断和假设前提写为用户事实**）
   - 历史分析结果复用（`analysis_context` 继承/覆盖账号、时间窗口、排除视频列表与 `ranked_video_ids`，支持连续 5 轮以上追问）
3. **统一证据库与核验 / Reflection（`agents/protocol.py` + `graphs/verification_subgraph.py` + `nodes/verification_nodes.py`）**：
   - 全局 `evidence_store` 按统一 `UnifiedEvidence` 结构收纳 `kb_citation`、`data_query`、`video_retrieval`、`rule_evaluation`、`comment_analysis` 与 `chart` 证据，执行去重与租户一致性校验。
   - `verification_subgraph` 执行四阶段流水线：引用存在性与改写条件 → 证据充分性与工具前置条件 → 资格数值/时间边界/数据口径/反因果过归因 → **跨智能体一致性、虚构增长百分比拦截、未披露子任务失败拦截与复杂任务按需 LLM Reflection**（简单任务零额外 Reflection 模型调用）。

---

## 6. 可观测性与前后端协议

- **统一追踪（`observability/tracer.py`）**：记录 `request_id`、`session_id`、`plan_id`、`task_id`、`parent_task_id`、`agent_name`、`tool_name`、`execution_mode`、`model_name`、`execution_status`、分层 Token 与延迟、`parallel_batches`（含实测 `wall_ms` / `sum_worker_ms` / `saved_ms`）、`replan_count`、`handoff_count`、`evidence_ids` 与 `verification_status`；严禁记录凭据或内部思维链。
- **新增后端接口（`api/main.py`）**：
  - `GET /api/assistant/agents`：返回 Supervisor、已注册专业智能体元数据及工具范围。
  - `GET /api/assistant/traces`：按 `creator_id` / `limit` 返回近期真实执行 Trace 摘要，支持复盘。
  - `POST /api/assistant/stream`：在原有事件基础上新增真实后端事件 `execution_mode`、`plan_update`、`replan`、`agent_start`、`agent_end`、`handoff`。
- **统一智能助手前端（`frontend/src/`）**：
  - 默认以统一自然语言对话工作台为核心，提供本地持久化多会话历史、创作者切换、停止生成、失败重试、动态图表与引用证据抽屉；将旧版独立看板与审核工具折叠收纳至「数据查看与调试工具」。
  - 简单任务保持极简对话气泡；复杂多智能体任务基于真实后端 SSE 事件实时展示结构化协作清单（`✓ / ● / ○ / ✕`）、并行耗时节省与可折叠的智能体/工具耗时明细，严禁使用定时器模拟进度或展示思维链。

---

## 7. 模块目录组织

```text
backend/src/creator_ops/
├── agents/          # protocol (AgentTask/AgentResult/TaskPlan/UnifiedEvidence), registry, knowledge_agent, data_agent, orchestrator (Send并行引擎)
├── api/             # FastAPI REST、统一 SSE 流式入口及 /api/assistant/agents、/api/assistant/traces
├── analytics/       # 11 个通用分析算子、异常检测、Mix-vs-Rate 贡献度分解与 10 类动态 ChartSpec
├── data_sources/    # KuaiRec 下载/EDA/ETL/仓库与双源路由器 (kuairec_real vs platform_simulated)
├── domain/          # 确定性资格规则引擎（按需工具）、作品诊断引擎、评论红线规则
├── graphs/          # 主图 studio_graph、四大业务/核验子图及评论分流图 comment_graph
├── guards/          # 租户/角色/预算前置门控、引用/资格/数据证据/反因果/多版本核验器
├── memory/          # 上下文预算裁剪压缩、租户隔离 Checkpointer、SQLite 跨会话长期记忆 LongTermMemoryStore
├── metrics/         # 27 项指标声明式语义层、SafeQueryBuilder、DataEvidence 与精确指纹缓存
├── models/          # OpenAI-Compatible 异步 LLM 客户端 (DeepSeek) + MockChatClient
├── nodes/           # Supervisor 主图节点、核验与按需 Reflection 节点及子图节点
├── observability/   # GraphTraceRecorder（多智能体/并行批次/分层 Token 追踪）与 SSE 事件适配
├── platform/        # 模拟视频平台数据与 PlatformRepository
├── platform_kb/     # 平台帮助与政策 Hybrid RAG 引擎
├── platform_skills/ # 6 个业务 Skills (L1/L2/L3 按需加载)
├── rag/             # 本地 Qwen3 Embedding/Reranker、Milvus、BM25、RRF 与治理引擎
├── retrieval/       # 查询规划、证据充分性评估、前提边界核验
├── serving/         # GPU Dynamic Batching、语义缓存、异步队列
├── skills/          # 渐进式 Skills 加载器
├── state/           # RuntimeContext、主图/子图 State TypedDict 与 AssistantQueryResult
├── tools/           # 分层权限与超时管控的 ToolRegistry 及 Studio 工具定义
├── video_index/     # KuaiRec 视频内容语义索引 (Milvus + FTS5 + RRF + Qwen3)
└── workflow/        # 审核闭环与选题分析服务
```
