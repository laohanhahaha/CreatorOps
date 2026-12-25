# CreatorOps · 基于 LangGraph、Agentic RAG 与动态多智能体协作的创作者智能运营助手

基于 **LangGraph**（`StateGraph` + `Command` + `Send` + `Subgraph` + `Checkpointer`）、**快手 KuaiRec 真实运营数据集**、**Agentic RAG**（Milvus Standalone / SQLite FTS5 BM25 + 本地 **Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B**）与云端 **DeepSeek** 构建的统一多智能体视频创作者智能运营助手。

项目采用 **「Supervisor + Agents as Tools + LangGraph 动态编排」** 架构：由 **1 个通用主智能体（Supervisor）** 面向创作者统一承接对话，按任务需要自主决定直接回答、调用普通工具，或动态并行/串行委派 **2 个独立专业智能体（Knowledge Agent、Data Agent）**，在任务质量、响应延迟与模型成本之间取得平衡。

- 核心架构文档：[docs/langgraph_architecture.md](docs/langgraph_architecture.md) · [docs/data_agent_architecture.md](docs/data_agent_architecture.md)
- 编排专项评测 v2 共 200 道，含 160 道开发题和 40 道独立留出题。[题集清单](backend/evals/orchestration_v2/dataset/manifest.json) · [八组同题对照及逐题回放](backend/evals/results/orchestration_v2/dev/ABCDEFGH/repeat_01/report.html) · [逐题 CSV](backend/evals/results/orchestration_v2/dev/ABCDEFGH/repeat_01/cases.csv)
- 多智能体专项评测与六组消融报告：[docs/multi_agent_eval_report.md](docs/multi_agent_eval_report.md) · [A–F 消融明细](backend/evals/results/multi_agent_v1/ablation_6way_live.md) · [18 类专项评测明细](backend/evals/results/multi_agent_v1/benchmark_18_live.md)
- KuaiRec 数据与指标体系：[docs/kuairec_eda_and_quality_report.md](docs/kuairec_eda_and_quality_report.md) · [docs/data_dictionary_and_metrics.md](docs/data_dictionary_and_metrics.md) · [docs/kuairec_real_cases.md](docs/kuairec_real_cases.md)
- 历史 RAG 与业务评测基线（完整保留）：[docs/creatorops_rag.md](docs/creatorops_rag.md) · [docs/creatorops_ablation.md](docs/creatorops_ablation.md) · [docs/creatorops_business.md](docs/creatorops_business.md) · [docs/creatorops_bench.md](docs/creatorops_bench.md)

---

## 核心多智能体架构与四大自适应执行模式

系统不设每次必调的前置 Router / Classifier / Planner 模型节点，由 Supervisor 在原生 Tool Calling 推理中自主选择并在执行过程中动态切换：

1. **Direct Answer（直接回答）**：问候、能力介绍、已有上下文可直接解答的问题，由 Supervisor 直接作答并经过核验，零工具与零专业智能体开销。
2. **Direct Tool Use（普通工具直调）**：单指标查询（`query_metrics` / `compare_periods`）、单点规则检索（`search_platform_knowledge`）、按需评论分析（`analyze_user_comments`）、按需资格核算（`evaluate_eligibility`，仅在明确询问达标/缺口时触发），支持单轮多普通工具并发。
3. **Single Agent Delegation（单专业智能体委派）**：通过 Agents as Tools 按需委派独立编译的 LangGraph 专业智能体：
   - **`delegate_to_knowledge_agent`（Knowledge Agent）**：独立状态与预算、多跳拆解、历史/现行政策版本对比、迭代改写检索、无增益早停与受控 `Handoff(need_data)`。
   - **`delegate_to_data_agent`（Data Agent）**：独立分析循环、27 项指标语义层、安全参数化查询、异常检测、Kitagawa-Bennet Mix-vs-Rate 与辛普森悖论拆解、排除最差 N 条视频反事实重算、相似视频对照与假设验证矩阵。
4. **Multi-Agent Collaboration（多智能体动态协作）**：复合跨领域需求支持按需 `create_task_plan`（Kahn 拓扑排序校验 DAG 依赖、无环与未知 Agent）、通过 LangGraph 原生 **`Send` 并发扇出 + Reducer 汇聚**真实并行调度多个智能体与工具、受控 Handoff 与保留已完成结果的动态重新规划。

---

## 核心基础设施与工程能力

- **统一 Tool & Skill 体系**：`ToolRegistry` 按 `allowed_agents` 与数据源（`kuairec_real` vs `platform_simulated`）严格管控工具可见范围、超时与重试；`SkillRegistry` 支持 L1/L2/L3 渐进式业务方法加载。
- **五层状态与记忆管理**：租户隔离 `TenantScopedCheckpointer` + 短期会话 `delivered_history` + 当前任务执行状态 + 专业 Agent 局部状态 + SQLite 跨会话长期记忆（`LongTermMemoryStore`，严格 `creator_id` 隔离、TTL 过期、仅允许显式用户偏好与已核验分析快照写入，禁止将推断写为事实）。
- **共享证据库与按需 Reflection**：全局 `evidence_store` 统一管理知识引用、数据查询、视频检索、规则核算、评论分析与图表证据；`verification_subgraph` 确定性核验数值、引用、时间边界、口径禁区、反因果过归因与跨智能体冲突，并在复杂委派任务上按需启用 LLM Reflection。
- **统一智能助手前端与可观测性**：前端以统一对话工作台为核心（多会话历史、真实后端 SSE 协作进度清单、动态图表、证据抽屉、停止生成与重试），弱化独立看板与资格评估一级入口；后端提供 `GET /api/assistant/agents`、`GET /api/assistant/traces` 与完整 `execution_summary`（含并行批次墙钟节省耗时与分层 Token 统计）。

---

## 后端工程模块组织（`backend/src/creator_ops/`）

- `agents/`：`protocol.py`（`AgentTask`/`AgentResult`/`TaskPlan`/`UnifiedEvidence`）、`registry.py`（`AgentRegistry`）、`knowledge_agent.py`、`data_agent.py`、`orchestrator.py`（LangGraph `Send` 并行引擎与状态汇聚）
- `graphs/` & `nodes/`：升级后的 Supervisor 主图 `studio_graph`、四大子图（`rag_subgraph`、`eligibility_subgraph`、`analytics_subgraph`、`verification_subgraph`）及 `comment_graph`
- `memory/`：上下文预算裁剪与压缩、`TenantScopedCheckpointer` 及跨会话长期记忆 `LongTermMemoryStore`
- `data_sources/`、`metrics/`、`analytics/`、`video_index/`：KuaiRec 真实分析库、27 项指标语义层、安全参数化查询、11 个分析算子与视频语义检索
- `guards/`、`observability/`、`state/`、`tools/`、`skills/`、`platform_skills/`、`models/`、`platform/`、`platform_kb/`、`rag/`、`serving/`、`api/`

---

## 持续集成与离线测试

每次推送或发起 Pull Request 后，GitHub Actions 分别运行后端 Ruff、Pyright、pytest 和前端 TypeScript 检查、Vite 构建。工作流只读仓库内容，无需模型密钥，不执行付费评测或生产部署。

安装下方后端依赖后，在仓库根目录使用 Python 3.12 虚拟环境运行以下命令即可复现离线测试。请在干净的工作目录中运行，最后一条数据准备命令会重建边界测试专用数据库。

```powershell
creator-ops-seed-platform
creator-ops-seed-platform-kb --no-vector
Set-Location backend
python -c "from evals.creatorops_boundary.fixtures import build_all_fixtures; build_all_fixtures()"
python -m pytest -q -rs
Set-Location ..
```

未安装 KuaiRec 数据库时，故障恢复与账号隔离测试使用临时合成数据。需要真实指标、历史快照或在线 Milvus 的测试会列出跳过原因。仓库保留冻结题集、编排评测摘要及逐题报告。历史文档中的原始运行记录、数据库和本地导出文件需自行生成。

## 可复现的数据准备、启动与验证命令

### 1. 启动 Milvus（可选；未启动时自动回退 SQLite FTS5 BM25 + 元数据治理）

```powershell
docker compose -f docker/docker-compose.milvus.yml up -d
```

### 2. 安装后端依赖

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".\backend[dev]"
# 如使用 RTX 5080 / Blackwell 显卡，安装 CUDA 12.8 版 PyTorch：
.\.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps "torch==2.11.0+cu128" --index-url https://mirrors.nju.edu.cn/pytorch/whl/cu128
```

复制 `.env.example` 为 `.env` 并填入 `DEEPSEEK_API_KEY`。

### 3. 准备 KuaiRec 真实数据与平台知识库（首次运行，幂等）

```powershell
.\.venv\Scripts\python.exe -m creator_ops.data_sources.kuairec_download
.\.venv\Scripts\python.exe -m creator_ops.data_sources.kuairec_etl
.\.venv\Scripts\python.exe -m creator_ops.video_index.indexer
.\.venv\Scripts\python.exe -m creator_ops.platform.seed
.\.venv\Scripts\python.exe -m creator_ops.platform_kb.seed
```

### 4. 环境自检与启动前后端服务

```powershell
# 环境自检（LangGraph / LLM / PyTorch CUDA / SQLite / Milvus）
.\.venv\Scripts\python.exe -m creator_ops.doctor

# 后端 API（http://127.0.0.1:8000/api/health，含 /api/assistant/agents 与 /api/assistant/traces）
.\.venv\Scripts\python.exe -m creator_ops.api.main

# 前端统一智能助手（http://127.0.0.1:5173）
npm --prefix frontend ci
npm --prefix frontend run dev
```

### 5. 全量工程验证与多智能体评测命令

```powershell
# 后端全量单元测试、多智能体集成测试与历史回归（不依赖外部 Milvus 写入）
.\.venv\Scripts\python.exe -m pytest backend/tests -k "not live_milvus"

# 代码规范与静态类型检查
.\.venv\Scripts\ruff.exe check backend/src backend/tests backend/evals/multi_agent
.\.venv\Scripts\pyright.exe -p backend/pyproject.toml backend/src backend/tests/test_multi_agent_architecture.py backend/tests/test_multi_agent_evals.py backend/evals/multi_agent

# 前端 TypeScript 类型检查与 Vite 生产构建
npm --prefix frontend run build

# 多智能体真实模型 + 真实数据库专项评测与 A-F 六组消融实验
$env:PYTHONPATH='backend'
.\.venv\Scripts\python.exe -m evals.multi_agent.runner --suite acceptance
.\.venv\Scripts\python.exe -m evals.multi_agent.runner --suite full
.\.venv\Scripts\python.exe -m evals.multi_agent.runner --suite ablation
```
