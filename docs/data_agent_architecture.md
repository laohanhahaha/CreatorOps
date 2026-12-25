# CreatorOps · Data Agent 与 Agentic RAG 融合技术设计文档（M1）

> 本文档基于对 `D:\RAG知识库` 现有 LangGraph 原生代码的完整审查，回答十项核心架构问题，明确能力缺口、复用清单、目标分层架构、指标与数据模型设计及 M1–M9 实施路线。

---

## 一、现有代码架构审查（回答十项关键问题）

### 1. 当前 Agent 的自主数据分析能力达到什么程度？
- 主图 [studio_graph.py](../backend/src/creator_ops/graphs/studio_graph.py) 的 `agent_reason` 已具备基于大模型的自主工具选择能力，且无固定前置意图路由器，能按需组合 `search_platform_knowledge`、`evaluate_eligibility` 与 8 个既有分析工具。
- **核心短板**：在数据分析方向上，Agent 只能从 8 个固定粒度的黑盒函数（`analyze_conversion_funnel`、`get_follower_trends`、`get_content_insights` 等）中“点菜”，无法自主选择指标、组合过滤/排除条件（如“剔除播放最高的一条”）、切换时间窗口、按任意维度分组对比、构造贡献度拆解或提出并验证多轮业务假设。

### 2. 当前 `analytics_subgraph` 的职责及能力边界是什么？
- 现 [analytics_subgraph.py](../backend/src/creator_ops/graphs/analytics_subgraph.py) 与 [analytics_nodes.py](../backend/src/creator_ops/nodes/analytics_nodes.py) 仅有 3 个线性节点：`authorize_and_cache_check` → `execute_analytics_op` → `extract_charts_and_signals`。
- 它本质上是一个**单步工具执行包装器**（负责租户校验、对 `analyze_conversion_funnel`/`compare_similar_videos` 做会话内缓存复用、分离 ECharts spec、提取整数和 3 条静态 `drilldown_hints`），**不具备**数据覆盖检查、动态分析计划（`AnalysisPlan`）、多步依赖执行、异常检测、贡献度分解与假设验证循环。

### 3. 哪些分析逻辑被硬编码在特定业务函数中？
审查 [domain/analytics.py](../backend/src/creator_ops/domain/analytics.py)（786 行）发现以下硬编码耦合：
- **固定对照基线**：`_peer_video_ids` 固定取同创作者同 `category` 前 10 条历史视频，不支持跨作者同类对比、相近时长对比或语义相似作品对比，且基线计算采用每日/每视频比率的简单算术平均（`_avg("ctr")`、`_avg_rate("likes")`）而非分子分母聚合加权比率。
- **固定阈值与信号**：`compute_conversion_funnel` 硬编码了 `ctr_delta <= -25%`、`imp_delta <= -35%`、`r5_delta <= -22%`、`excess_drop_pp >= 12`、`t90_search_share >= 0.50` 等针对模拟场景（`platform/scenarios.py`）的规则。
- **固定时间切片与分组**：`compute_follower_trends` 固定对比“近 10 天 vs 前期”；`compute_content_insights` 固定按 `topic_cluster`/`cover_style`/`title_has_scenario`/`publish_hour` 四个字段分组且强制依赖 `video_snapshots_24h`。
- **预埋表结构耦合**：SQL 直接硬编码查询 `platform_videos`、`video_snapshots_24h`、`video_traffic_sources`、`video_retention_curves`、`video_audience_segments` 与 `creator_daily_metrics`。

### 4. 现有数据模型如何支持真实数据集？
- 现 [db/platform_schema.py](../backend/src/creator_ops/db/platform_schema.py) 对 `primary_category`、`cover_style`、`scenario_type`、`segment_dim` 设有严格 `CHECK` 约束，且要求每条视频均有 `video_snapshots_24h`、精细流量渠道与秒级留存曲线——这些字段在快手 KuaiRec 公开数据集中并不存在，而 KuaiRec 真实拥有的多级内容分类（1/2/3 级）、逐日多维度播放行为（有效/长播/短播/观看时长/进度/点赞/评论/收藏/分享/关注/取关/去重播放 UV）和视频文本标签在旧 schema 中缺失。
- **结论**：必须**保留现有 `creator_ops.sqlite` 不被覆盖**（守护已有平台规则、资格评估、模拟工作台与回归测试），并为 KuaiRec 建立**独立的分层分析库（Raw + Detail + Analytics 视图）**及统一数据源抽象层，用显式 `data_source` 标签隔离 `kuairec_real`、`kuairec_derived`、`platform_simulated` 与 `user_hypothetical`。

### 5. 当前工具体系是否具备可组合的数据查询能力？
- 现 [tools/studio_tools.py](../backend/src/creator_ops/tools/studio_tools.py) 不提供任何元数据/指标发现工具（Agent 不知道可用指标、口径与时间覆盖范围），也没有通用结构化查询协议（无法表达任意 `metrics + dimensions + time_range + comparison + filters + exclude_ids + order_by + limit`），更没有通用贡献度分解、相关性、分布、异常检测与通用 What-If 测算算子。

### 6. 哪些分析函数可以沉淀为通用分析算子？
- 从现有函数与目标需求可提炼出 **11 个通用确定性分析算子** + **4 个语义发现工具**：
  - 发现：`list_metrics`、`describe_metric`、`list_dimensions`、`get_data_coverage`
  - 通用算子：`query_metrics`、`compare_periods`、`compare_videos`、`analyze_trend`、`analyze_distribution`、`detect_anomalies`、`analyze_contribution`、`analyze_correlation`、`compare_similar_videos`（升级兼容语义+真实指标）、`analyze_content_categories`、`calculate_what_if`
  - 自主规划入口：`run_autonomous_analysis`（触发 `analytics_subgraph` 多步动态规划与假设验证环）
- 同时**向下兼容保留**原有 8 个 Studio 模拟平台工具，避免破坏既有场景和前端看板。

### 7. 当前上下文管理是否适合长链路数据分析？
- 现 [memory/context.py](../backend/src/creator_ops/memory/context.py) 已有 Token 估算、头尾截断（8192 tokens）、只读工具结果去重和 78% 阈值压缩，非常值得复用；但对长链路数据分析仍有 4 个缺口：
  1. `_DEDUP_ELIGIBLE_TOOLS` 未涵盖新增通用数据查询工具与分析算子；
  2. 多步查询返回的完整行列表若直接塞入 tool message 会快速膨胀上下文，缺少 **Top-K 截断 + 数据摘要 + `evidence_id` 引用句柄** 机制；
  3. 跨轮多轮追问（如“只看美食类”“排除播放最高的那条”“改成近 14 天”）仅靠 `delivered_history` 纯文本恢复，易丢失精确筛选/排除条件，缺少结构化 `AnalysisContext` 跨 Checkpoint 继承与覆盖治理；
  4. `TenantScopedCheckpointer` 目前仅校验 `kb_version`，需扩展校验 `data_source` 与 `data_version` 变更失效。

### 8. 当前事实核验机制能否核验数据分析结论？
- 现 [guards/verifier.py](../backend/src/creator_ops/guards/verifier.py) 对平台知识引用和资格评估大数字核验非常严密，但对数据分析的校验非常薄弱：
  - `check_grounding_numbers_and_claims` 中 `del verified_numbers` 显式跳过了数据分析数值校验；
  - 仅检查是否调用了旧固定工具（`video_diagnosis_called` 等）及一条窄正则 `_CAUSAL_OVERCLAIM_RE`（仅匹配封面/标题）；
  - 无法核验：通用查询返回的 `DataEvidence` 数值、百分比变化（`%`）与百分点变化（`pp`）、贡献度加和守恒、样本不足时强行下结论、历史 KuaiRec 数据被描述为“实时运营数据”、假设测算与实际数据混淆、图表与正文矛盾、相关性被夸大为平台推荐算法因果。

### 9. 当前图表生成机制是否能够支持动态分析结果？
- 现 [DynamicChart.tsx](../frontend/src/components/DynamicChart.tsx) 仅支持 `bar`、`line`、`funnel` 三种基础类型，且 `ChartSpec` 缺少指标单位（`unit`）、时间范围（`time_range`）、样本范围（`sample_info`）、数据来源（`data_source`）与对应 `evidence_id` 元数据；尚不支持 KPI 指标卡片、多指标双轴对比、横向排名条形图、结构占比图（饼/堆叠）、散点图、贡献度瀑布图（waterfall）和结构化对比数据表。

### 10. 如何实现结构化数据分析与语义检索之间的联合调用？
- 现有 `PlatformMilvusStore`（`creator_ops_platform_kb`）专用于平台规则/帮助文档，与视频内容检索目标与元数据字段完全不同。
- **融合方案**：
  1. 新建独立的 **视频内容语义检索索引**（独立 Milvus Collection `creator_ops_video_content` + 独立 SQLite FTS5 表 `video_content_fts`，复用 `Qwen3Embedder`、`Qwen3Reranker`、`RRF` 和 `DynamicBatchEmbedder`），严格隔离平台规则 KB 与视频内容索引；
  2. 语义检索仅计算并输出文本/内容相关性（`semantic_score`），随后按类别/时长/生命周期过滤，再通过 `video_id` 关联分析数据库中的真实结构化指标构建无偏对照基线（不以高播放替代语义相关，一般基线不单选爆款）；
  3. 在主图中，Agent 可在同一次请求中同时调用 `search_platform_knowledge`（规则/生效时间）与数据分析工具/子图，并在结果与核验层显式标注历史真实数据（KuaiRec）与模拟平台规则的来源与时间边界，防止错误关联因果。

---

## 二、复用清单与架构调整说明

### 直接复用的既有基础设施
| 现有模块 | 复用方式 |
|---|---|
| `graphs/studio_graph.py` & `nodes/studio_nodes.py` | 保留为主编排图与自主推理核心，不引入固定意图路由器；扩展工具分发与结构化 `AnalysisContext` / `DataEvidence` 生命周期 |
| `graphs/rag_subgraph.py` & `retrieval/` | 原样复用平台知识问答 Agentic RAG（3 轮统一预算、子问拆解、改写独立精排、证据核验） |
| `graphs/eligibility_subgraph.py` & `domain/eligibility.py` | 原样复用确定性资格评估引擎，并与通用 `calculate_what_if` 衔接支持未来达标测算 |
| `graphs/verification_subgraph.py` & `guards/` | 原样保留知识问答与资格校验，新增确定性 `data_evidence_claims` 核验阶段 |
| `models/` (`OpenAICompatibleChatClient`, `MockChatClient`) | 复用于主图推理、可选动态分析规划与离线测试 |
| `memory/` (`ContextManager`, `TenantScopedCheckpointer`) | 复用 Token 估算/压缩/隔离，扩展数据分析结果摘要句柄、结构化 `AnalysisContext` 与 `data_version` 失效 |
| `serving/` (`DynamicBatchEmbedder`, `DynamicBatchReranker`, `VersionedSemanticCache`) | 复用于视频语义索引推理，另建基于结构化查询指纹的精确 `AnalyticsQueryCache`（绝不按自然语言相似度复用数值结论） |
| `rag/` (`Qwen3Embedder`, `Qwen3Reranker`, `RRF`) | 复用于视频内容语义检索（Dense + BM25 + RRF + Rerank） |
| `observability/tracer.py` & `events.py` | 扩展记录分析步骤数、查询耗时、返回行数、缓存命中、计划调整次数、假设状态与核验结果 |
| `skills/loader.py` & `platform_skills/` | 复用 L1/L2/L3 渐进式加载机制，重构 6 大 Skills 并补充分析方法/指标字典/贡献度/报告规范等 L3 `references/` |
| `api/main.py` & `frontend/` | 保持既有 REST & SSE 协议向下兼容，新增数据源/指标/案例/图表与证据面板 |

### 关键架构决策与调整依据
1. **双轨 `analytics_subgraph`（避免主图与子图重复推理）**：
   - **快轨（零额外 LLM 调用）**：简单指标查询或单个分析算子由主图直接调用，经 `analytics_subgraph` 执行租户校验 → 精确参数缓存 → 确定性算子计算 → 产出 `DataEvidence` & `ChartSpec` & 更新 `AnalysisContext` 返回。
   - **自主探索轨（`run_autonomous_analysis`）**：开放式复杂归因/多维探索/综合报告进入 `analytics_subgraph` 内部的动态规划闭环（范围与覆盖检查 → 结构化 `AnalysisPlan` → 依赖调度与独立步条件并行 → 异常与结构变化扫描 → 假设状态评估 → 动态调整/下钻或无增益早停 → 汇总结构化证据与图表）。
   - **依据**：既杜绝每个简单问题都跑一遍“规划→评估→汇总”固定流水线的延迟浪费，又让复杂开放式分析拥有原生的 LangGraph 规划、条件并行、假设状态机与预算早停。
2. **独立存储与数据源路由（严禁覆盖现有业务库）**：
   - 现有 `data/creator_ops.sqlite` 保持不动；KuaiRec Raw 文件落盘于 `data/kuairec/raw/`，明细与分析视图落盘于独立分析库 `data/kuairec_analytics.sqlite`（M2 实测 KuaiRec 实际规模后决定 `big_matrix` / 大表是否需要 DuckDB 或 Parquet 辅助）。
   - 前端与 API 均支持显式选择/查看创作者与数据来源（既有模拟账号 `cr_*` + 真实 KuaiRec 样本作者 `kr_*`）。

---

## 三、目标系统架构与 LangGraph 流程图

### 3.1 总体分层架构

```mermaid
flowchart TD
    User([创作者自然语言请求 / 多轮追问]) --> API[FastAPI REST / SSE]
    API --> MainGraph["Studio 主图 (studio_graph)\n可信身份注入 + 上下文投影 + LLM 自主规划"]

    MainGraph -->|平台知识与政策| RAG[["rag_subgraph\nAgentic RAG 混合检索与证据评估"]]
    MainGraph -->|资格与达标测算| Elig[["eligibility_subgraph\n确定性 Python+SQL 规则引擎"]]
    MainGraph -->|指标发现 / 通用算子 / 自主探索| DataAgent[["analytics_subgraph (Data Agent)\n快轨算子执行 + 自主规划探索闭环"]]
    MainGraph -->|相似作品语义检索| VideoRAG["VideoSemanticIndex\nQwen3 + Milvus + FTS5 + RRF + 指标关联"]

    DataAgent --> SemanticLayer["Metric Semantic Layer\n指标注册表 + 维度校验 + SafeQueryBuilder"]
    DataAgent --> Operators["确定性分析算子库\n趋势/分布/异常/贡献度/相关性/What-If"]
    DataAgent --> VideoRAG

    SemanticLayer --> KuaiRecDB[("KuaiRec 独立分析库\nkuairec_real / kuairec_derived")]
    SemanticLayer --> SimDB[("Platform 模拟库\nplatform_simulated")]
    Elig --> SimDB
    RAG --> KBStore[("Platform KB\nMilvus + FTS5")]
    VideoRAG --> VideoStore[("Video Content Index\nMilvus + FTS5")]

    RAG --> MainGraph
    Elig --> MainGraph
    DataAgent --> MainGraph

    MainGraph -->|submit_assistant_answer| Verify[["verification_subgraph\n知识引用 + 资格规则 + 数据证据与因果核验"]]
    Verify -->|approved / scoped_abstain| Finalize["finalize_answer\n推送已核验正文 + 图表 + 证据 + 更新 AnalysisContext"]
    Verify -->|revise / targeted_query| MainGraph
    Verify -->|超预算| Fallback[safe_fallback]
    Fallback --> Finalize
    Finalize --> UI["React + TypeScript + ECharts 工作台"]
```

### 3.2 升级后 `analytics_subgraph`（双轨 Data Agent 子图）

```mermaid
flowchart TD
    AS([START]) --> ModeCheck{调用模式?}

    %% 快轨：单步确定性算子/兼容旧分析工具
    ModeCheck -->|单步算子 / 兼容工具| AuthCache["authorize_and_cache\n租户注入 + 结构化查询指纹缓存"]
    AuthCache -->|缓存命中| FormatOut["record_evidence_and_charts\n注册 DataEvidence + ChartSpec + 更新 AnalysisContext"]
    AuthCache -->|缓存未命中| ExecOp["execute_operator\nSafeQueryBuilder / 确定性算子 / 语义相似"]
    ExecOp --> FormatOut
    FormatOut --> AE([END])

    %% 自主探索轨：复杂开放式问题动态规划与假设验证
    ModeCheck -->|run_autonomous_analysis| ResolveScope["resolve_analysis_scope\n合并 AnalysisContext + 解析对象/指标/时间窗"]
    ResolveScope --> CheckCov["inspect_data_coverage\n检查可用日期/样本量/数据源边界"]
    CheckCov -->|数据完全缺失| Synth["synthesize_analysis\n生成受控缺口结论 + 证据包 + 图表"]
    CheckCov -->|数据可用| Plan["plan_analysis\n生成/修订结构化 AnalysisPlan"]
    Plan --> ExecPlan["execute_plan_steps\n依赖调度 + 独立步条件并行 + 精确缓存"]
    ExecPlan --> Observe["analyze_observations\n确定性异常检测 + 贡献度分解 + 结构变化扫描"]
    Observe --> Hypo["evaluate_hypotheses\n更新假设矩阵 supported/contradicted/inconclusive/unavailable"]
    Hypo --> Decide{"decide_next_action\n证据充分 / 预算耗尽 / 无新增增益?"}
    Decide -->|下钻维度 / 验证假设 / 修订计划| Plan
    Decide -->|证据充分 / 早停 / 数据不足| Synth
    Synth --> AE
```

---

## 四、新增与重构模块规划（`backend/src/creator_ops/`）

```text
backend/src/creator_ops/
├── data_sources/           # [M2 新增] KuaiRec 下载、校验、清洗、ETL、数据质量报告与双源路由
│   ├── kuairec_etl.py      # Raw -> Detail -> Analytics 幂等可恢复 ETL + 质量校验
│   ├── kuairec_schema.py   # KuaiRec 明细表与分析视图 DDL（独立库，不覆盖 creator_ops.sqlite）
│   ├── kuairec_repo.py     # KuaiRec 数据访问层（带严格时间上下文与作者/样本范围管理）
│   └── router.py           # 统一数据源标识与演示创作者映射（kuairec_real vs platform_simulated）
├── metrics/                # [M3 新增] 指标语义层与安全结构化查询引擎
│   ├── definitions.yaml    # 声明式 Metric Registry & Dimension Registry
│   ├── registry.py         # 指标/维度加载、别名解析、口径与兼容性检查
│   ├── query_protocol.py   # Pydantic StructuredQuerySpec、Filter、TimeRange、Comparison
│   ├── query_builder.py    # 确定性参数化 SQL 构建与执行（禁止任意 SQL、多分类去重防重算）
│   └── cache.py            # 结构化指纹精确查询缓存（按 source/version/scope/time/filters/metric_ver）
├── analytics/              # [M4 新增] 通用确定性分析算子、异常检测、贡献度分解与图表构建
│   ├── operators.py        # compare_periods/videos, trend, distribution, correlation, categories, what_if
│   ├── anomalies.py        # 周期/同类/相似基线、移动平均、IQR/MAD 稳健异常检测与样本门槛
│   ├── attribution.py      # 乘积分解（LMDI/Shapley-exact）、加法维度贡献、比率 Mix vs Rate 分解（辛普森悖论检测）
│   ├── evidence.py         # DataEvidence 结构与注册表、紧凑 LLM 摘要投影（Top-K + evidence_id）
│   └── chart_builder.py    # 面向 10 类图表的确定性 ChartSpec 工厂（带单位/时间窗/样本/来源元数据）
├── video_index/            # [M6 新增] KuaiRec 视频内容语义索引（独立于平台规则 KB）
│   ├── schema.py           # video_content_fts + 独立 Milvus Collection `creator_ops_video_content`
│   ├── indexer.py          # 复用 Qwen3Embedder + DynamicBatch 建库
│   └── retriever.py        # Dense + BM25 + RRF + Qwen3Reranker 相似作品召回与可比性指标关联
├── guards/
│   └── data_evidence_claims.py  # [M7 新增] 数据证据、% vs pp、贡献守恒、样本/时间/来源/因果核验
├── nodes/
│   └── analytics_nodes.py  # [M5 升级] 双轨 Data Agent 子图节点（快轨 + 自主规划/假设验证环）
├── graphs/
│   └── analytics_subgraph.py    # [M5 升级] 编译态双轨自主数据分析子图
└── platform_skills/        # [M7 升级] 6 大 Skills 升级 + L3 分析方法/指标口径/贡献度/报告规范参考文档
```

---

## 五、M1–M9 分阶段实施路线

- **M1（已完成）**：完成现有项目代码全面审查、十项架构问题诊断与本技术设计文档。
- **M2 — KuaiRec 数据接入、数据探索与数据建模**：检查/下载 KuaiRec 官方数据包与补充分类/标题文件，完成全面探索性数据分析（EDA）与 ID 一致性核验，实测规模评估存储选型，建设 Raw/Detail/Analytics 三层幂等 ETL、独立分析库、数据探索报告与质量校验报告，接入真实样本作者映射并严格区分真实与模拟数据来源。
- **M3 — 指标语义层与结构化查询引擎**：构建 `MetricRegistry`（流量/内容质量/互动/粉丝/衍生指标与维度兼容性）、`StructuredQuerySpec`、确定性参数化 `SafeQueryBuilder`（解决分子分母聚合加权、禁止跨日累加 UV、防多级分类笛卡尔积重复统计、零分母/缺失值/不可计算状态区分）及精确查询缓存。
- **M4 — 通用分析算子、异常检测及贡献度分析**：实现 11 个可组合通用分析算子、IQR/MAD 稳健异常检测与样本量保护、乘积指标分解（播放规模 × 转粉效率）、加法维度贡献、比率指标结构权重（Mix）与自身效率（Rate）分解（识别辛普森悖论）、What-If 测算与动态 `ChartSpec` 工厂。
- **M5 — LangGraph 自主分析规划与动态探索**：升级 `analytics_subgraph` 为双轨状态图（快轨单步算子 + 自主规划探索闭环：`AnalysisPlan`、依赖调度、独立查询条件并行、异常扫描、结构化假设验证矩阵、动态计划修订、无增益早停与全链路预算治理），接入主图工具体系。
- **M6 — 视频语义检索及 RAG 与 Data Agent 融合**：构建 KuaiRec 视频内容语义索引（Milvus + FTS5 + RRF + Qwen3），实现语义相似度与业务表现严格分离的相似作品检索与无偏基线对比，并支持平台知识规则与真实运营数据的联合分析及时间/来源冲突声明。
- **M7 — 数据证据核验、多轮分析与上下文治理**：扩展 `verification_subgraph` 核验数据证据数值/`%` vs `pp`/贡献守恒/样本边界/来源与假设隔离/因果过归因；实现结构化 `AnalysisContext` 跨 Checkpoint 继承、覆盖、切换失效治理；重构 6 大 Skills 与 L3 分析参考文档；强化大结果摘要裁剪与可观测指标。
- **M8 — 前端数据分析工作台与动态可视化**：升级 `DynamicChart` 支持 10 类图表/卡片/表格及元数据标注；升级 `StudioAssistantPage` 与工作台展示数据源/实际日期窗、简洁分析进度、数据证据抽屉、假设验证视图、推荐追问与报告结构展示。
- **M9 — 工程回归验证、真实数据案例与文档更新**：从导入的真实 KuaiRec 数据中挖掘典型业务案例（无数据篡改、无提示词泄题），编写全覆盖单测/集成测/真实数据案例测试，验证 `pytest`、`ruff`、`pyright`、`tsc`、`vite build` 全部通过，更新 `README.md`、架构文档、数据字典与指标分析方法说明。
