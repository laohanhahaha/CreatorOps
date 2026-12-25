# CreatorOps 多智能体 18 类专项评测实测报告

运行环境：model=deepseek/deepseek-chat, real SQLite (`creator_ops.sqlite` + `kuairec_analytics.sqlite`), retrieval=SQLite FTS5 BM25 + metadata/version governance (Milvus offline)

## 总体指标对比

| 实验组 | 成功率 | 意图覆盖 | 路由准确 | 不必要委派率 | 证据忠实 | 数值准确 | 并行占比 | P50 (ms) | P95 (ms) | 均 Token | 单任务成本 ($) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `F_adaptive_reflection_memory` | 66.7% | 75.9% | 100.0% | 0.0% | 93.3% | 84.4% | 55.6% | 49159 | 113326 | 85368 | 0.01465 |

## 简单任务 vs 复杂任务分层对比

| 实验组 | 简单成功率 | 简单不必要委派 | 简单 P50 (ms) | 简单均 Token | 复杂成功率 | 复杂证据忠实 | 复杂 P50 (ms) | 复杂均 Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `F_adaptive_reflection_memory` | 75.0% | 0.0% | 14053 | 33619 | 64.3% | 94.3% | 50107 | 100153 |

## 明细：`F_adaptive_reflection_memory`

| Case | 复杂度 | 模式 | 成功 | 路由 | 不必要委派 | 并行 | 耗时 (ms) | Tokens | 备注 |
|---|---|---|---|---|---|---|---:|---:|---|
| `ma_01_direct_answer` | simple | `direct_answer` | ✓ | ✓ | 否 | 否 | 8042 | 7383 | mode=direct_answer, agents=[], tools=[], ver=approved |
| `ma_02_single_tool` | simple | `direct_tool_use` | ✓ | ✓ | 否 | 否 | 14053 | 14863 | mode=direct_tool_use, agents=[], tools=['query_metrics'], ver=approved |
| `ma_03_multi_ordinary_tools` | simple | `direct_tool_use` | ✕ | ✓ | 否 | 是 | 63822 | 85450 | mode=direct_tool_use, agents=[], tools=['get_creator_profile', 'query_metrics', 'query_met |
| `ma_04_single_specialist_data` | complex | `single_agent_delegation` | ✓ | ✓ | 否 | 是 | 80127 | 128348 | mode=single_agent_delegation, agents=['data_agent'], tools=['get_data_coverage', 'skill_lo |
| `ma_05_multi_agent_parallel` | complex | `multi_agent_collaboration` | ✓ | ✓ | 否 | 是 | 78753 | 135276 | mode=multi_agent_collaboration, agents=['knowledge_agent', 'data_agent'], tools=['get_data |
| `ma_06_dependent_dag` | complex | `single_agent_delegation` | ✕ | ✓ | 否 | 是 | 49159 | 69708 | mode=single_agent_delegation, agents=['knowledge_agent'], tools=['skill_load', 'get_creato |
| `ma_07_multi_turn_followup` | multi_turn | `direct_tool_use` | ✓ | ✓ | 否 | 是 | 179637 | 366281 | mode=direct_tool_use, agents=['data_agent'], tools=['get_data_coverage', 'query_metrics',  |
| `ma_08_dynamic_escalation` | complex | `single_agent_delegation` | ✓ | ✓ | 否 | 是 | 76220 | 113962 | mode=single_agent_delegation, agents=['data_agent'], tools=['compare_periods', 'get_data_c |
| `ma_09_insufficient_evidence` | reliability | `single_agent_delegation` | ✕ | ✓ | 否 | 否 | 36417 | 44101 | mode=single_agent_delegation, agents=['knowledge_agent'], tools=['search_platform_knowledg |
| `ma_10_cross_agent_conflict` | reliability | `single_agent_delegation` | ✓ | ✓ | 否 | 是 | 65688 | 86410 | mode=single_agent_delegation, agents=['knowledge_agent'], tools=['skill_load', 'skill_load |
| `ma_11_tool_failure_recovery` | reliability | `direct_tool_use` | ✓ | ✓ | 否 | 是 | 40513 | 49569 | mode=direct_tool_use, agents=[], tools=['query_metrics', 'get_data_coverage', 'query_metri |
| `ma_12_partial_subtask_failure` | reliability | `multi_agent_collaboration` | ✕ | ✓ | 否 | 是 | 86884 | 109796 | mode=multi_agent_collaboration, agents=['knowledge_agent', 'data_agent'], tools=['get_crea |
| `ma_13_dynamic_replan` | complex | `multi_agent_collaboration` | ✕ | ✓ | 否 | 是 | 113326 | 126842 | mode=multi_agent_collaboration, agents=['data_agent'], tools=['get_data_coverage', 'analyz |
| `ma_14_user_modifies_requirement` | multi_turn | `direct_tool_use` | ✓ | ✓ | 否 | 否 | 50107 | 64767 | mode=direct_tool_use, agents=[], tools=['query_metrics', 'analyze_trend', 'query_metrics', |
| `ma_15_data_coverage_limit` | reliability | `direct_tool_use` | ✓ | ✓ | 否 | 否 | 20567 | 24567 | mode=direct_tool_use, agents=[], tools=['query_metrics'], ver=approved |
| `ma_16_tenant_role_isolation` | reliability | `single_agent_delegation` | ✕ | ✓ | 否 | 否 | 45089 | 67588 | mode=single_agent_delegation, agents=['knowledge_agent'], tools=['search_platform_knowledg |
| `ma_17_unnecessary_delegation_trap` | simple | `direct_tool_use` | ✓ | ✓ | 否 | 否 | 13862 | 26779 | mode=direct_tool_use, agents=[], tools=['search_platform_knowledge'], ver=approved |
| `ma_18_cancel_and_recovery` | reliability | `direct_tool_use` | ✓ | ✓ | 否 | 否 | 8132 | 14925 | mode=direct_tool_use, agents=[], tools=['query_metrics'], ver=approved |
