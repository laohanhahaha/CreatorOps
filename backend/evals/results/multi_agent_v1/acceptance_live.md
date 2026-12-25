# CreatorOps 多智能体 8 大重点端到端验收场景实测报告

运行环境：model=deepseek/deepseek-chat, real SQLite (`creator_ops.sqlite` + `kuairec_analytics.sqlite`), retrieval=SQLite FTS5 BM25 + metadata/version governance (Milvus offline)

## 总体指标对比

| 实验组 | 成功率 | 意图覆盖 | 路由准确 | 不必要委派率 | 证据忠实 | 数值准确 | 并行占比 | P50 (ms) | P95 (ms) | 均 Token | 单任务成本 ($) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `F_adaptive_reflection_memory` | 50.0% | 62.5% | 100.0% | 0.0% | 85.0% | 67.5% | 62.5% | 79595 | 116773 | 85353 | 0.01602 |

## 简单任务 vs 复杂任务分层对比

| 实验组 | 简单成功率 | 简单不必要委派 | 简单 P50 (ms) | 简单均 Token | 复杂成功率 | 复杂证据忠实 | 复杂 P50 (ms) | 复杂均 Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `F_adaptive_reflection_memory` | 100.0% | 0.0% | 14822 | 16453 | 20.0% | 76.0% | 80884 | 126693 |

## 明细：`F_adaptive_reflection_memory`

| Case | 复杂度 | 模式 | 成功 | 路由 | 不必要委派 | 并行 | 耗时 (ms) | Tokens | 备注 |
|---|---|---|---|---|---|---|---:|---:|---|
| `acc_01_capabilities` | simple | `direct_answer` | ✓ | ✓ | 否 | 否 | 8649 | 7480 | mode=direct_answer, agents=[], tools=[], ver=approved |
| `acc_02_7d_plays` | simple | `direct_tool_use` | ✓ | ✓ | 否 | 否 | 14822 | 15084 | mode=direct_tool_use, agents=[], tools=['query_metrics'], ver=approved |
| `acc_03_incentive_rules` | simple | `direct_tool_use` | ✓ | ✓ | 否 | 否 | 22088 | 26794 | mode=direct_tool_use, agents=[], tools=['search_platform_knowledge'], ver=approved |
| `acc_04_deep_drop_diagnosis` | complex | `single_agent_delegation` | ✓ | ✓ | 否 | 是 | 79595 | 134897 | mode=single_agent_delegation, agents=['data_agent'], tools=['get_data_coverage', 'skill_lo |
| `acc_05_policy_version_compare` | complex | `single_agent_delegation` | ✕ | ✓ | 否 | 是 | 49934 | 65640 | mode=single_agent_delegation, agents=['knowledge_agent'], tools=['skill_load', 'get_creato |
| `acc_06_growth_plan` | complex | `multi_agent_collaboration` | ✕ | ✓ | 否 | 是 | 80884 | 120837 | mode=multi_agent_collaboration, agents=['knowledge_agent', 'data_agent'], tools=['get_crea |
| `acc_07_exclude_followup` | multi_turn | `direct_tool_use` | ✕ | ✓ | 否 | 是 | 116773 | 194174 | mode=direct_tool_use, agents=['data_agent'], tools=['get_data_coverage', 'skill_load', 'de |
| `acc_08_multi_demand_comment_limit` | complex | `multi_agent_collaboration` | ✕ | ✓ | 否 | 是 | 88412 | 117915 | mode=multi_agent_collaboration, agents=['knowledge_agent', 'data_agent'], tools=['create_t |
