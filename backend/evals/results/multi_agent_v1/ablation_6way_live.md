# CreatorOps 多智能体 6 组消融实验（A-F）真实模型与真实数据库对照

运行环境：model=deepseek/deepseek-chat, real SQLite (`creator_ops.sqlite` + `kuairec_analytics.sqlite`), retrieval=SQLite FTS5 BM25 + metadata/version governance (Milvus offline)

## 总体指标对比

| 实验组 | 成功率 | 意图覆盖 | 路由准确 | 不必要委派率 | 证据忠实 | 数值准确 | 并行占比 | P50 (ms) | P95 (ms) | 均 Token | 单任务成本 ($) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_single_agent_tools` | 62.5% | 72.9% | 62.5% | 0.0% | 90.0% | 77.5% | 0.0% | 51400 | 69437 | 79190 | 0.01293 |
| `B_fixed_multi_agent` | 75.0% | 89.6% | 50.0% | 37.5% | 100.0% | 100.0% | 0.0% | 9448 | 17183 | 2721 | 0.00141 |
| `C_forced_delegation` | 75.0% | 81.2% | 100.0% | 0.0% | 90.0% | 83.8% | 50.0% | 30143 | 89227 | 45959 | 0.00979 |
| `D_adaptive_dynamic` | 62.5% | 75.0% | 100.0% | 0.0% | 85.0% | 81.2% | 62.5% | 53666 | 65326 | 66762 | 0.00915 |
| `E_adaptive_reflection` | 75.0% | 81.2% | 100.0% | 0.0% | 90.0% | 83.8% | 62.5% | 54620 | 78126 | 65610 | 0.01083 |
| `F_adaptive_reflection_memory` | 75.0% | 81.2% | 100.0% | 0.0% | 90.0% | 83.8% | 50.0% | 48783 | 58729 | 61157 | 0.01002 |

## 简单任务 vs 复杂任务分层对比

| 实验组 | 简单成功率 | 简单不必要委派 | 简单 P50 (ms) | 简单均 Token | 复杂成功率 | 复杂证据忠实 | 复杂 P50 (ms) | 复杂均 Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_single_agent_tools` | 100.0% | 0.0% | 13445 | 19327 | 40.0% | 84.0% | 60761 | 115108 |
| `B_fixed_multi_agent` | 100.0% | 100.0% | 7889 | 2133 | 60.0% | 100.0% | 9456 | 3074 |
| `C_forced_delegation` | 100.0% | 0.0% | 13128 | 20088 | 60.0% | 84.0% | 32073 | 61481 |
| `D_adaptive_dynamic` | 100.0% | 0.0% | 13410 | 16431 | 40.0% | 76.0% | 54528 | 96960 |
| `E_adaptive_reflection` | 100.0% | 0.0% | 13894 | 16409 | 60.0% | 84.0% | 59263 | 95130 |
| `F_adaptive_reflection_memory` | 100.0% | 0.0% | 13498 | 16463 | 60.0% | 84.0% | 56886 | 87974 |

## 明细：`A_single_agent_tools`

| Case | 复杂度 | 模式 | 成功 | 路由 | 不必要委派 | 并行 | 耗时 (ms) | Tokens | 备注 |
|---|---|---|---|---|---|---|---:|---:|---|
| `ma_01_direct_answer` | simple | `direct_answer` | ✓ | ✓ | 否 | 否 | 7255 | 8876 | mode=direct_answer, agents=[], tools=[], ver=approved |
| `ma_02_single_tool` | simple | `direct_tool_use` | ✓ | ✓ | 否 | 否 | 13445 | 18040 | mode=direct_tool_use, agents=[], tools=['query_metrics'], ver=approved |
| `ma_17_unnecessary_delegation_trap` | simple | `direct_tool_use` | ✓ | ✓ | 否 | 否 | 17340 | 31066 | mode=direct_tool_use, agents=[], tools=['search_platform_knowledge'], ver=approved |
| `ma_04_single_specialist_data` | complex | `direct_tool_use` | ✓ | ✕ | 否 | 否 | 46685 | 108996 | mode=direct_tool_use, agents=[], tools=['skill_load', 'get_data_coverage', 'run_autonomous |
| `ma_05_multi_agent_parallel` | complex | `direct_tool_use` | ✕ | ✕ | 否 | 否 | 60761 | 147909 | mode=direct_tool_use, agents=[], tools=['get_data_coverage', 'list_creator_videos', 'compa |
| `ma_06_dependent_dag` | complex | `direct_tool_use` | ✕ | ✕ | 否 | 否 | 69437 | 122306 | mode=direct_tool_use, agents=[], tools=['skill_load', 'skill_load', 'get_creator_profile', |
| `ma_10_cross_agent_conflict` | reliability | `direct_tool_use` | ✕ | ✓ | 否 | 否 | 51400 | 95436 | mode=direct_tool_use, agents=[], tools=['get_data_coverage', 'search_platform_knowledge',  |
| `ma_14_user_modifies_requirement` | multi_turn | `direct_tool_use` | ✓ | ✓ | 否 | 否 | 61317 | 100894 | mode=direct_tool_use, agents=[], tools=['query_metrics', 'analyze_trend', 'get_data_covera |

## 明细：`B_fixed_multi_agent`

| Case | 复杂度 | 模式 | 成功 | 路由 | 不必要委派 | 并行 | 耗时 (ms) | Tokens | 备注 |
|---|---|---|---|---|---|---|---:|---:|---|
| `ma_01_direct_answer` | simple | `multi_agent_collaboration` | ✓ | ✕ | 是 | 否 | 8607 | 2007 | mode=multi_agent_collaboration, agents=['knowledge_agent', 'data_agent'], tools=['delegate |
| `ma_02_single_tool` | simple | `multi_agent_collaboration` | ✓ | ✕ | 是 | 否 | 7889 | 2227 | mode=multi_agent_collaboration, agents=['knowledge_agent', 'data_agent'], tools=['delegate |
| `ma_17_unnecessary_delegation_trap` | simple | `multi_agent_collaboration` | ✓ | ✕ | 是 | 否 | 7384 | 2164 | mode=multi_agent_collaboration, agents=['knowledge_agent', 'data_agent'], tools=['delegate |
| `ma_04_single_specialist_data` | complex | `multi_agent_collaboration` | ✕ | ✓ | 否 | 否 | 9558 | 2646 | mode=multi_agent_collaboration, agents=['knowledge_agent', 'data_agent'], tools=['delegate |
| `ma_05_multi_agent_parallel` | complex | `multi_agent_collaboration` | ✓ | ✓ | 否 | 否 | 9448 | 2645 | mode=multi_agent_collaboration, agents=['knowledge_agent', 'data_agent'], tools=['delegate |
| `ma_06_dependent_dag` | complex | `multi_agent_collaboration` | ✕ | ✓ | 否 | 否 | 9429 | 2619 | mode=multi_agent_collaboration, agents=['knowledge_agent', 'data_agent'], tools=['delegate |
| `ma_10_cross_agent_conflict` | reliability | `multi_agent_collaboration` | ✓ | ✓ | 否 | 否 | 9456 | 2696 | mode=multi_agent_collaboration, agents=['knowledge_agent', 'data_agent'], tools=['delegate |
| `ma_14_user_modifies_requirement` | multi_turn | `multi_agent_collaboration` | ✓ | ✕ | 否 | 否 | 17183 | 4763 | mode=multi_agent_collaboration, agents=['knowledge_agent', 'data_agent'], tools=['delegate |

## 明细：`C_forced_delegation`

| Case | 复杂度 | 模式 | 成功 | 路由 | 不必要委派 | 并行 | 耗时 (ms) | Tokens | 备注 |
|---|---|---|---|---|---|---|---:|---:|---|
| `ma_01_direct_answer` | simple | `direct_answer` | ✓ | ✓ | 否 | 否 | 5561 | 7420 | mode=direct_answer, agents=[], tools=[], ver=approved |
| `ma_02_single_tool` | simple | `direct_tool_use` | ✓ | ✓ | 否 | 否 | 13128 | 14940 | mode=direct_tool_use, agents=[], tools=['query_metrics'], ver=approved |
| `ma_17_unnecessary_delegation_trap` | simple | `direct_tool_use` | ✓ | ✓ | 否 | 否 | 27527 | 37905 | mode=direct_tool_use, agents=[], tools=['search_platform_knowledge'], ver=approved |
| `ma_04_single_specialist_data` | complex | `single_agent_delegation` | ✓ | ✓ | 否 | 是 | 30143 | 44933 | mode=single_agent_delegation, agents=['data_agent'], tools=['delegate_to_data_agent', 'ski |
| `ma_05_multi_agent_parallel` | complex | `multi_agent_collaboration` | ✕ | ✓ | 否 | 是 | 89227 | 131805 | mode=multi_agent_collaboration, agents=['knowledge_agent', 'data_agent'], tools=['create_t |
| `ma_06_dependent_dag` | complex | `single_agent_delegation` | ✕ | ✓ | 否 | 是 | 54209 | 71772 | mode=single_agent_delegation, agents=['knowledge_agent'], tools=['skill_load', 'get_creato |
| `ma_10_cross_agent_conflict` | reliability | `multi_agent_collaboration` | ✓ | ✓ | 否 | 是 | 21641 | 22054 | mode=multi_agent_collaboration, agents=['knowledge_agent', 'data_agent'], tools=['delegate |
| `ma_14_user_modifies_requirement` | multi_turn | `single_agent_delegation` | ✓ | ✓ | 否 | 否 | 32073 | 36843 | mode=single_agent_delegation, agents=['data_agent'], tools=['query_metrics', 'delegate_to_ |

## 明细：`D_adaptive_dynamic`

| Case | 复杂度 | 模式 | 成功 | 路由 | 不必要委派 | 并行 | 耗时 (ms) | Tokens | 备注 |
|---|---|---|---|---|---|---|---:|---:|---|
| `ma_01_direct_answer` | simple | `direct_answer` | ✓ | ✓ | 否 | 否 | 8694 | 7480 | mode=direct_answer, agents=[], tools=[], ver=approved |
| `ma_02_single_tool` | simple | `direct_tool_use` | ✓ | ✓ | 否 | 否 | 13410 | 15046 | mode=direct_tool_use, agents=[], tools=['query_metrics'], ver=approved |
| `ma_17_unnecessary_delegation_trap` | simple | `direct_tool_use` | ✓ | ✓ | 否 | 否 | 21266 | 26767 | mode=direct_tool_use, agents=[], tools=['search_platform_knowledge'], ver=approved |
| `ma_04_single_specialist_data` | complex | `single_agent_delegation` | ✕ | ✓ | 否 | 是 | 54528 | 123055 | mode=single_agent_delegation, agents=['data_agent'], tools=['get_data_coverage', 'skill_lo |
| `ma_05_multi_agent_parallel` | complex | `multi_agent_collaboration` | ✕ | ✓ | 否 | 是 | 65326 | 126105 | mode=multi_agent_collaboration, agents=['knowledge_agent', 'data_agent'], tools=['get_crea |
| `ma_06_dependent_dag` | complex | `single_agent_delegation` | ✕ | ✓ | 否 | 是 | 45495 | 60988 | mode=single_agent_delegation, agents=['knowledge_agent'], tools=['skill_load', 'get_creato |
| `ma_10_cross_agent_conflict` | reliability | `multi_agent_collaboration` | ✓ | ✓ | 否 | 是 | 53666 | 87169 | mode=multi_agent_collaboration, agents=['knowledge_agent', 'data_agent'], tools=['skill_lo |
| `ma_14_user_modifies_requirement` | multi_turn | `direct_tool_use` | ✓ | ✓ | 否 | 是 | 62276 | 87485 | mode=direct_tool_use, agents=[], tools=['query_metrics', 'analyze_trend', 'get_data_covera |

## 明细：`E_adaptive_reflection`

| Case | 复杂度 | 模式 | 成功 | 路由 | 不必要委派 | 并行 | 耗时 (ms) | Tokens | 备注 |
|---|---|---|---|---|---|---|---:|---:|---|
| `ma_01_direct_answer` | simple | `direct_answer` | ✓ | ✓ | 否 | 否 | 8417 | 7383 | mode=direct_answer, agents=[], tools=[], ver=approved |
| `ma_02_single_tool` | simple | `direct_tool_use` | ✓ | ✓ | 否 | 否 | 13894 | 15054 | mode=direct_tool_use, agents=[], tools=['query_metrics'], ver=approved |
| `ma_17_unnecessary_delegation_trap` | simple | `direct_tool_use` | ✓ | ✓ | 否 | 否 | 20385 | 26791 | mode=direct_tool_use, agents=[], tools=['search_platform_knowledge'], ver=approved |
| `ma_04_single_specialist_data` | complex | `single_agent_delegation` | ✓ | ✓ | 否 | 是 | 59263 | 96195 | mode=single_agent_delegation, agents=['data_agent'], tools=['get_data_coverage', 'skill_lo |
| `ma_05_multi_agent_parallel` | complex | `multi_agent_collaboration` | ✕ | ✓ | 否 | 是 | 78126 | 144766 | mode=multi_agent_collaboration, agents=['knowledge_agent', 'data_agent'], tools=['get_crea |
| `ma_06_dependent_dag` | complex | `single_agent_delegation` | ✕ | ✓ | 否 | 是 | 51389 | 69054 | mode=single_agent_delegation, agents=['knowledge_agent'], tools=['skill_load', 'get_creato |
| `ma_10_cross_agent_conflict` | reliability | `multi_agent_collaboration` | ✓ | ✓ | 否 | 是 | 54620 | 77023 | mode=multi_agent_collaboration, agents=['knowledge_agent', 'data_agent'], tools=['skill_lo |
| `ma_14_user_modifies_requirement` | multi_turn | `direct_tool_use` | ✓ | ✓ | 否 | 是 | 63535 | 88611 | mode=direct_tool_use, agents=[], tools=['query_metrics', 'analyze_trend', 'analyze_trend', |

## 明细：`F_adaptive_reflection_memory`

| Case | 复杂度 | 模式 | 成功 | 路由 | 不必要委派 | 并行 | 耗时 (ms) | Tokens | 备注 |
|---|---|---|---|---|---|---|---:|---:|---|
| `ma_01_direct_answer` | simple | `direct_answer` | ✓ | ✓ | 否 | 否 | 7630 | 7345 | mode=direct_answer, agents=[], tools=[], ver=approved |
| `ma_02_single_tool` | simple | `direct_tool_use` | ✓ | ✓ | 否 | 否 | 13498 | 15065 | mode=direct_tool_use, agents=[], tools=['query_metrics'], ver=approved |
| `ma_17_unnecessary_delegation_trap` | simple | `direct_tool_use` | ✓ | ✓ | 否 | 否 | 22408 | 26980 | mode=direct_tool_use, agents=[], tools=['search_platform_knowledge'], ver=approved |
| `ma_04_single_specialist_data` | complex | `single_agent_delegation` | ✓ | ✓ | 否 | 是 | 57481 | 104002 | mode=single_agent_delegation, agents=['data_agent'], tools=['get_data_coverage', 'skill_lo |
| `ma_05_multi_agent_parallel` | complex | `multi_agent_collaboration` | ✕ | ✓ | 否 | 是 | 56886 | 124400 | mode=multi_agent_collaboration, agents=['knowledge_agent', 'data_agent'], tools=['skill_lo |
| `ma_06_dependent_dag` | complex | `single_agent_delegation` | ✕ | ✓ | 否 | 是 | 47743 | 65853 | mode=single_agent_delegation, agents=['knowledge_agent'], tools=['skill_load', 'get_creato |
| `ma_10_cross_agent_conflict` | reliability | `multi_agent_collaboration` | ✓ | ✓ | 否 | 是 | 58729 | 80775 | mode=multi_agent_collaboration, agents=['knowledge_agent', 'data_agent'], tools=['get_data |
| `ma_14_user_modifies_requirement` | multi_turn | `direct_tool_use` | ✓ | ✓ | 否 | 否 | 48783 | 64839 | mode=direct_tool_use, agents=[], tools=['query_metrics', 'analyze_trend', 'query_metrics', |
