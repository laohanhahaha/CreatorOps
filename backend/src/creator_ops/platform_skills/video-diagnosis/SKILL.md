---
name: video-diagnosis
description: 面向单条作品或作品集合的多维诊断与归因分析（指标查询、周期对比、异常检测、贡献度拆解、相似作品基线对比与 24h 模拟漏斗），严格区分数据事实、数学贡献度、统计相关性、可能原因与待验证假设。
tags: [diagnosis, analytics, data-agent, video, attribution]
---

处理视频表现波动、异常下滑、高收藏低关注或同类作品差距等问题时，由 Agent 根据实际数据源与问题复杂度自主选择工具与下钻方向，不机械套用固定顺序：

- **确认口径与覆盖（按需）**：若不确定指标定义、可用维度或历史时间范围（如 KuaiRec 为 2020-07-05 至 2020-09-05 且收藏日志始于 2020-07-28），可先调 `get_data_coverage`、`list_metrics` 或 `describe_metric`。
- **通用 Data Agent 分析（支持 KuaiRec 真实数据与模拟数据）**：
  - 指标筛选/排序/剔除：`query_metrics`、`compare_videos`
  - 周期/趋势/异常：`compare_periods`、`analyze_trend`、`detect_anomalies`
  - 结构与效率归因：`analyze_contribution`（乘积分解、加法贡献、比率 Mix vs Rate 与辛普森悖论检测）
  - 相似内容无偏基线：`find_similar_videos`（语义相似度与业务表现独立计算）
  - 多步归因与假设验证优先用 `run_autonomous_analysis`。明确要求拆解时传 `contribution_dimension`，单项查询继续直接用对应算子。
- **模拟平台 24h 精细诊断（仅 `platform_simulated` 可用）**：可使用 `list_creator_videos`、`analyze_conversion_funnel`、`get_traffic_sources`、`get_audience_retention`。
- **口径与因果红线**：
  - 严禁将 KuaiRec 的 `play_to_show_ratio`（播放曝光比）等同为封面点击率（CTR）。
  - 严禁将假设测算（`user_hypothetical`）描述为已发生的真实数据，严禁将历史数据集说成实时数据。
  - 严禁将相关性或单一指标变化武断归因为平台推荐算法或封面/标题的必然因果。
  - 复杂诊断报告按「核心结论 / 关键指标变化 / 对照基线 / 主要影响因素 / 已验证与未验证假设 / 可执行建议 / 数据来源与限制」组织；简单查询直接简明作答，最终绑定 `evidence_ids`（与用到的 `citation_ids`）提交。

按需通过 `skill_read_resource` 渐进式加载 L3 专业方法论：
- `references/diagnosis_framework.md`
- `references/analytics_methodology.md`
- `references/contribution_methods.md`
- `references/metric_dictionary.md`
- `references/similar_video_comparison.md`
- `references/report_standard.md`
