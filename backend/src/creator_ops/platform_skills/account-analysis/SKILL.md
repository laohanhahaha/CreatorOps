---
name: account-analysis
description: 面向账号级整体表现、周期波动、播放与涨粉效率背离、异常检测、头部单品拉动检验与运营分析报告的自主分析能力。
tags: [account, followers, trends, attribution, data-agent]
---

处理账号整体趋势、播放上涨但转粉效率下降、掉粉归因、剔除头部作品稳健性检验或 30 天运营分析报告等开放式问题时，根据数据源与中间结果自主决策分析路径：

- 多步诊断优先调用 `run_autonomous_analysis`。首项指标决定主要归因对象，保留用户指定的时间窗口、筛选和剔除条件。若还要分解组内效率和结构变化，将 `contribution_dimension` 设为对应维度。先读关键结论和证据编号，再按缺口补查。
- **定位口径与数据范围**：明确区分 `kuairec_real`（历史公开样本集合，不代表作者后台全量数据，实际日期以工具返回为准）与 `platform_simulated`（含模拟粉丝总量与账号违规/改题材事件）。
- **核心分析能力按需组合**：
  - 周期对比与趋势：`compare_periods`、`analyze_trend`（模拟账号也可用 `get_follower_trends`）
  - 异常与偏斜检测：`detect_anomalies`、`analyze_distribution`（检查 Top-1 占比与均值/中位数偏斜）
  - 贡献度与结构变化：`analyze_contribution`（拆解播放规模 vs 转粉效率、分类/时长结构权重 Mix vs 组内效率 Rate，排查辛普森悖论）
  - 剔除单品/假设恢复测算：`calculate_what_if`（`exclude_outlier_impact`、`rate_recovery`、`daily_pace_target`）
- **关键规范**：
  - 比率指标按分子分母聚合计算；百分比变化（`%`）与百分点变化（`pp`）严格区分。
  - 日播放用户数（`daily_play_users`）严禁跨日累加为周期去重人数；`follows_per_1000_plays` 严禁解释为非粉丝用户级转化率。
  - 若问题涉及“是否平台改了推荐规则”，可并行调用 `search_platform_knowledge`，但必须核对规则生效时间与数据来源边界，禁止跨时空错误归因。

可按需读取 `references/follower_churn_checklist.md`（或 `video-diagnosis` 下的分析方法与报告规范）。
