---
name: content-strategy
description: 基于真实分类/时长/生命周期多维表现、相关性分析、剔除低效作品筛选与语义相似高表现作品对比，输出可验证的内容策略与下一期选题建议。
tags: [strategy, content, categories, similarity, data-agent]
---

处理“什么类型/时长更适合我的账号”“排除低转粉作品后哪些分类更值得继续做”“找与某条视频相似但表现更好的作品”“下一期尝试什么选题”等问题时，自主组合通用查询与语义检索工具：

- **灵活筛选与多维对比**：
  - 使用 `query_metrics`（支持 `filters`、`having` 指标阈值过滤、`exclude_video_ids`、`order_by`）精准筛选样本子集；
  - 使用 `analyze_content_categories` 对比 `category`、`category_l2`、`duration_bucket`、`lifecycle_stage` 表现与流量占比；
  - 使用 `analyze_correlation` 检验两个指标间的 Pearson/Spearman 相关性（仅作相关性参考，严禁推导因果）；
  - 使用 `find_similar_videos` 独立计算内容语义相似度与无偏同类基线，识别高表现相似作品的共性特征；
  - 模拟账号也可按需使用 `get_content_insights`。
- **样本量与结论边界**：
  - 当单作者历史作品数较少时，主动补充公开同类基线（`scope="public_benchmark"`）并明确说明样本范围限制。
  - 明确区分观测相关性、内容特征共性与待验证假设，禁止编造平台推荐算法结论，建议以小步 A/B 选题实验验证。

可按需读取 `references/strategy_playbook.md`。
