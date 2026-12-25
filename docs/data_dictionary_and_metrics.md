# CreatorOps · 数据字典、指标语义层与分析方法说明

## 1. 数据源隔离与来源标识

系统在全链路（查询结果、`DataEvidence`、`ChartSpec`、前端与核验子图）中严格区分四类数据来源：

| `data_source` 标签 | 含义 | 存储位置 | 使用边界 |
|---|---|---|---|
| `kuairec_real` | 快手公开历史数据集 KuaiRec v2.0 原始逐日运营明细与视频内容元数据 | `data/kuairec_analytics.sqlite`（只读原始 CSV 位于 `data/kuairec/raw/`） | 实际时间范围 `2020-07-05` 至 `2020-09-05`（63 天）；仅覆盖公开样本作品，**严禁描述为实时运营数据或作者后台全量数据** |
| `kuairec_derived` | 基于 `kuairec_real` 通过确定性程序计算的环比、分位数、异常检测与贡献度分解结果 | 运行时计算与精确指纹缓存 | 可由确定性公式完全复核 |
| `platform_simulated` | CreatorOps 模拟视频平台账号、权限、资格规则、24h 流量渠道与秒级留存曲线 | `data/creator_ops.sqlite` | 用于平台规则资格评估与精细渠道/留存扩展演示；**严禁描述为 KuaiRec 真实原始数据** |
| `user_hypothetical` | 用户在提问中提出的 What-If 假设测算（如日增 1 万播放、完播率恢复、剔除单品等） | 运行时确定性计算 | 必须显式标注假设条件与模型限制，**严禁表述为已发生的实际数据** |

---

## 2. KuaiRec 核心表与视图字典（`data/kuairec_analytics.sqlite`）

### Detail 明细层
- **`kr_authors`**（8,369 行）：作者样本汇总表（`author_id`, `creator_key=kr_author_<id>`, `primary_category`, `video_count`, `active_days`, `first_date`, `last_date`, `is_demo_creator`）。
- **`kr_videos`**（10,728 行）：视频维度表（`video_id`, `author_id`, `upload_dt`, `video_duration_sec`, `duration_bucket`, `manual_cover_text`, `caption`, `topic_tags_json`, 1/2/3 级主分类 `first/second/third_level_category_name`, `obs_days`, `obs_continuity_ratio`）。
- **`kr_video_raw_categories`**（26,826 行）：`video_raw_categories_multi.csv` 多级原始分类明细（独立表存储，过滤时使用 `EXISTS` 子查询，避免主聚合扇出重算）。
- **`kr_video_daily_metrics`**（343,341 行）：主键 `(video_id, metric_date)`，源自 `item_daily_features.csv` 全站逐日指标。**保留 `collect_cnt` 等收藏字段在 `2020-07-05`–`2020-07-27` 的 `NULL` 值（69,683 行），绝不填充 0**。
- **`kr_video_interaction_summary`**（14,055 行）：源自抽样用户交互矩阵 `small_matrix.csv`（1,411 用户）与 `big_matrix.csv`（7,176 用户）的 `watch_ratio` 摘要，严格区分于全站逐日指标。
- **`kr_video_content_fts`**（10,728 行）：视频标题、封面文字、标签与分类路径 FTS5 全文索引（与 Milvus `creator_ops_video_content` 组成混合视频语义检索）。

### Analytics 视图层（零冗余存储）
- `v_kr_video_summary`：单视频全观测期聚合与分子分母加权比率视图。
- `v_kr_author_summary`：作者样本作品聚合视图。
- `v_kr_category_summary`：一级主分类聚合视图（总播放与明细表逐位守恒）。
- `v_kr_video_lifecycle`：按 `days_since_upload` 分段的生命周期视图（`day_0_3` / `day_4_7` / `day_8_14` / `day_15_30` / `day_31_plus`）。
- `v_kr_category_duration_baseline`：一级分类 × 时长区间同类基线视图。
- `v_kr_video_rankings`：类目内播放/完播/转粉效率分位排名视图。

---

## 3. 指标语义层核心定义（`metrics/definitions.yaml`，版本 `2026.12.v1`）

| `metric_id` | 中文名 | 计算公式与聚合口径 | 单位 | 关键限制 |
|---|---|---|---|---|
| `shows` | 曝光量 | `SUM(show_cnt)` | 次 | — |
| `plays` | 播放量 | `SUM(play_cnt)` | 次 | — |
| `daily_play_users` | 日播放用户数 | 按日 `SUM(play_user_num)`；多日窗口自动取日均 | 人/日 | **严禁跨日累加为周期去重人数** |
| `valid_plays` / `valid_play_rate` | 有效播放量/率 | `SUM(valid_play_cnt)` / `SUM(play_cnt)` | 次 / % | 时长<=7s需播完，>7s需>7s |
| `long_plays` / `long_play_rate` | 长时间播放量/率 | `SUM(long_time_play_cnt)` / `SUM(play_cnt)` | 次 / % | 时长<=18s需播完，>18s需>=18s |
| `short_plays` / `short_play_rate` | 短时间播放量/率 | `SUM(short_time_play_cnt)` / `SUM(play_cnt)` | 次 / % | 观看时长 `<min(3s, 时长)` |
| `play_to_show_ratio` | 播放曝光比 | `SUM(play_cnt) / SUM(show_cnt)` | % | **不等同点击率 CTR**（21%行因复播/自动播放>100%） |
| `avg_watch_duration_sec` | 平均观看时长 | `(SUM(play_duration_ms)/1000.0) / SUM(play_cnt)` | 秒 | 毫秒已换算秒；循环播放可高于原时长 |
| `avg_play_progress` | 平均播放进度 | `SUM(play_progress * play_cnt) / SUM(play_cnt)` | % | 播放量加权，非日均值简单平均 |
| `completion_rate` | 完播率 | `SUM(complete_play_cnt) / SUM(play_cnt)` | % | 分子分母先聚后除；零分母返回 `null` |
| `likes` / `like_rate` | 点赞量/率 | `SUM(like_cnt) / SUM(play_cnt)` | 次 / % | — |
| `comments` / `comment_rate` | 评论量/率 | `SUM(comment_cnt) / SUM(play_cnt)` | 条 / % | — |
| `collects` / `collect_rate` | 收藏量/率 | 仅统计 `collect_cnt IS NOT NULL` 日期 | 次 / % | **2020-07-28 之前返回 `null`（非 0）** |
| `shares` / `share_rate` | 分享量/率 | `SUM(share_cnt) / SUM(play_cnt)` | 次 / % | — |
| `engagement_rate` | 综合互动率 | `(点赞+评论+分享+非空收藏) / SUM(play_cnt)` | % | 2020-07-28 前不含收藏 |
| `new_follows` / `cancel_follows` / `net_follows` | 视频关联新增/取消/净增关注 | `SUM(follow_cnt)` 等 | 人次 | 仅统计视频关联行为，不含账号历史总粉基数 |
| `follows_per_1000_plays` | 每千次播放涨粉数（转粉效率） | `SUM(follow_cnt) * 1000.0 / SUM(play_cnt)` | 人次/千次播放 | **不等同非粉丝用户级关注转化率** |
| `ctr` | 点击率 | `SUM(clicks) / SUM(impressions)` | % | **仅 `platform_simulated` 可用** |

---

## 4. 分析方法与数学口径说明

1. **比率与变化口径**：所有比率均按 `ratio_of_sums` 计算；百分比指标的绝对差值使用 **百分点（pp）**，相对变化率使用 **%**。
2. **稳健异常检测**：支持 MAD（默认，Modified Z-Score ≥ 3.0）与 IQR（1.5×IQR 围栏），最小样本门槛默认为 5，样本不足直接返回 `insufficient_sample`，绝不输出虚假显著异常。
3. **三类精确贡献度分解（均内置残差校验）**：
   - 乘积分解（Exact Multiplicative + 对称 Shapley）：拆解 `新增关注 = 播放量 × 单次播放关注效率`。
   - 加法维度贡献：按视频/分类/时长拆解增量，自动识别单品占比 ≥50% 的头部主导风险。
   - 比率 Mix vs Rate 分解（Kitagawa-Bennet）：将比率变化精确拆为组内效率变化、结构权重偏移、新增分组与消失分组四项，自动检测**辛普森悖论**。
4. **语义相似与无偏对比**：内容相似度（Milvus + FTS5 + RRF + Qwen3）与业务表现完全独立计算；一般基线取全部语义相似可比作品的中位数，避免仅选高表现视频造成选择偏差。
