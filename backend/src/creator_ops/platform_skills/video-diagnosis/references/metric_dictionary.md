# 核心指标口径与禁用误解清单（L3）

1. **比率先聚后除**：`completion_rate`、`like_rate`、`collect_rate`、`follows_per_1000_plays` 均按 `SUM(分子) / SUM(分母)` 计算，禁止对每日比率做简单算术平均。
2. **播放曝光比 ≠ 点击率（CTR）**：KuaiRec 中 21% 的日常记录存在 `play_cnt > show_cnt`（自动播放/循环复播），`play_to_show_ratio` 严禁称为点击率。
3. **日播放用户数不可跨日累加**：`daily_play_users` 为单日去重人数，多日窗口只可取日均值，不可相加解释为周期去重人数。
4. **每千次播放涨粉数 ≠ 非粉丝用户关注转化率**：`follows_per_1000_plays = SUM(follow_cnt) * 1000 / SUM(play_cnt)` 为播放次级效率。
5. **收藏缺失期区分**：KuaiRec `2020-07-05` 至 `2020-07-27` 无收藏日志（NULL），计算收藏率自动剔除该窗口，不得当作 0 处理。
6. **百分比（%）vs 百分点（pp）**：比率指标的变化差值使用「百分点（pp）」，相对变化率使用「%」，两者不可混写。
7. **自然日统计 ≠ 发布后 24 小时统计**：KuaiRec `item_daily_features` 为自然日粒度，生命周期对齐须使用 `days_since_upload` / `lifecycle_stage`。
