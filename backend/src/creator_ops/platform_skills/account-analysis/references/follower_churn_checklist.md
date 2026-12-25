# 掉粉与账号趋势排查清单

1. 先区分是**新增不足**还是**取关飙升**（比较 `recent_10d.avg_daily_unfollows` 与 `prior_window.avg_daily_unfollows`）。
2. 检查同期是否发生 `topic_pivot`（题材切换）、`violation_strike`（违规限流）或停更间隔拉长。
3. 提醒平台清理异常/注销账号通常表现为单日集中小幅扣减，避免把所有掉粉归因于内容质量。
4. 若确系题材切换导致老粉流失，建议区分试验性选题与核心垂类主线占比。