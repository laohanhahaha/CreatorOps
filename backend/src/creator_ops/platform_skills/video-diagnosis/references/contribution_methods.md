# 贡献度分解与结构变化方法（L3）

## 1. 乘积指标分解（Exact Multiplicative / Shapley）
针对 `新增关注 = 播放量 × 单次播放关注效率`：
- 播放规模贡献（基期效率） + 效率变化贡献（基期规模） + 交互项 = 精确总变化（残差为 0）。
- 对称 Shapley 分配将交互项均分给两个因子，便于直观比较规模与效率的主导权。

## 2. 加法维度贡献（Additive Contribution）
针对播放量、曝光量、新增关注等可加指标按视频/分类/时长拆解，自动识别单一分组贡献超过整体变化 50% 的头部主导风险（`outlier_dominance`），此时建议追加 `calculate_what_if(scenario_type="exclude_outlier_impact")` 检验稳健性。

## 3. 比率指标结构 vs 效率分解（Kitagawa-Bennet Mix vs Rate）
针对 `follows_per_1000_plays`、`completion_rate`、`like_rate`、`collect_rate` 等比率指标，精确拆解为四项（严格加和还原总体变化）：
- `within_group_rate_effect`（各分组自身效率变化）
- `mix_weight_shift_effect`（分组播放占比权重偏移）
- `new_groups_effect`（本期新增分组影响）
- `disappeared_groups_effect`（上期消失分组影响）

**辛普森悖论排查**：当整体比率变化方向与多数持续分组自身变化方向相反且由 `mix_weight_shift_effect` 主导时，应明确告知创作者并非各内容本身变差，而是低效率题材占比上升稀释了总体均值。
