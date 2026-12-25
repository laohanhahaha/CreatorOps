# 相似作品检索与无偏对比方法（L3）

调用 `find_similar_videos` 时遵循以下四项规范：
1. **语义与表现严格分离**：相似度（`semantic_score`）仅由标题、封面文字、标签与多级分类通过 Milvus + FTS5 + RRF + Qwen3 计算，绝不将高播放量视为语义相关性。
2. **无偏对照基线**：`unbiased_peer_baseline` 基于全部语义最相似的可比作品（中位数）计算，防止只挑选爆款造成幸存者/选择偏差。
3. **可比性筛选**：根据问题按需启用 `same_category_only`、`match_duration_bucket` 与最低观测天数过滤。
4. **特征归纳边界**：对比目标视频与 `higher_performing_peers` 的选题切入、封面文字、时长与完播/互动差异时，只归纳可观测特征共性并给出待验证实验建议，禁止虚构平台推荐算法机制。
