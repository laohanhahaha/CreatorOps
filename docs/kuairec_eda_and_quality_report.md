# KuaiRec 真实数据集探索与数据质量报告（M2）

## 1. 数据来源、版本与授权

- **数据集名称**：KuaiRec（快手公开短视频推荐与运营数据集）
- **官方来源**：[GitHub chongminggao/KuaiRec](https://github.com/chongminggao/KuaiRec) · [kuairec.com](https://kuairec.com/) · [Zenodo Record 18164998](https://zenodo.org/records/18164998)
- **数据版本**：`KuaiRec 2.0` + 2024-06-02 文本标题分类补充表 + 2026-01-03 多级原始分类补充表（ETL 版本标记：`kuairec_v2.0_zenodo_18164998_etl_v1`）
- **授权协议**：Creative Commons Attribution-ShareAlike 4.0 International（CC BY-SA 4.0 / Zenodo CC-BY-4.0）
- **论文引用**：
  > Gao, Chongming, Shijun Li, Wenqiang Lei, Jiawei Chen, Biao Li, Peng Jiang, Xiangnan He, Jiaxin Mao, and Tat-Seng Chua. *KuaiRec: A Fully-Observed Dataset and Insights for Evaluating Recommender Systems.* CIKM '22, pp. 540–550, 2022.

原始文件均只读保留于 `data/kuairec/raw/`，清单与 MD5/SHA256 校验值记录于 `data/kuairec/raw/manifest.json`，严禁修改原始文件。

---

## 2. 原始文件规模与统计口径差异

| 文件 | 大小 (MB) | 记录数 | 业务口径与用途 |
|---|---:|---:|---|
| `item_daily_features.csv` | 81.88 | 343,341 | **核心运营数据源**：10,728 条视频在 2020-07-05 至 2020-09-05（63 个连续自然日）的全站逐日统计 |
| `kuairec_caption_category.csv` | 1.87 | 10,728 | 视频封面文字、简介标题、话题标签与 1/2/3 级主分类 |
| `video_raw_categories_multi.csv` | 1.64 | 26,826 | 多级原始分类预测明细（每视频均值 2.51 条，层级 0–6；独立建表避免关联重算） |
| `item_categories.csv` | 0.11 | 10,728 | 编码分类 ID 列表 |
| `small_matrix.csv` | 387.34 | 4,676,570 | 抽样 1,411 用户 × 3,327 视频的 99.6% 稠密观看矩阵（**仅用于抽样观看比摘要，不等同全站运营统计**） |
| `big_matrix.csv` | 1,033.33 | 12,530,806 | 抽样 7,176 用户 × 10,728 视频的 16.3% 稀疏观看矩阵（同上，严格隔离口径） |
| `user_features.csv` | 0.71 | 7,176 | 7,176 名抽样观众特征（`user_id` 与 `author_id` 属独立匿名编号空间，严禁直接关联） |

---

## 3. 跨表 ID 一致性与 v2.0 重排核验（关键审计）

官方在 `v2.0 (2022-05-16)` 移除了未使用的 `video_id = 1225` 并将 `ID > 1225` 全部减 1。我们针对 Zenodo 18164998 全量下载文件执行了实证比对（完整结果见 `data/kuairec/eda_report.json`）：

- `item_daily_features.csv`：`video_id ∈ [0, 10727]`，共 10,728 条唯一视频，`(video_id, date)` 重复数为 **0**，一视频多作者数为 **0**。
- `video_raw_categories_multi.csv` 与 `item_daily_features.csv` 按 `video_id` 直接关联比对 `upload_date == upload_dt`：
  - `video_id < 1225`：直接匹配率 **100.00%**
  - `video_id >= 1225`：直接匹配率 **100.00%**（若错误再做减 1 位移则跌至 92.43%，且一级分类匹配率从 76.40% 跌至 5.64%）
  - **结论**：Zenodo 18164998 全套文件已统一对齐 KuaiRec v2.0 编号，ETL 直接按 `video_id` 关联，无需二次位移。

---

## 4. 关键数据质量发现与 ETL 治理规则

1. **收藏指标存在分段缺失（非零值）**：
   - `collect_cnt` / `collect_user_num` / `cancel_collect_cnt` 在 `2020-07-05` 至 `2020-07-27`（23 天、69,683 行，占 20.30%）为 **100% NULL**，自 **`2020-07-28`** 起至 `2020-09-05`（40 天）100% 有值。
   - **治理规则**：ETL 严格保留 `NULL` 而不填充 0；计算 `collect_rate` 时分子分母均仅统计 `collect_cnt IS NOT NULL` 的日期行，并在时间覆盖检查与数据证据中显式提示。
2. **播放量大于曝光量普遍存在**：
   - `play_cnt > show_cnt` 达 **72,171 行（21.0%）**，`show_cnt = 0` 但 `play_cnt > 0` 有 842 行（源于自动循环播放、复播或非推荐流播放）。
   - **治理规则**：严禁将 `play_cnt / show_cnt` 命名为“点击率（CTR）”，统一定义为 **`play_to_show_ratio`（播放曝光比）** 并在指标口径中注明。
3. **`play_progress` 与 `play_duration` 口径差异**：
   - `play_progress ∈ [0, 1]`（中位数 0.3538），而 `play_duration / (play_cnt * video_duration)` 受循环复播影响常大于 1。
   - **治理规则**：平均观看时长按 `SUM(play_duration_ms)/1000 / SUM(play_cnt)` 计算；平均播放进度按 `SUM(play_progress * play_cnt) / SUM(play_cnt)`（播放量加权）计算。
4. **`kuairec_caption_category.csv` 4 行未转义换行修复**：
   - 视频 `1378`、`1613`、`5910`、`6331` 的 `caption` 含裸换行符导致物理行折行。ETL 在读取阶段自动拼接续行，完整恢复 **10,728 / 10,728** 条记录且列零错位。
5. **视频时长缺失（3.09%，10,598 行）**：
   - 保留 `NULL` 并归入 `duration_bucket = 'unknown'`，严禁按 0 秒参与除零计算。
6. **作者作品分布稀疏性**：
   - 8,369 名作者中，7,298 名仅 1 条样本视频，925 名有 2–4 条，112 名有 5–9 条，29 名有 10–19 条，5 名有 20+ 条（最高 37 条）。
   - **治理规则**：严禁将不同真实作者拼接为同一“真实账号”；选取 8 名高样本多垂类真实作者（`kr_author_6476`、`5690`、`6229`、`7207`、`6568`、`6783`、`542`、`7121`）+ 1 名单作品真实作者作为演示对象，样本不足时自动切换同类/相似作品基线并声明。

---

## 5. 存储选型评估（SQLite vs DuckDB）

- 实际导入独立分析库 `data/kuairec_analytics.sqlite`（**不修改也不覆盖现有 `data/creator_ops.sqlite`**）：
  - 全量 343,341 行逐日明细 + 10,728 视频 + 8,369 作者 + 26,826 多级分类 + 14,055 抽样观看摘要 + FTS5 文本索引 + 6 个分析视图，总占用仅 **68.83 MB**。
  - 全量 ETL 耗时 **32.03 秒**，重复执行幂等跳过。
  - 复合索引覆盖查询实测（详见质量报告）：作者 14 天趋势查询、全量 30 天分类聚合、分类×时长基线视图均在毫秒级完成。
- **结论**：当前核心逐日明细表规模为 34.3 万行（81.88 MB），SQLite + 复合索引 + 视图即可在零额外二进制依赖下达到毫秒级分析性能，无需强行引入 DuckDB 增加部署复杂度；未来若接入千万行级全量逐日明细，可沿 `KuaiRecRepository` 接口平滑切换 DuckDB/Parquet。

---

## 6. 入库校验结果（`data/kuairec/quality_report.json`）

- 孤儿逐日记录数：`0`（`zero_orphan_daily_rows = true`）
- 总播放量跨层完全守恒：`32,338,538,451`（`kr_video_daily_metrics` = `v_kr_video_summary` = `v_kr_author_summary` = `v_kr_category_summary`，**0 分类扇出重复统计**）
- 收藏缺失值保留：`69,683` 行 `NULL`，最早有效日期 `2020-07-28`
- FTS5 文本索引：`10,728 / 10,728` 完全对齐
