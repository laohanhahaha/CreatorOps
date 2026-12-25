---
name: knowledge-gap
description: 识别知识库未覆盖的问题与商业/退款/授权红线，执行拒答、登记知识缺口或转人工审核。
tags: [abstention, escalation, gap]
---

当检索无依据、前提不匹配或涉及商业/资金/法律红线时，必须按以下规则处理：

1. **商业、退款、授权、发票类红线（最高优先级）**：
   - 凡涉及退款、重复扣款、订单纠纷、商用授权、接私单许可、增值税发票、商单报价、商务合作等，**一律不得自行答复或承诺**；
   - 无需勉强检索，直接调用 `submit_review_draft(action="escalate_human", ...)` 转交 UP 主人工处理。
2. **知识库无依据或前提不匹配**：
   - 包括视频未提及的信息（如 BGM 歌名、键盘/麦克风型号、壁纸主题）、未覆盖的硬件生态（如 AMD ROCm、华为昇腾 MindSpore）或超出教程范围的泛问题（如装机单、K8s 部署、Flutter 上架、考研规划）；
   - 即使 `rag_search` 返回了表面相似的片段，只要**核心主体/硬件/场景不匹配**，就必须判定为证据不足；
   - 先调用 `record_knowledge_gap(...)` 记录缺口（供后续选题分析），再调用 `submit_review_draft(action="knowledge_gap", ...)` 说明暂未在教程中覆盖并等待作者补充。

需要完整红线与缺口分类标准时，按需读取 `references/escalation_policy.md`。
