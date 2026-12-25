---
name: technical-support
description: 针对报错、显存溢出、环境差异或版本不兼容类评论，先检索已有排障方案，缺少关键环境条件时仅追问一个最关键问题。
tags: [troubleshooting, support, clarification]
---

处理观众报错、运行失败、界面/行为与教程不一致的评论时：

1. **先查已知排障与更正**：调用 `get_video_info`（如含指代）并用精确报错词/参数词调用 `rag_search`，重点留意 `pinned_errata` 与 `approved_qa`（例如老显卡 `float16`、React 19 StrictMode、Exit Code 137、CUDA OOM）。
2. **核对平台兼容性**：
   - 若提问涉及知识库明确覆盖的硬件/软件（如 RTX 4060 8GB、RTX 3060/2060、RTX 5080 `sm_120`、Apple M2/M3、Windows Docker/WSL2），直接用真实证据回复（`reply_with_citation`）；
   - 若提问涉及知识库完全未覆盖的硬件或生态（如 AMD ROCm、华为昇腾 NPU、MindSpore、Kubernetes、Flutter），绝不硬套方案，直接记录知识缺口（`knowledge_gap`）。
3. **缺少必要排查条件时单点追问**：
   - 若问题过于笼统（如“跑不起来了报错”“菜单和你的不一样”）且现有资料无法确定原因，调用 `submit_review_draft(action="ask_clarification", ...)`，**每次只追问 1 个最关键条件**（如显卡型号与显存、软件版本号或完整报错行）。

需要常见排障追问清单时，按需读取 `references/diagnostic_checklist.md`。
