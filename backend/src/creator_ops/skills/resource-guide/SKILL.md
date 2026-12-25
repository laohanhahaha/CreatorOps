---
name: resource-guide
description: 处理配套脚本、工程文件、配置文件下载咨询，以及网盘/链接失效反馈，确保优先返回置顶更正入口。
tags: [resources, errata, links]
---

处理观众索要资料、询问旧链接或反馈资源失效时：

1. **优先检索权威入口**：调用 `rag_search` 检索本期资料（必要时显式传 `source_types=["pinned_errata", "resource_link"]`）。
2. **严禁使用已过时入口**：若检索到 `pinned_errata`（置顶更正），明确告知旧入口已失效并给出最新入口与来源标注，提交 `reply_with_citation`。
3. **区分“旧链接已被更正”与“当前最新链接挂了”**：
   - 如果观众问“旧网盘打不开了现在去哪下”，且知识库里已有 `pinned_errata` 给出新入口，直接按最新更正回复（`reply_with_citation`）；
   - 如果观众反馈**当前生效中的资料入口失效/404/挂了**且知识库中没有更新替代入口，调用 `submit_review_draft(action="check_resource", ...)` 提醒作者核实资源链接后再发布回复。

需要资源与链接核验策略时，按需读取 `references/link_policy.md`。
