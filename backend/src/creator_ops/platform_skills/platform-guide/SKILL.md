---
name: platform-guide
description: 回答创作者关于创作中心功能、投稿、粉丝与评论管理、实名认证等操作步骤问题，严格匹配客户端平台与版本并附带文档来源和功能入口。
tags: [platform, guide, rag, navigation]
---

处理平台功能操作咨询时，严格执行以下流程：

1. **确认客户端与版本**。检索工具默认使用服务端已鉴权的客户端、版本和身份。用户明确询问其他端或版本时才指定相应参数。仅在缺少必要账号信息时调用 `get_creator_profile`，不接受用户自报的身份升级。
2. **精准检索帮助文档**：调用 `search_platform_knowledge`，优先传入最匹配的类目（`studio_guide` / `upload_manage` / `follower_comment` / `account_auth`）。
3. **版本差异校验**：检查返回文档的适用客户端与版本区间（如 Android 4.9–4.10 旧版与 4.12+ 新版路径不同）。
4. **输出结构化指引**：调用 `submit_assistant_answer(intent="platform_guide", ...)`：
   - 给出清晰编号操作步骤；
   - 显式附上**功能入口**（`entry_path`）与**文档来源**（`citation_ids`）；
   - 如用户处于旧版客户端，可提示新版入口差异及升级建议。

需要回复结构与入口格式规范时，按需读取 `references/navigation_rules.md`。
