---
name: policy-consult
description: 解答创作者关于创作激励、商单合作、提现税务、原创认定、违规分级与申诉流程等平台规则问题，执行版本治理与生效日期校验。
tags: [policy, rules, version, rag]
---

处理平台规则与政策咨询时，严格执行以下流程：

1. **核实身份与权限**：调用 `get_creator_profile` 确认创作者真实身份层级（`user_role`）；严禁尝试越权提升 `user_role` 检索不开放给该用户的规则。
2. **检索现行规则与补充公告**：调用 `search_platform_knowledge`（默认按当前生效日期过滤 `status=current`）：
   - 仅当用户明确询问过去某日期的历史规则时，才传 `effective_on="YYYY-MM-DD"` 与 `include_superseded_for_history=true`；
   - 若同时命中 `policy_amendment`（补充公告）与基础规则，以补充公告的最新口径为准。
3. **权限不足时的诚实提示**：如果检索返回空结果且涉及收益提现/商单等高阶权限，明确说明“需先满足对应身份/开通条件后适用”，禁止编造未检索到的额度或税率。
4. **提交答复**：调用 `submit_assistant_answer(intent="policy_consult", ...)`，绑定真实 `citation_ids`，写明规则版本号/生效日期及功能入口。

需要规则冲突优先级和历史回溯说明时，按需读取 `references/version_governance.md`。