---
name: goal-assessment
description: 按需业务规则评估 Skill：仅当用户明确询问创作激励/商单/特定功能的开通资格、逐项缺口、滚动窗口失效风险或达标测算时加载使用。
tags: [eligibility, rules, what-if, on-demand]
---

仅在用户明确咨询账号准入条件、资格缺口或达标时间测算（如“我离创作激励还差多少”“未来30天每天1万播放能否达标”）时使用本规范；普通数据分析或泛问运营策略无需主动执行资格评估。

1. 调用 `evaluate_eligibility(rule_id=...)` 获取确定性达标表、当前值、门槛、缺口、近 7 天日均播放与未来 3 天即将失效播放量；若同时问及政策条款或版本变化，按需配合 `search_platform_knowledge` 或 `delegate_to_knowledge_agent`。
2. 涉及假设条件未来测算（如日均增速推演、假设每日新增播放、优先提播放还是提粉丝）时，使用 `calculate_what_if(scenario_type="daily_pace_target", ...)` 完成确定性算术推演，并显式区分「实际账号现状」与「假设情景测算」。
3. 若题设包含假设粉丝数（如“假如我只有 400 粉丝”），先按题设独立核算，再分开说明当前账号实际数据，严禁混淆。

可按需读取 `references/eligibility_playbook.md`。
