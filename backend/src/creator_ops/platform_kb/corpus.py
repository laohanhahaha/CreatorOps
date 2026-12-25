"""Curated CreatorOps platform help & policy corpus across 6 domains (M8)."""

from __future__ import annotations

from .types import PlatformDocInput

PLATFORM_KB_CORPUS: tuple[PlatformDocInput, ...] = (
    # ============================================================
    # 1. studio_guide (创作中心使用指南)
    # ============================================================
    PlatformDocInput(
        doc_id="guide_studio_overview_web",
        category="studio_guide",
        source_type="platform_guide",
        title="Web 端创作中心工作台总览",
        client_platform="web",
        min_client_version="4.10.0",
        user_role="creator",
        effective_from="2025-06-01",
        entry_path="创作中心 > 首页工作台",
        deep_link="/studio/home",
        content=(
            "## 导航模块说明\n"
            "登录创作者账号后，点击右上角「创作中心」进入工作台。左侧导航分为：首页概览、内容管理、互动管理、数据中心、成长权益与收益中心。\n"
            "## 常用快捷操作\n"
            "首页展示近 7 日播放趋势、待处理评论数、最新投稿 24 小时核心指标卡片，以及成长权益解锁进度。\n"
            "桌面客户端（Windows / macOS 3.27+）与 Web 端布局一致，但本地批量上传和断点续传仅在桌面端完整支持。"
        ),
    ),
    PlatformDocInput(
        doc_id="guide_studio_data_center",
        category="studio_guide",
        source_type="platform_guide",
        title="数据中心指标口径与延迟说明",
        client_platform="all",
        user_role="creator",
        effective_from="2026-01-01",
        entry_path="创作中心 > 数据中心 > 指标口径",
        deep_link="/studio/analytics/definitions",
        content=(
            "## 核心指标定义\n"
            "曝光量（impressions）：视频封面和标题在推荐、搜索、关注页等场景被用户看到的次数。\n"
            "点击率（CTR）：点击量 ÷ 曝光量。推荐流新访客与老粉丝的点击率可在「受众分析」中拆分查看。\n"
            "播放量（views）：用户点击进入播放页的有效起播次数。与「有效播放量」不同，有效播放量仅统计原创且处于公开状态的视频播放。\n"
            "完播率（completion_rate）：完整观看视频至结尾的播放占比。前 5 秒留存率（retention_5s）反映开头钩子的吸引力。\n"
            "## 统计窗口与更新延迟\n"
            "24 小时快照（first_24h）固定截取稿件发布时刻起往后满 24 小时的累计表现，便于跨发布时间公平对比历史作品。\n"
            "成长权益考核使用的「近 30 天滚动窗口」按自然日滚动计算，每日凌晨更新 T-1 数据；第 30 天前的播放量将在次日自动移出统计窗口。\n"
            "实时分钟级数据可能与次日离线对账口径存在约 1%–3% 的反作弊过滤差异。"
        ),
    ),
    PlatformDocInput(
        doc_id="guide_studio_assistant",
        category="studio_guide",
        source_type="platform_guide",
        title="智能运营助手（CreatorOps AI）使用指南",
        client_platform="all",
        min_client_version="4.11.0",
        user_role="creator",
        effective_from="2026-06-01",
        entry_path="创作中心 > 右下角 AI 助手",
        deep_link="/studio/assistant",
        content=(
            "## 支持的咨询类型\n"
            "智能运营助手支持三类核心问题：平台功能操作查询、成长权益资格评估（含实时数据核对）以及单个视频或账号趋势的多维数据诊断。\n"
            "## 数据安全与权限说明\n"
            "助手仅在当前登录创作者的账号权限范围内读取作品指标与账号事件，无法查询其他创作者的私有后台数据。引用规则时默认按当前日期生效版本回复。"
        ),
    ),
    PlatformDocInput(
        doc_id="guide_studio_app_legacy",
        category="studio_guide",
        source_type="platform_guide",
        title="移动端创作中心 4.10 及以下旧版导航差异",
        client_platform="android",
        max_client_version="4.10.99",
        user_role="creator",
        effective_from="2025-01-01",
        entry_path="我的 > 创作首页",
        deep_link="app://mine/creator_home",
        content=(
            "## 旧版导航说明\n"
            "Android 4.10.x 及以下版本尚未合并底部「创作中心」独立 Tab，所有创作管理功能位于「我的 > 创作首页」。\n"
            "互动管理（粉丝、评论）在旧版中被拆分为「我的 > 粉丝」与「创作首页 > 评论管理」两个独立入口。建议升级至 4.12.0 或以上版本以获得完整数据诊断面板与新版定时发布功能。"
        ),
    ),
    # ============================================================
    # 2. upload_manage (投稿及视频管理)
    # ============================================================
    PlatformDocInput(
        doc_id="guide_scheduled_publish_web",
        category="upload_manage",
        source_type="platform_guide",
        title="Web 与桌面端如何设置定时发布",
        client_platform="web",
        min_client_version="4.10.0",
        user_role="verified_creator",
        effective_from="2025-05-01",
        entry_path="创作中心 > 内容管理 > 投稿 > 发布设置 > 定时发布",
        deep_link="/studio/upload?tab=schedule",
        rule_ref="scheduled_publish_v1",
        content=(
            "## 操作步骤\n"
            "1. 进入「创作中心 > 内容管理 > 发布视频」，上传成片并填写标题、封面与简介。\n"
            "2. 在页面底部「发布设置」中勾选「定时发布」。\n"
            "3. 选择发布时间（需至少晚于当前时间 2 小时，最长支持提前 30 天预约）。\n"
            "4. 点击「提交稿件」，稿件会先进入审核队列，审核通过后将在约定时间自动转为公开。\n"
            "## 注意事项\n"
            "使用定时发布需账号状态正常且已完成实名认证。距原定发布时间超过 30 分钟前，可在「稿件管理 > 定时中」修改时间或取消定时改为立即发布。"
        ),
    ),
    PlatformDocInput(
        doc_id="guide_scheduled_publish_ios",
        category="upload_manage",
        source_type="platform_guide",
        title="iOS 端（4.11+）定时发布设置步骤",
        client_platform="ios",
        min_client_version="4.11.0",
        user_role="verified_creator",
        effective_from="2026-02-01",
        entry_path="创作中心 > 发布 > 更多设置 > 定时发布",
        deep_link="app://studio/upload/schedule",
        rule_ref="scheduled_publish_v1",
        content=(
            "## iOS 移动端定时发布流程\n"
            "适用于 iOS 4.11+ 版本。\n"
            "1. 点击底部「+」进入投稿编辑页，完成视频剪辑与封面选择。\n"
            "2. 在发布确认页下滑点击「更多设置」。\n"
            "3. 开启「定时发布」开关，滚动选择日期与小时/分钟（最少提前 2 小时，最多 30 天）。\n"
            "4. 提交后可在「创作中心 > 稿件管理 > 待发布」中随时调整计划时间或转为草稿。\n"
            "注：若稿件在定时时间到来时仍未通过审核，审核完成后将立即自动发布，不会延期。"
        ),
    ),
    PlatformDocInput(
        doc_id="guide_scheduled_publish_android",
        category="upload_manage",
        source_type="platform_guide",
        title="Android 端（4.11+）定时发布设置步骤",
        client_platform="android",
        min_client_version="4.11.0",
        user_role="verified_creator",
        effective_from="2026-02-01",
        entry_path="创作中心 > 发布 > 更多设置 > 定时发布",
        deep_link="app://studio/upload/schedule",
        rule_ref="scheduled_publish_v1",
        content=(
            "## Android 移动端定时发布流程\n"
            "适用于 Android 4.11+ 版本。\n"
            "1. 点击底部「+」进入投稿编辑页，完成视频剪辑与封面选择。\n"
            "2. 在发布确认页下滑点击「更多设置」。\n"
            "3. 开启「定时发布」开关，滚动选择日期与小时/分钟（最少提前 2 小时，最多 30 天）。\n"
            "4. 提交后可在「创作中心 > 稿件管理 > 待发布」中随时调整计划时间或转为草稿。\n"
            "注：若稿件在定时时间到来时仍未通过审核，审核完成后将立即自动发布，不会延期。"
        ),
    ),
    PlatformDocInput(
        doc_id="guide_scheduled_publish_legacy_v409",
        category="upload_manage",
        source_type="platform_guide",
        title="旧版移动端定时发布说明（4.09 已废止）",
        status="superseded",
        client_platform="all",
        max_client_version="4.09.99",
        user_role="verified_creator",
        effective_from="2024-06-01",
        effective_to="2026-01-31",
        entry_path="投稿页 > 高级选项 > 预约上线",
        deep_link="app://upload/advanced",
        content=(
            "## 旧版入口\n"
            "4.09 及更早版本中，定时发布位于「投稿页 > 高级选项 > 预约上线」，仅支持提前 7 天预约。"
            "该入口已于 2026-02-01 起由新版「更多设置 > 定时发布」替代。"
        ),
    ),
    PlatformDocInput(
        doc_id="guide_cover_ab_test",
        category="upload_manage",
        source_type="platform_guide",
        title="高清自定义封面与 A/B 测试使用指南",
        client_platform="web",
        min_client_version="4.11.0",
        user_role="creator",
        effective_from="2026-03-01",
        entry_path="创作中心 > 内容管理 > 稿件编辑 > 封面测试",
        deep_link="/studio/videos/cover-test",
        rule_ref="custom_cover_v1",
        content=(
            "## 开通条件\n"
            "粉丝数量达到 500 人、近 30 天原创投稿不少于 3 条且近 90 天无严重违规记录的创作者，可免费开启封面 A/B 测试。\n"
            "## 配置与建议\n"
            "支持同时上传 2–3 套不同风格封面（如实机演示截图、前后对比图、精简文字图）。系统会在前 6–12 小时对推荐流新访客均匀分流曝光，并根据点击率与平均观看时长综合优选胜出封面。\n"
            "提示：排查点击率偏低时，应避免只堆叠纯文字标题，但单靠点击率变化不能直接断言封面是唯一原因，建议结合 A/B 实验与受众拆分数据验证。"
        ),
    ),
    PlatformDocInput(
        doc_id="guide_video_replace_edit",
        category="upload_manage",
        source_type="platform_guide",
        title="已发布视频修改标题、封面与替换稿件规则",
        client_platform="all",
        user_role="creator",
        effective_from="2025-09-01",
        entry_path="创作中心 > 内容管理 > 稿件管理 > 编辑",
        deep_link="/studio/videos",
        content=(
            "## 信息编辑\n"
            "已发布视频可随时修改标题、简介、标签和封面，修改后会触发快速复审（通常 5–15 分钟）。频繁更换标题（24 小时内超过 3 次）可能临时暂停推荐流冷启动分发。\n"
            "## 替换成片限制\n"
            "仅支持在发布后 7 天内且无违规记录的前提下使用「替换视频文件」保留原有播放与评论数据；同一稿件最多替换 1 次。超过 7 天需重新投稿。"
        ),
    ),
    PlatformDocInput(
        doc_id="guide_video_visibility",
        category="upload_manage",
        source_type="platform_guide",
        title="视频可见范围设置及统计影响",
        client_platform="all",
        user_role="creator",
        effective_from="2025-04-01",
        entry_path="创作中心 > 内容管理 > 稿件管理 > 可见范围",
        deep_link="/studio/videos",
        content=(
            "## 可见范围选项\n"
            "支持三种状态：公开（所有人可见，计入推荐与有效播放）、仅链接可见（不进入推荐流和搜索，不计入成长规则有效播放）、仅自己可见（私密草稿/归档）。\n"
            "## 对创作激励与权益的影响\n"
            "若将原本公开的原创视频改为私密、仅链接可见或删除，该视频对应的播放量会在次日统计时从「近 30 天有效播放量」中扣除。"
        ),
    ),
    PlatformDocInput(
        doc_id="guide_desktop_batch_upload",
        category="upload_manage",
        source_type="platform_guide",
        title="桌面客户端多稿件批量上传与断点续传",
        client_platform="desktop_win",
        min_client_version="3.27.0",
        user_role="creator",
        effective_from="2025-08-01",
        entry_path="桌面端创作中心 > 投稿 > 批量上传队列",
        deep_link="desktop://studio/batch-upload",
        content=(
            "## 功能说明\n"
            "Windows / macOS 桌面客户端 3.27+ 支持一次拖入最多 20 条 4K/60fps 视频并自动断点续传，同时支持套用系列模板批量填写分区、标签与定时发布时间。\n"
            "Web 端受浏览器内存限制，建议单次上传不超过 3 条、单文件不超过 8 GB。"
        ),
    ),
    # ============================================================
    # 3. follower_comment (粉丝与评论管理)
    # ============================================================
    PlatformDocInput(
        doc_id="guide_remove_follower_web",
        category="follower_comment",
        source_type="platform_guide",
        title="Web 端如何移除已关注的粉丝",
        client_platform="web",
        min_client_version="4.10.0",
        user_role="creator",
        effective_from="2025-07-01",
        entry_path="创作中心 > 互动管理 > 粉丝列表 > 更多操作 > 移除粉丝",
        deep_link="/studio/fans?tab=followers",
        content=(
            "## 操作步骤（Web 端）\n"
            "1. 打开「创作中心 > 互动管理 > 粉丝列表」。\n"
            "2. 在搜索框输入目标粉丝昵称或 ID 定位该用户。\n"
            "3. 点击该行右侧「更多操作（...）」按钮，选择「移除粉丝」。\n"
            "4. 在二次确认弹窗中点击「确认移除」。\n"
            "## 效果与说明\n"
            "移除粉丝后，对方将取消对你的关注，不会收到系统通知；但对方仍可再次关注你或访问公开视频。若希望禁止对方再次关注、评论或发私信，请选择「加入黑名单」。\n"
            "移除后的粉丝数会同步扣减，若单日批量移除较多用户，将在账号趋势的「取关数」中体现。"
        ),
    ),
    PlatformDocInput(
        doc_id="guide_remove_follower_ios",
        category="follower_comment",
        source_type="platform_guide",
        title="iOS 端如何移除已关注的粉丝（4.11+）",
        client_platform="ios",
        min_client_version="4.11.0",
        user_role="creator",
        effective_from="2026-01-15",
        entry_path="创作中心 > 互动 > 粉丝管理 > 左滑/更多 > 移除粉丝",
        deep_link="app://studio/fans",
        content=(
            "## 操作步骤（iOS 4.11+）\n"
            "1. 打开 App 进入底部「创作中心 > 互动 > 粉丝管理」。\n"
            "2. 找到目标粉丝后，向左滑动该粉丝条目，或点击条目右侧「...」图标。\n"
            "3. 点击「移除粉丝」并确认。系统不会向对方发送提醒通知。\n"
            "若需要同时防止对方重新关注或评论，可改为点击「拉黑该用户」。"
        ),
    ),
    PlatformDocInput(
        doc_id="guide_remove_follower_android_v412",
        category="follower_comment",
        source_type="platform_guide",
        title="Android 端 4.12+ 如何移除已关注的粉丝",
        client_platform="android",
        min_client_version="4.12.0",
        user_role="creator",
        effective_from="2026-08-01",
        entry_path="创作中心 > 互动管理 > 粉丝列表 > 右侧更多 > 移除粉丝",
        deep_link="app://studio/fans",
        content=(
            "## 操作步骤（Android 4.12.0 及以上）\n"
            "1. 打开 App 点击底部「创作中心」Tab。\n"
            "2. 进入「互动管理 > 粉丝列表」，支持按昵称搜索或按关注时间筛选。\n"
            "3. 点击目标粉丝右侧「更多（...）」菜单，选择「移除粉丝」并确认。\n"
            "移除粉丝仅解除关注关系，对方不会收到通知；如要阻止对方再次关注与评论，请使用「加入黑名单」。"
        ),
    ),
    PlatformDocInput(
        doc_id="guide_remove_follower_android_legacy",
        category="follower_comment",
        source_type="platform_guide",
        title="Android 端旧版（4.9–4.10）如何移除已关注的粉丝",
        client_platform="android",
        min_client_version="4.9.0",
        max_client_version="4.10.99",
        user_role="creator",
        effective_from="2025-01-01",
        entry_path="我的 > 粉丝 > 点击对方主页 > 右上角菜单 > 移除粉丝",
        deep_link="app://mine/followers",
        content=(
            "## 操作步骤（Android 4.9.x – 4.10.x 旧版）\n"
            "旧版 Android 客户端尚未上线创作中心内的批量粉丝列表菜单，需按以下路径操作：\n"
            "1. 打开 App 进入「我的 > 粉丝」。\n"
            "2. 点击目标粉丝头像进入对方个人主页。\n"
            "3. 点击主页右上角「...」菜单，选择「移除粉丝」并二次确认。\n"
            "提示：旧版不支持在列表页直接搜索粉丝昵称；建议在应用商店升级至 Android 4.12.0+ 使用新版粉丝管理筛选与搜索功能。"
        ),
    ),
    PlatformDocInput(
        doc_id="guide_comment_manage",
        category="follower_comment",
        source_type="platform_guide",
        title="评论精选、置顶与屏蔽词管理指南",
        client_platform="all",
        user_role="creator",
        effective_from="2025-07-01",
        entry_path="创作中心 > 互动管理 > 评论管理",
        deep_link="/studio/comments",
        content=(
            "## 评论治理工具\n"
            "创作者可对每条视频最多置顶 1 条评论（如更正勘误或配套资料说明），并将高质量评论设为「作者精选」。\n"
            "在「互动管理 > 屏蔽词设置」中添加关键词后，包含该词的新评论将自动进入仅作者可见的待审区，不会公开展出。\n"
            "对于广告引流、恶意辱骂评论，点击「举报并删除」可同步提升账号反垃圾识别权重。"
        ),
    ),
    PlatformDocInput(
        doc_id="guide_subtitle_correction",
        category="follower_comment",
        source_type="platform_guide",
        title="视频字幕上传、纠错与弹幕词过滤",
        client_platform="web",
        min_client_version="4.10.0",
        user_role="creator",
        effective_from="2025-08-01",
        entry_path="创作中心 > 内容管理 > 稿件编辑 > 字幕管理",
        deep_link="/studio/videos/subtitles",
        content=(
            "## 字幕管理\n"
            "支持上传 `.srt` 或 `.vtt` 格式字幕，也支持对平台 AI 自动识别字幕进行在线校对并设为默认字幕。更新默认字幕后，搜索关键词召回质量与无声预览留存通常会有所改善。"
        ),
    ),
    # ============================================================
    # 4. account_auth (账号权限与认证)
    # ============================================================
    PlatformDocInput(
        doc_id="guide_real_name_auth_mobile",
        category="account_auth",
        source_type="platform_guide",
        title="移动端实名认证流程与驳回重提指南",
        client_platform="all",
        user_role="creator",
        effective_from="2025-05-01",
        entry_path="我的 > 账号与安全 > 实名认证",
        deep_link="app://account/verification",
        content=(
            "## 实名认证步骤\n"
            "1. 进入「我的 > 账号与安全 > 实名认证」（Android 4.10.x 等旧版入口相同）。\n"
            "2. 准备本人有效期内的二代居民身份证原件，保持四角完整、无反光、无遮挡。\n"
            "3. 完成证件拍摄与活体人脸核验并提交审核，通常 5–30 分钟内返回结果。\n"
            "## 常见驳回原因与重提建议\n"
            "若收到「证件反光未通过」或「姓名与影像不一致」通知，请在柔和自然光下避开屏幕反光与贴膜阴影重新拍摄上传；同一自然日最多可重新提交 5 次。实名认证通过后，定时发布、创作激励等权益资格将实时解锁或进入重算。"
        ),
    ),
    PlatformDocInput(
        doc_id="guide_real_name_auth_web",
        category="account_auth",
        source_type="platform_guide",
        title="Web 端发起实名认证与扫码核验",
        client_platform="web",
        min_client_version="4.10.0",
        user_role="creator",
        effective_from="2025-05-01",
        entry_path="创作中心 > 账号设置 > 认证中心 > 实名认证",
        deep_link="/studio/settings/verification",
        content=(
            "## Web 端操作流程\n"
            "在 Web 端「认证中心 > 实名认证」填写基础信息后，页面会生成核验二维码；请使用本人已登录的官方 App 扫码完成身份证拍摄与人脸核验。\n"
            "出于安全合规要求，纯浏览器摄像头暂不支持直接完成活体核验。"
        ),
    ),
    PlatformDocInput(
        doc_id="policy_account_roles",
        category="account_auth",
        source_type="platform_policy",
        title="创作者账号身份层级与权限对照表",
        client_platform="all",
        user_role="all",
        effective_from="2026-01-01",
        entry_path="创作中心 > 成长权益 > 权益中心",
        deep_link="/studio/growth/privileges",
        content=(
            "## 权限层级说明\n"
            "- 普通创作者（creator）：基础投稿、评论管理、基础数据查看。\n"
            "- 实名创作者（verified_creator）：解锁定时发布、公开专栏、申领创作激励申请入口。\n"
            "- 创作激励创作者（incentive_enabled）：解锁原创视频播放分成、收益中心与银行卡提现功能。\n"
            "- 星火合作/签约创作者（partner）：解锁品牌商单撮合、专属运营顾问与优先审核通道。"
        ),
    ),
    PlatformDocInput(
        doc_id="guide_multi_device_security",
        category="account_auth",
        source_type="platform_guide",
        title="登录设备管理与协作者子账号权限",
        client_platform="web",
        user_role="verified_creator",
        effective_from="2025-10-01",
        entry_path="创作中心 > 账号设置 > 安全与协作者",
        deep_link="/studio/settings/security",
        content=(
            "## 协作者权限\n"
            "团队创作者可添加最多 3 名协作者并分配「剪辑上传」「数据分析」「评论运营」细粒度角色。协作者无权修改实名信息、提现账户或删除主账号历史作品。"
        ),
    ),
    # ============================================================
    # 5. monetization (收益与提现规则)
    # ============================================================
    PlatformDocInput(
        doc_id="policy_incentive_v1",
        category="monetization",
        source_type="platform_policy",
        title="创作激励计划准入规则 v1.0（已废止）",
        status="superseded",
        client_platform="all",
        user_role="creator",
        effective_from="2025-01-01",
        effective_to="2026-06-30",
        entry_path="创作中心 > 收益中心 > 历史规则存档",
        deep_link="/studio/monetization/rules?version=v1",
        rule_ref="creator_incentive_v1",
        content=(
            "## 创作激励计划 v1.0（2025-01-01 至 2026-06-30 生效）\n"
            "旧版准入条件如下：\n"
            "1. 粉丝数量 ≥ 1,000 人；\n"
            "2. 近 30 天有效播放量 ≥ 50,000 次；\n"
            "3. 完成实名认证。\n"
            "本规则已于 2026-07-01 起废止，由创作激励计划 v2.0（100,000 播放量门槛 + 原创投稿数 + 无严重违规）替代。"
        ),
    ),
    PlatformDocInput(
        doc_id="policy_incentive_v2",
        category="monetization",
        source_type="platform_policy",
        title="创作激励计划准入规则 v2.0（现行）",
        status="current",
        supersedes_doc_id="policy_incentive_v1",
        client_platform="all",
        user_role="creator",
        effective_from="2026-07-01",
        entry_path="创作中心 > 收益中心 > 创作激励 > 立即申请",
        deep_link="/studio/monetization/incentive",
        rule_ref="creator_incentive_v2",
        content=(
            "## 现行开通条件（自 2026-07-01 起生效）\n"
            "申请开通「创作激励计划 v2.0」需同时满足以下 5 项条件：\n"
            "1. 粉丝数量 ≥ 1,000 人；\n"
            "2. 近 30 天有效播放量 ≥ 100,000 次（按自然日滚动统计窗口，仅统计原创且公开状态视频）；\n"
            "3. 近 30 天原创投稿数 ≥ 5 条；\n"
            "4. 已完成实名认证；\n"
            "5. 近 90 天内无有效严重违规记录（violation_strike，severity=high）。\n"
            "## 滚动窗口提示\n"
            "系统每日自动重算近 30 天累计有效播放量。若 30 天前某期爆款产生较高播放，次日将随窗口推进失效，请重点关注近期持续贡献播放的系列内容。\n"
            "## 开通后收益\n"
            "审核通过次日起发布的公开原创视频按有效播放量、完播与互动质量综合计算激励收益，历史播放量不补发。"
        ),
    ),
    PlatformDocInput(
        doc_id="policy_amendment_incentive_202611",
        category="monetization",
        source_type="policy_amendment",
        title="补充公告：创作激励有效播放口径与违规申诉恢复时效",
        client_platform="all",
        user_role="creator",
        effective_from="2026-11-01",
        entry_path="创作中心 > 公告中心 > 规则补充",
        deep_link="/studio/announcements/incentive-202611",
        rule_ref="creator_incentive_v2",
        content=(
            "## 有效播放补充口径（2026-11-01 起执行）\n"
            "转载/非原创视频、仅自己可见或仅链接可见视频、以及异常刷量播放均不计入创作激励「近 30 天有效播放量」。\n"
            "## 严重违规申诉撤销后的恢复时效\n"
            "若创作者因严重违规（violation_strike）被拦截激励申请，但在申诉通过并撤销判罚后，系统将在 24 小时内自动解除资格限制，无需等待 90 天期满。"
        ),
    ),
    PlatformDocInput(
        doc_id="policy_brand_collab_v1",
        category="monetization",
        source_type="platform_policy",
        title="星火商单合作中心准入与结算规则 v1.0",
        client_platform="all",
        user_role="creator",
        effective_from="2026-01-01",
        entry_path="创作中心 > 收益中心 > 星火商单",
        deep_link="/studio/monetization/brand-collab",
        rule_ref="brand_collab_v1",
        content=(
            "## 准入条件\n"
            "开通星火商单合作中心需同时满足：粉丝数量 ≥ 10,000 人、近 30 天有效播放量 ≥ 200,000 次、近 30 天原创投稿 ≥ 4 条、已完成实名认证且近 90 天无严重违规。\n"
            "## 报价与结算\n"
            "创作者可自主设置定制视频与植入报价，所有商单需通过官方订单托管流程结算，平台在客户验收满 7 个工作日后打款至创作者收益钱包。"
        ),
    ),
    PlatformDocInput(
        doc_id="policy_withdrawal_tax",
        category="monetization",
        source_type="platform_policy",
        title="收益结算周期、提现额度与税务代扣规则",
        client_platform="all",
        user_role="incentive_enabled",
        effective_from="2026-01-01",
        entry_path="创作中心 > 收益中心 > 钱包与提现",
        deep_link="/studio/monetization/wallet",
        content=(
            "## 结算与提现规则（仅已开通创作激励创作者适用）\n"
            "每月 1–5 日出上月激励账单，每月 10 日 10:00 后开放提现申请。单次最低提现金额为 100 元人民币，须绑定与实名认证姓名一致的本人一类储蓄卡。\n"
            "## 税务代扣\n"
            "个人账户提现按国家劳务报酬所得税规则依法预扣预缴；企业/MCN 对公结算需开具增值税专用发票。"
        ),
    ),
    PlatformDocInput(
        doc_id="faq_incentive_common",
        category="monetization",
        source_type="platform_faq",
        title="FAQ：为什么我的粉丝和播放量都达标了还不能开通创作激励？",
        client_platform="all",
        user_role="creator",
        effective_from="2026-07-05",
        entry_path="创作中心 > 收益中心 > 常见问题",
        deep_link="/studio/monetization/faq",
        rule_ref="creator_incentive_v2",
        content=(
            "## 常见未通过原因排查\n"
            "1. 近 90 天内存在未失效的严重违规记录（如搬运、版权侵权），即便量化指标全部达标也会被拦截。\n"
            "2. 尚未完成实名认证，或实名证件审核驳回待重新提交。\n"
            "3. 近 30 天内有搬运/非原创视频或私密视频，导致「有效播放量」低于后台展示的总播放量。\n"
            "4. 近 30 天原创投稿数不足 5 条，或部分稿件尚在审核中未转为公开。"
        ),
    ),
    # ============================================================
    # 6. community_rules (社区规范与违规申诉)
    # ============================================================
    PlatformDocInput(
        doc_id="policy_original_content",
        category="community_rules",
        source_type="platform_policy",
        title="原创内容认定标准与搬运界定",
        client_platform="all",
        user_role="creator",
        effective_from="2025-11-01",
        entry_path="创作中心 > 规则中心 > 原创规范",
        deep_link="/studio/rules/originality",
        content=(
            "## 原创认定标准\n"
            "同时具备独立脚本/解说、实质性画面创作或实机演示剪辑的作品可标记为原创。\n"
            "## 不视为原创的情形\n"
            "未经授权搬运他人完整视频、简单拼接裁剪无增量解读、重复搬运自身已发旧稿件等，均不得勾选原创标识；一经查实将扣除违规稿件有效播放并可能下发违规警告或严重违规记录。"
        ),
    ),
    PlatformDocInput(
        doc_id="policy_violation_levels",
        category="community_rules",
        source_type="platform_policy",
        title="社区违规分级与 90 天记录有效期说明",
        client_platform="all",
        user_role="creator",
        effective_from="2026-01-01",
        entry_path="创作中心 > 规则中心 > 违规记录",
        deep_link="/studio/rules/violations",
        content=(
            "## 违规等级\n"
            "- 轻微提醒（violation_warning，low）：如标题略夸张或封面裁切不当，按要求整改即可，不影响激励与商单资格。\n"
            "- 一般警告（medium）：限制单稿件推荐 7 天。\n"
            "- 严重违规（violation_strike，high）：如搬运未授权片段、侵权、恶意导流或虚假宣传。触发后账号进入「restricted（受限）」状态，记录有效期 90 天，期间禁止申请创作激励、星火商单与高清封面 A/B 测试。"
        ),
    ),
    PlatformDocInput(
        doc_id="policy_appeal_process",
        category="community_rules",
        source_type="platform_policy",
        title="违规判罚与版权声明申诉流程",
        client_platform="all",
        user_role="creator",
        effective_from="2026-01-01",
        entry_path="创作中心 > 规则中心 > 违规记录 > 发起申诉",
        deep_link="/studio/rules/appeals",
        content=(
            "## 申诉步骤\n"
            "1. 在「创作中心 > 规则中心 > 违规记录」找到状态为 active 的判罚条目。\n"
            "2. 在判罚下发后 15 个自然日内点击「发起申诉」。\n"
            "3. 上传原创工程文件截图（时间线/工程目录）、授权许可证明或实拍花絮，并附简要说明。\n"
            "## 审核时效\n"
            "人工复核通常在 1–3 个工作日内完成。申诉通过后，该违规记录状态变更为 appealed 并立即退出 90 天限制计数。"
        ),
    ),
    PlatformDocInput(
        doc_id="policy_amendment_copyright_202610",
        category="community_rules",
        source_type="policy_amendment",
        title="补充公告：授权素材声明与搬运申诉白名单规则",
        client_platform="all",
        user_role="creator",
        effective_from="2026-10-15",
        entry_path="创作中心 > 公告中心 > 版权补充",
        deep_link="/studio/announcements/copyright-202610",
        content=(
            "## 授权白名单机制\n"
            "评测、解说类创作者引用官方宣传片、开源项目演示或品牌方提供素材时，可在投稿时勾选「引用授权素材」并上传授权邮件或开源协议链接，系统将自动降低误判搬运概率。\n"
            "若仍被系统误判，申诉时补充对应时间戳与原视频比对说明，复核时效缩短至 24 小时内。"
        ),
    ),
    PlatformDocInput(
        doc_id="faq_follower_drop_reasons",
        category="community_rules",
        source_type="platform_faq",
        title="FAQ：为什么账号最近会出现掉粉？",
        client_platform="all",
        user_role="creator",
        effective_from="2026-02-01",
        entry_path="创作中心 > 数据中心 > 粉丝分析 FAQ",
        deep_link="/studio/analytics/followers/faq",
        content=(
            "## 常见原因\n"
            "1. 题材切换（topic_pivot）：连续发布与原有粉丝兴趣不匹配的内容，容易触发老粉丝主动取关。\n"
            "2. 停更或发布节奏大幅拉长：粉丝失去稳定期待。\n"
            "3. 平台清理异常/注销账号：通常为单日集中小幅扣减，不属于内容流失。\n"
            "建议对比「新增关注」与「取关数」两条曲线以及近期账号事件（如题材切换、违规限流）定位原因。"
        ),
    ),
    PlatformDocInput(
        doc_id="guide_data_diagnosis_methodology",
        category="community_rules",
        source_type="platform_guide",
        title="官方内容诊断方法论：区分事实、假设与验证动作",
        client_platform="all",
        user_role="creator",
        effective_from="2026-05-01",
        entry_path="创作中心 > 数据中心 > 诊断手册",
        deep_link="/studio/analytics/playbook",
        content=(
            "## 漏斗排查顺序\n"
            "1. 流量曝光层：对比推荐、搜索、关注页、站外 24 小时曝光变化及发布时段（如凌晨错峰发稿）。\n"
            "2. 点击转化层：对比曝光点击率（CTR）及推荐流中「新访客 vs 老粉丝」CTR 差异。\n"
            "3. 留存观看层：检查前 5 秒留存率（开头钩子）与 30%–50% 中段是否出现断崖式流失。\n"
            "4. 互动认可层：核对点赞率、收藏率、评论率与分享率，判断是否「进得来但留不住」或「看的人少但认可高」。\n"
            "## 结论表达原则\n"
            "诊断时必须严格区分「数据事实」「可能原因」与「待验证假设」，不能仅凭点击率下降就直接断言封面一定存在问题，建议通过封面 A/B 测试或对比同类作品验证假设。"
        ),
    ),
)
