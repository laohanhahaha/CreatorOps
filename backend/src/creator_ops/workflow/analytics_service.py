"""Operations analytics, pin-candidate detection, knowledge gap clustering, and topic proposals."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any

from creator_ops.models import (
    ChatClient,
    ChatMessage,
    LLMRequest,
    ModelSpec,
    OpenAICompatibleChatClient,
    resolve_model_spec,
)


@dataclass(frozen=True, slots=True)
class TopicProposal:
    title: str
    rationale: str
    target_audience: str
    outline: tuple[str, ...]
    source_gaps: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TopicReportResult:
    generated_by: str
    markdown_report: str
    proposals: tuple[TopicProposal, ...]
    open_gap_count: int
    existing_video_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AnalyticsService:
    """Computes live creator operations metrics and generates non-duplicate topic plans."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        model: ModelSpec | str = "deepseek/deepseek-chat",
        base_url: str | None = None,
        api_key: str | None = None,
        llm_client: ChatClient | None = None,
    ) -> None:
        self.conn = conn
        self.model = resolve_model_spec(model, base_url=base_url)
        self.llm: ChatClient = llm_client or OpenAICompatibleChatClient(
            self.model, api_key=api_key
        )

    def get_summary(self) -> dict[str, Any]:
        video_rows = self.conn.execute(
            """
            SELECT v.video_id, v.title, v.software_name, v.software_version,
                   COALESCE(kb.kb_version, 0) AS kb_version,
                   (SELECT COUNT(*) FROM knowledge_documents d
                    WHERE d.video_id = v.video_id AND d.status = 'current') AS current_docs,
                   (SELECT COUNT(*) FROM knowledge_documents d
                    WHERE d.video_id = v.video_id AND d.status = 'superseded') AS superseded_docs
            FROM videos v
            LEFT JOIN video_kb_versions kb ON kb.video_id = v.video_id
            ORDER BY v.video_id ASC
            """
        ).fetchall()

        doc_counts = dict(
            self.conn.execute(
                "SELECT status, COUNT(*) FROM knowledge_documents GROUP BY status"
            ).fetchall()
        )
        chunk_stats = self.conn.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM parent_chunks) AS parents,
                (SELECT COUNT(*) FROM child_chunks WHERE status = 'current') AS active_children
            """
        ).fetchone()

        draft_rows = self.conn.execute(
            """
            SELECT r.draft_id, r.video_id, r.action, r.review_status, r.citations_json,
                   r.promoted_doc_id, c.content AS comment_text
            FROM review_drafts r
            LEFT JOIN comments c ON c.comment_id = r.comment_id
            """
        ).fetchall()

        status_counts: Counter[str] = Counter()
        action_counts: Counter[str] = Counter()
        promoted_count = 0
        resource_alerts: set[str] = set()
        # (video_id, doc_id, location_label) -> list of comments + quote
        pin_buckets: dict[tuple[str, str, str], dict[str, Any]] = {}

        for row in draft_rows:
            r_status = str(row["review_status"])
            r_action = str(row["action"])
            vid = str(row["video_id"])
            status_counts[r_status] += 1
            action_counts[r_action] += 1
            if row["promoted_doc_id"]:
                promoted_count += 1
            if r_action == "check_resource":
                resource_alerts.add(vid)

            if r_action == "reply_with_citation":
                citations = json.loads(str(row["citations_json"] or "[]"))
                if citations:
                    top = citations[0]
                    key = (vid, str(top.get("doc_id", "")), str(top.get("location_label", "")))
                    bucket = pin_buckets.setdefault(
                        key,
                        {
                            "video_id": vid,
                            "doc_id": key[1],
                            "location_label": key[2],
                            "quote": str(top.get("quote", "")),
                            "count": 0,
                            "sample_questions": [],
                        },
                    )
                    bucket["count"] += 1
                    q_txt = str(row["comment_text"] or "").strip()
                    if q_txt and len(bucket["sample_questions"]) < 4:
                        bucket["sample_questions"].append(q_txt)

        pin_candidates = [
            {
                **b,
                "has_resource_alert": b["video_id"] in resource_alerts,
            }
            for b in pin_buckets.values()
            if b["count"] >= 2
        ]
        pin_candidates.sort(key=lambda item: (-item["count"], item["video_id"]))

        reviewed_total = (
            status_counts["approved"]
            + status_counts["edited_approved"]
            + status_counts["rejected"]
        )
        adopted_total = status_counts["approved"] + status_counts["edited_approved"]
        adoption_rate = round(adopted_total / reviewed_total, 4) if reviewed_total else None

        gap_rows = self.conn.execute(
            "SELECT gap_id, video_id, question, category, status, created_at "
            "FROM knowledge_gaps ORDER BY created_at DESC"
        ).fetchall()
        gap_by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
        open_gaps = 0
        for g in gap_rows:
            item = dict(g)
            if item["status"] == "open":
                open_gaps += 1
                gap_by_category[str(item["category"])].append(item)

        return {
            "knowledge": {
                "videos": len(video_rows),
                "current_docs": int(doc_counts.get("current", 0)),
                "superseded_docs": int(doc_counts.get("superseded", 0)),
                "archived_docs": int(doc_counts.get("archived", 0)),
                "parent_chunks": int(chunk_stats["parents"]) if chunk_stats else 0,
                "active_child_chunks": int(chunk_stats["active_children"]) if chunk_stats else 0,
                "video_versions": [dict(r) for r in video_rows],
            },
            "reviews": {
                "total": len(draft_rows),
                "pending": status_counts["pending"],
                "approved": status_counts["approved"],
                "edited_approved": status_counts["edited_approved"],
                "rejected": status_counts["rejected"],
                "promoted_to_kb": promoted_count,
                "adoption_rate": adoption_rate,
                "by_action": dict(action_counts),
            },
            "pin_candidates": pin_candidates,
            "gaps": {
                "open_count": open_gaps,
                "total_count": len(gap_rows),
                "by_category": dict(gap_by_category),
            },
        }

    async def generate_topic_report(self, *, use_llm: bool = True) -> TopicReportResult:
        """Recommend non-duplicate next-video topics from open knowledge gaps & existing catalog."""
        videos = [
            dict(r)
            for r in self.conn.execute(
                "SELECT video_id, title, summary FROM videos ORDER BY video_id ASC"
            ).fetchall()
        ]
        open_gaps = [
            dict(r)
            for r in self.conn.execute(
                "SELECT gap_id, video_id, question, category FROM knowledge_gaps "
                "WHERE status = 'open' ORDER BY created_at DESC LIMIT 40"
            ).fetchall()
        ]

        if not open_gaps:
            msg = "当前没有开放的知识缺口记录。请先通过评论审核台处理一批观众提问后再生成选题报告。"
            return TopicReportResult(
                generated_by="rule_empty",
                markdown_report=msg,
                proposals=(),
                open_gap_count=0,
                existing_video_count=len(videos),
            )

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for g in open_gaps:
            grouped[str(g["category"])].append(g)

        # Deterministic structured fallback proposals
        cat_titles = {
            "unsupported_platform": "跨硬件生态实战：AMD ROCm / 国产算力卡本地部署避坑指南",
            "potential_new_topic": "粉丝高频延伸专题：从单机原型到生产级部署全流程",
            "out_of_scope": "周边工程专题：云端容器化部署与跨端打包实战",
            "missing_fact": "教程配套 FAQ 与软硬件清单汇总特辑",
        }
        fallback_proposals: list[TopicProposal] = []
        for cat, items in sorted(grouped.items(), key=lambda kv: -len(kv[1])):
            qs = tuple(str(i["question"]) for i in items[:5])
            fallback_proposals.append(
                TopicProposal(
                    title=cat_titles.get(cat, f"知识缺口专题：{cat}"),
                    rationale=f"近期累积 {len(items)} 条 `{cat}` 类观众提问，现有 {len(videos)} 期视频尚未覆盖。",
                    target_audience="遇到同类环境或延伸需求的技术教程观众",
                    outline=(
                        "1. 痛点复盘与典型粉丝评论问题拆解",
                        "2. 环境准备与与既有教程的差异对比",
                        "3. 端到端实战演示与参数调优",
                        "4. 常见报错排查清单与配套资料入口",
                    ),
                    source_gaps=qs,
                )
            )

        if not use_llm:
            md_lines = ["# 下期视频选题建议报告（离线聚类版）", ""]
            for idx, prop in enumerate(fallback_proposals, start=1):
                md_lines.extend(
                    [
                        f"## 选题 {idx}：{prop.title}",
                        f"- **立项依据**：{prop.rationale}",
                        f"- **对应缺口**：{'；'.join(prop.source_gaps)}",
                        "- **建议大纲**：",
                        *[f"  - {step}" for step in prop.outline],
                        "",
                    ]
                )
            return TopicReportResult(
                generated_by="deterministic_cluster",
                markdown_report="\n".join(md_lines),
                proposals=tuple(fallback_proposals),
                open_gap_count=len(open_gaps),
                existing_video_count=len(videos),
            )

        existing_catalog = "\n".join(
            f"- {v['video_id']}: {v['title']} — {v['summary']}" for v in videos
        ) or "（暂无已发布视频）"
        gap_lines = "\n".join(
            f"- [{g['category']}] ({g['video_id']}) {g['question']}" for g in open_gaps
        )
        prompt = (
            "你是一位技术类视频 UP 主的内容运营策划。请结合已发布视频列表和近期评论暴露的知识缺口，"
            "排除已经讲过的内容，输出 3 个高价值、不重复的下期视频选题和简明大纲（Markdown 格式）。\n\n"
            f"### 已有视频目录（严禁重复选题）\n{existing_catalog}\n\n"
            f"### 近期开放知识缺口\n{gap_lines}\n"
        )
        request = LLMRequest(
            model=self.model,
            system_prompt="你是专业的技术内容运营策划助手，输出简洁、可落地的中文 Markdown 选题报告。",
            messages=(ChatMessage(role="user", content=prompt),),
            max_output_tokens=1200,
        )
        try:
            assistant_msg = await self.llm.complete(request)
        except Exception:
            return await self.generate_topic_report(use_llm=False)
        if assistant_msg.stop_reason == "error" or not assistant_msg.content.strip():
            # Graceful fallback if cloud LLM fails
            return await self.generate_topic_report(use_llm=False)

        return TopicReportResult(
            generated_by=f"llm:{self.model.provider}/{self.model.model_id}",
            markdown_report=assistant_msg.content.strip(),
            proposals=tuple(fallback_proposals),
            open_gap_count=len(open_gaps),
            existing_video_count=len(videos),
        )
