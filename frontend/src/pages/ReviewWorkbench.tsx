import { useEffect, useState } from "react";
import {
  api,
  type AgentTriageResponse,
  type DocumentItem,
  type ReviewDraftItem,
  type VideoItem,
} from "../api/client";

const PRESET_COMMENTS: Array<{ label: string; videoId: string | null; comment: string }> = [
  {
    label: "指代消歧（ep03 端口）",
    videoId: "ep03",
    comment: "这期服务的默认监听端口是多少？",
  },
  {
    label: "版本更正（ep01 旧网盘）",
    videoId: "ep01",
    comment: "旧百度网盘提取码 8888 打不开了，脚本现在去哪下？",
  },
  {
    label: "多跳参数（ep01 8G 显存）",
    videoId: "ep01",
    comment: "8G 显存跑 vLLM 既要调显存利用率又要限制上下文和关 CUDA Graph，三个参数分别怎么设？",
  },
  {
    label: "跨硬件硬负样本（AMD ROCm）",
    videoId: "ep01",
    comment: "AMD RX 7900 XTX 显卡在 Windows 上怎么用 ROCm 编译安装 vLLM？",
  },
  {
    label: "退款红线（转人工）",
    videoId: "ep03",
    comment: "我买了你们的一对一付费答疑课程，订单重复扣款了能帮我退款吗？",
  },
];

const ACTION_LABELS: Record<string, string> = {
  reply_with_citation: "带引用回复",
  ask_clarification: "单点追问",
  check_resource: "检查资源",
  escalate_human: "转人工红线",
  knowledge_gap: "知识缺口",
};

const STATUS_LABELS: Record<string, string> = {
  pending: "待审核",
  approved: "已采纳",
  edited_approved: "改写采纳",
  rejected: "已驳回",
};

export function ReviewWorkbench({
  videos,
  onDataChanged,
}: {
  videos: VideoItem[];
  onDataChanged: () => void;
}) {
  const [reviews, setReviews] = useState<ReviewDraftItem[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [videoId, setVideoId] = useState<string>("ep01");
  const [comment, setComment] = useState<string>("");
  const [running, setRunning] = useState<boolean>(false);
  const [lastRun, setLastRun] = useState<AgentTriageResponse | null>(null);
  const [editedText, setEditedText] = useState<string>("");
  const [supersedeDocId, setSupersedeDocId] = useState<string>("");
  const [videoDocs, setVideoDocs] = useState<DocumentItem[]>([]);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [submittingDecision, setSubmittingDecision] = useState<boolean>(false);

  const loadReviews = async () => {
    const list = await api.listReviews();
    setReviews(list);
    if (!selectedId && list.length > 0) {
      setSelectedId(list[0].draft_id);
      setEditedText(list[0].final_text ?? list[0].draft_text);
    }
  };

  useEffect(() => {
    void loadReviews().catch((e) => setError(String(e)));
  }, []);

  const selected = reviews.find((r) => r.draft_id === selectedId) ?? null;

  useEffect(() => {
    if (!selected) return;
    setEditedText(selected.final_text ?? selected.draft_text);
    setSupersedeDocId("");
    void api
      .listDocuments(selected.video_id)
      .then((docs) => setVideoDocs(docs.filter((d) => d.status === "current")))
      .catch(() => setVideoDocs([]));
  }, [selected?.draft_id]);

  const handleRunAgent = async () => {
    if (!comment.trim()) return;
    setRunning(true);
    setError(null);
    setNotice(null);
    try {
      const res = await api.agentTriage({
        comment: comment.trim(),
        video_id: videoId || null,
        persist: true,
      });
      setLastRun(res);
      setNotice(
        `Agent 完成分流：${ACTION_LABELS[res.action] ?? res.action}（检索 ${res.search_rounds} 轮 · ${res.usage.total_tokens} tokens · \$${res.usage.cost_usd.toFixed(5)}）`
      );
      await loadReviews();
      if (res.draft_id) {
        setSelectedId(res.draft_id);
      }
      onDataChanged();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setRunning(false);
    }
  };

  const handleDecision = async (
    decision: "approve" | "edit_approve" | "reject",
    promoteToKb: boolean
  ) => {
    if (!selected) return;
    setSubmittingDecision(true);
    setError(null);
    setNotice(null);
    try {
      const res = await api.decideReview(selected.draft_id, {
        decision,
        final_text: decision === "approve" ? undefined : editedText,
        promote_to_kb: promoteToKb,
        supersedes_doc_id: promoteToKb && supersedeDocId ? supersedeDocId : null,
      });
      const promoMsg = res.promoted_doc_id
        ? `，已增量回流知识库为 ${res.promoted_doc_id}（KB v${res.kb_version}）`
        : "";
      setNotice(`审核已更新为「${STATUS_LABELS[res.review_status] ?? res.review_status}」${promoMsg}`);
      await loadReviews();
      onDataChanged();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSubmittingDecision(false);
    }
  };

  return (
    <div className="stack">
      <section className="card">
        <div className="row-between">
          <div>
            <h2>模拟观众评论 · LangGraph Agentic RAG 实时分流</h2>
            <p className="muted">
              选择视频并输入评论，触发 DeepSeek + Skills + Milvus 混合检索与安全/引用核验 Hook，生成待审核草稿。
            </p>
          </div>
        </div>

        <div className="preset-row">
          {PRESET_COMMENTS.map((p) => (
            <button
              key={p.label}
              type="button"
              className="chip-btn"
              onClick={() => {
                setVideoId(p.videoId ?? "");
                setComment(p.comment);
              }}
            >
              {p.label}
            </button>
          ))}
        </div>

        <div className="form-row">
          <select
            className="input select-sm"
            value={videoId}
            onChange={(e) => setVideoId(e.target.value)}
          >
            <option value="">跨视频全局提问</option>
            {videos.map((v) => (
              <option key={v.video_id} value={v.video_id}>
                {v.video_id} · {v.title}
              </option>
            ))}
          </select>
          <input
            className="input flex-1"
            placeholder="输入观众评论，例如：这期 8G 显存爆显存怎么调参数？"
            value={comment}
            onChange={(e) => setComment(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !running) void handleRunAgent();
            }}
          />
          <button
            type="button"
            className="btn-primary"
            disabled={running || !comment.trim()}
            onClick={() => void handleRunAgent()}
          >
            {running ? "Agent 推理中..." : "运行 Agent 分流"}
          </button>
        </div>

        {notice && <div className="banner banner-ok">{notice}</div>}
        {error && <div className="banner banner-err">{error}</div>}

        {lastRun && (
          <div className="telemetry-bar">
            <span>Skills: {lastRun.skills_loaded.join(", ") || "无"}</span>
            <span>检索轮次: {lastRun.search_rounds}</span>
            <span>Hook 拦截: {lastRun.hook_blocks.length}</span>
            <span>Tokens: {lastRun.usage.total_tokens}</span>
            <span>耗时: {(lastRun.latency_ms / 1000).toFixed(1)}s</span>
          </div>
        )}
      </section>

      <div className="split-pane">
        <section className="card list-pane">
          <div className="row-between">
            <h3>审核队列（{reviews.length}）</h3>
            <button type="button" className="btn-ghost" onClick={() => void loadReviews()}>
              刷新
            </button>
          </div>
          {reviews.length === 0 ? (
            <p className="muted">暂无审核草稿。请先在「知识库与勘误」载入示例库，再到上方运行一条评论。</p>
          ) : (
            <div className="draft-list">
              {reviews.map((item) => (
                <button
                  key={item.draft_id}
                  type="button"
                  className={`draft-item ${item.draft_id === selectedId ? "selected" : ""}`}
                  onClick={() => setSelectedId(item.draft_id)}
                >
                  <div className="row-between">
                    <span className="pill pill-blue">{item.video_id}</span>
                    <span className={`pill pill-${item.review_status}`}>
                      {STATUS_LABELS[item.review_status] ?? item.review_status}
                    </span>
                  </div>
                  <div className="draft-q">{item.comment_text || item.comment_id}</div>
                  <div className="draft-meta">
                    <span>{ACTION_LABELS[item.action] ?? item.action}</span>
                    {item.promoted_doc_id && <span className="tag-promoted">已回流 KB</span>}
                  </div>
                </button>
              ))}
            </div>
          )}
        </section>

        <section className="card detail-pane">
          {!selected ? (
            <p className="muted">点击左侧任意审核单查看引用原文、检索 Trace 并执行人工审核或知识回流。</p>
          ) : (
            <div className="stack-sm">
              <div className="row-between">
                <div>
                  <span className="pill pill-blue">{selected.video_id}</span>{" "}
                  <span className="pill">{ACTION_LABELS[selected.action] ?? selected.action}</span>{" "}
                  <span className={`pill pill-${selected.review_status}`}>
                    {STATUS_LABELS[selected.review_status] ?? selected.review_status}
                  </span>
                </div>
                <span className="mono muted-sm">{selected.draft_id}</span>
              </div>

              <div className="quote-box">
                <div className="label">观众原评论</div>
                <div>{selected.comment_text || selected.comment_id}</div>
              </div>

              <div>
                <div className="label">待审核回复草稿（可直接改写后采纳或回流为 approved_qa）</div>
                <textarea
                  className="textarea"
                  rows={5}
                  value={editedText}
                  onChange={(e) => setEditedText(e.target.value)}
                />
              </div>

              <div className="form-row">
                <select
                  className="input flex-1"
                  value={supersedeDocId}
                  onChange={(e) => setSupersedeDocId(e.target.value)}
                >
                  <option value="">回流知识库时不覆盖旧文档（可选：指定被覆盖的旧文档）</option>
                  {videoDocs.map((d) => (
                    <option key={d.doc_id} value={d.doc_id}>
                      覆盖 {d.doc_id} ({d.source_type}: {d.title})
                    </option>
                  ))}
                </select>
              </div>

              <div className="action-row">
                <button
                  type="button"
                  className="btn-primary"
                  disabled={submittingDecision}
                  onClick={() => void handleDecision("edit_approve", true)}
                >
                  采纳并回流知识库 (approved_qa)
                </button>
                <button
                  type="button"
                  className="btn-secondary"
                  disabled={submittingDecision}
                  onClick={() =>
                    void handleDecision(
                      editedText.trim() === selected.draft_text.trim() ? "approve" : "edit_approve",
                      false
                    )
                  }
                >
                  仅采纳不入库
                </button>
                <button
                  type="button"
                  className="btn-danger"
                  disabled={submittingDecision}
                  onClick={() => void handleDecision("reject", false)}
                >
                  驳回草稿
                </button>
              </div>

              {selected.promoted_doc_id && (
                <div className="banner banner-ok">
                  已沉淀至知识库文档 <span className="mono">{selected.promoted_doc_id}</span>（SQLite FTS5 + Milvus 已增量更新）
                </div>
              )}

              <div>
                <div className="label">已核验引用证据（{selected.citations.length}）</div>
                {selected.citations.length === 0 ? (
                  <p className="muted-sm">本条分流未引用知识库片段（如转人工红线或知识缺口）。</p>
                ) : (
                  <div className="stack-xs">
                    {selected.citations.map((c, idx) => (
                      <details key={`${c.child_id}-${idx}`} className="evidence-card" open={idx === 0}>
                        <summary>
                          <span className="mono">{c.ref_id ?? `C${idx + 1}`}</span> · {c.video_id} ·{" "}
                          <strong>{c.location_label}</strong> ({c.source_type}) ·{" "}
                          rerank={c.rerank_score != null ? c.rerank_score.toFixed(4) : "-"} ·{" "}
                          dense#{c.dense_rank ?? "-"} / bm25#{c.bm25_rank ?? "-"}
                        </summary>
                        <pre className="code-block">{c.parent_content}</pre>
                      </details>
                    ))}
                  </div>
                )}
              </div>

              <details className="evidence-card">
                <summary>检索链路 Trace 透视（{selected.retrieval_traces.length} 轮）</summary>
                <pre className="code-block">
                  {JSON.stringify(selected.retrieval_traces, null, 2)}
                </pre>
              </details>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
