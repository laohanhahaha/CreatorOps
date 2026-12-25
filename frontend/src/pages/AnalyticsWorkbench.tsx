import { useEffect, useState } from "react";
import { api, type AnalyticsSummary, type GapItem, type TopicReportResponse } from "../api/client";

export function AnalyticsWorkbench({ refreshTick }: { refreshTick: number }) {
  const [summary, setSummary] = useState<AnalyticsSummary | null>(null);
  const [gaps, setGaps] = useState<GapItem[]>([]);
  const [report, setReport] = useState<TopicReportResponse | null>(null);
  const [generating, setGenerating] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const loadAll = async () => {
    const [sum, gapList] = await Promise.all([api.analyticsSummary(), api.listGaps()]);
    setSummary(sum);
    setGaps(gapList);
  };

  useEffect(() => {
    void loadAll().catch((e) => setError(String(e)));
  }, [refreshTick]);

  const handleResolveGap = async (gapId: string) => {
    try {
      await api.updateGapStatus(gapId, "resolved");
      await loadAll();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleGenerateTopics = async (useLlm: boolean) => {
    setGenerating(true);
    setError(null);
    try {
      const res = await api.topicReport(useLlm);
      setReport(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setGenerating(false);
    }
  };

  return (
    <div className="stack">
      {error && <div className="banner banner-err">{error}</div>}

      {summary && (
        <section className="card">
          <div className="row-between">
            <div>
              <h2>内容运营与知识闭环指标</h2>
              <p className="muted">实时统计知识库版本、审核采纳率、重复提问置顶候选与开放知识缺口。</p>
            </div>
            <button type="button" className="btn-ghost" onClick={() => void loadAll()}>
              刷新统计
            </button>
          </div>

          <div className="grid">
            <div className="metric">
              <div className="metric-label">有效知识文档 / 已覆盖</div>
              <div className="metric-value">
                {summary.knowledge.current_docs} / {summary.knowledge.superseded_docs}
              </div>
              <div className="metric-sub">
                {summary.knowledge.videos} 期视频 · {summary.knowledge.active_child_chunks} 活跃子块
              </div>
            </div>
            <div className="metric">
              <div className="metric-label">审核草稿采纳率</div>
              <div className="metric-value">
                {summary.reviews.adoption_rate != null
                  ? `${(summary.reviews.adoption_rate * 100).toFixed(1)}%`
                  : "待审核"}
              </div>
              <div className="metric-sub">
                待审 {summary.reviews.pending} · 采纳 {summary.reviews.approved + summary.reviews.edited_approved} · 驳回 {summary.reviews.rejected}
              </div>
            </div>
            <div className="metric">
              <div className="metric-label">审核回流沉淀</div>
              <div className="metric-value">{summary.reviews.promoted_to_kb} 篇</div>
              <div className="metric-sub">approved_qa 已增量写入 Milvus</div>
            </div>
            <div className="metric">
              <div className="metric-label">开放知识缺口</div>
              <div className="metric-value">{summary.gaps.open_count} 条</div>
              <div className="metric-sub">累计登记 {summary.gaps.total_count} 条</div>
            </div>
          </div>

          {summary.pin_candidates.length > 0 && (
            <div className="stack-xs" style={{ marginTop: 18 }}>
              <h3>重复提问置顶候选（同源提问 ≥ 2 次）</h3>
              {summary.pin_candidates.map((p) => (
                <div key={`${p.video_id}-${p.doc_id}-${p.location_label}`} className="mini-hit">
                  <div>
                    <strong>{p.video_id}</strong> · {p.location_label}（共 {p.count} 条同源提问）
                    {p.has_resource_alert && <span className="pill pill-warn"> 有资源失效反馈，请先核实</span>}
                  </div>
                  <div className="muted-sm">建议置顶依据：{p.quote}</div>
                </div>
              ))}
            </div>
          )}
        </section>
      )}

      <div className="two-col">
        <section className="card">
          <h3>开放知识缺口列表</h3>
          {gaps.length === 0 ? (
            <p className="muted-sm">暂无知识缺口记录。</p>
          ) : (
            <div className="stack-xs">
              {gaps.map((g) => (
                <div key={g.gap_id} className="mini-hit row-between">
                  <div>
                    <div>
                      <span className="pill pill-blue">{g.video_id}</span>{" "}
                      <span className="pill">{g.category}</span>{" "}
                      <span className={`pill pill-${g.status}`}>{g.status}</span>
                    </div>
                    <div style={{ marginTop: 4 }}>{g.question}</div>
                  </div>
                  {g.status === "open" && (
                    <button
                      type="button"
                      className="btn-ghost"
                      onClick={() => void handleResolveGap(g.gap_id)}
                    >
                      标为已解决
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}
        </section>

        <section className="card">
          <div className="row-between">
            <h3>下期选题与大纲推荐</h3>
            <div className="action-row">
              <button
                type="button"
                className="btn-primary"
                disabled={generating}
                onClick={() => void handleGenerateTopics(true)}
              >
                {generating ? "生成中..." : "DeepSeek 生成选题"}
              </button>
              <button
                type="button"
                className="btn-secondary"
                disabled={generating}
                onClick={() => void handleGenerateTopics(false)}
              >
                离线快速聚类
              </button>
            </div>
          </div>
          <p className="muted-sm">结合已有视频目录与开放知识缺口，排除已讲选题并产出下期视频大纲。</p>
          {report ? (
            <div className="stack-xs">
              <div className="telemetry-bar">
                <span>生成方式: {report.generated_by}</span>
                <span>参考缺口: {report.open_gap_count} 条</span>
                <span>已排除旧视频: {report.existing_video_count} 期</span>
              </div>
              <pre className="code-block">{report.markdown_report}</pre>
            </div>
          ) : (
            <p className="muted-sm">点击右上角按钮即可基于当前开放知识缺口生成不重复选题报告。</p>
          )}
        </section>
      </div>
    </div>
  );
}
