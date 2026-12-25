import { useEffect, useState } from "react";
import {
  studioApi,
  type ContentInsightsPayload,
  type CreatorListItem,
  type CreatorProfile,
  type EligibilityAssessment,
  type FollowerTrendsPayload,
  type PlatformVideoListItem,
  type VideoDiagnosisPayload,
} from "../api/studio";
import { DynamicChart } from "../components/DynamicChart";

export function CreatorDashboardPage({
  creators,
  activeCreatorId,
  onChangeCreator,
  onAskAI,
}: {
  creators: CreatorListItem[];
  activeCreatorId: string;
  onChangeCreator: (cid: string) => void;
  onAskAI: (creatorId: string, question: string) => void;
}) {
  const [profile, setProfile] = useState<CreatorProfile | null>(null);
  const [eligibility, setEligibility] = useState<EligibilityAssessment | null>(null);
  const [trends, setTrends] = useState<FollowerTrendsPayload | null>(null);
  const [insights, setInsights] = useState<ContentInsightsPayload | null>(null);
  const [videos, setVideos] = useState<PlatformVideoListItem[]>([]);
  const [selectedVid, setSelectedVid] = useState<string | null>(null);
  const [diagnosis, setDiagnosis] = useState<VideoDiagnosisPayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [checkingElig, setCheckingElig] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!activeCreatorId) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    setEligibility(null);
    setDiagnosis(null);
    setSelectedVid(null);
    Promise.all([
      studioApi.getCreator(activeCreatorId),
      studioApi.getFollowerTrends(activeCreatorId, 30),
      studioApi.getContentInsights(activeCreatorId, 90),
      studioApi.getCreatorVideos(activeCreatorId, 15),
    ])
      .then(([p, t, ins, vids]) => {
        if (cancelled) return;
        setProfile(p);
        setTrends(t);
        setInsights(ins);
        setVideos(vids);
        if (vids.length > 0) setSelectedVid(vids[0].video_id);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeCreatorId]);

  const checkEligibilityOnDemand = async () => {
    if (!activeCreatorId || checkingElig) return;
    setCheckingElig(true);
    try {
      const res = await studioApi.getEligibility(activeCreatorId, "creator_incentive_v2");
      setEligibility(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setCheckingElig(false);
    }
  };

  useEffect(() => {
    if (!selectedVid || !activeCreatorId) return;
    let cancelled = false;
    studioApi
      .getVideoDiagnosis(selectedVid, activeCreatorId)
      .then((d) => {
        if (!cancelled) setDiagnosis(d);
      })
      .catch(() => {
        if (!cancelled) setDiagnosis(null);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedVid, activeCreatorId]);

  return (
    <div className="stack">
      <section className="card">
        <div className="row-between">
          <div>
            <h2>数据查看与诊断看板（辅助工具）</h2>
            <p className="muted" style={{ marginBottom: 0 }}>
              查看模拟账号运营指标、30 天粉丝趋势、题材表现与单视频 24h 诊断；资格规则核算改为按需触发。
            </p>
          </div>
          <select
            className="input select-sm"
            value={activeCreatorId}
            onChange={(e) => onChangeCreator(e.target.value)}
          >
            {creators.map((c) => (
              <option key={c.creator_id} value={c.creator_id}>
                {c.creator_id} · {c.display_name} ({c.primary_category})
              </option>
            ))}
          </select>
        </div>
        {error && <div className="banner banner-err">{error}</div>}
      </section>

      {loading && <div className="card muted">加载数据中...</div>}

      {profile && (
        <section className="grid">
          <div className="metric">
            <div className="metric-label">粉丝总量</div>
            <div className="metric-value">{profile.follower_count.toLocaleString()}</div>
            <div className="metric-sub">
              近30天净增 {profile.rolling_30d.net_follower_change >= 0 ? "+" : ""}
              {profile.rolling_30d.net_follower_change.toLocaleString()}
            </div>
          </div>
          <div className="metric">
            <div className="metric-label">近30天有效播放量</div>
            <div className="metric-value">
              {profile.rolling_30d.rolling_valid_views.toLocaleString()}
            </div>
            <div className="metric-sub">
              未来3天将失效 {profile.rolling_30d.expiring_views_next_3d.toLocaleString()}
            </div>
          </div>
          <div className="metric">
            <div className="metric-label">近30天原创投稿</div>
            <div className="metric-value">{profile.rolling_30d.original_uploads} 条</div>
            <div className="metric-sub">
              客户端 {profile.client_platform} {profile.client_version}
            </div>
          </div>
          <div className="metric">
            <div className="metric-label">按需资格规则核算</div>
            {eligibility ? (
              <>
                <div className="metric-value">
                  {eligibility.passed_count} / {eligibility.total_count}{" "}
                  <span className={`pill ${eligibility.overall_eligible ? "pill-approved" : "pill-pending"}`}>
                    {eligibility.overall_eligible ? "达标" : "未达标"}
                  </span>
                </div>
                <div className="metric-sub">
                  {eligibility.active_blockers[0] ?? "全部条件已满足"}
                </div>
              </>
            ) : (
              <div style={{ marginTop: 8 }}>
                <button
                  type="button"
                  className="chip-btn"
                  disabled={checkingElig}
                  onClick={() => void checkEligibilityOnDemand()}
                >
                  {checkingElig ? "核算中..." : "按需核算激励资格"}
                </button>
              </div>
            )}
          </div>
        </section>
      )}

      {trends && insights && (
        <section className="two-col">
          <div className="card stack-sm">
            <div className="row-between">
              <h3>粉丝增长与流失</h3>
              <button
                type="button"
                className="chip-btn"
                onClick={() => onAskAI(activeCreatorId, "我最近为什么掉粉或涨粉变化这么明显？")}
              >
                AI 解读趋势
              </button>
            </div>
            {trends.charts.map((c) => (
              <DynamicChart key={c.chart_id} spec={c} height={240} />
            ))}
          </div>
          <div className="card stack-sm">
            <div className="row-between">
              <h3>题材表现洞察（历史相关性）</h3>
              <button
                type="button"
                className="chip-btn"
                onClick={() => onAskAI(activeCreatorId, "结合我的历史表现，下一期应该拍什么题材？")}
              >
                AI 选题建议
              </button>
            </div>
            {insights.charts.map((c) => (
              <DynamicChart key={c.chart_id} spec={c} height={240} />
            ))}
          </div>
        </section>
      )}

      <section className="split-pane">
        <div className="card">
          <h3>最近作品（点击即时诊断）</h3>
          <div className="draft-list">
            {videos.map((v) => (
              <button
                key={v.video_id}
                type="button"
                className={`draft-item ${v.video_id === selectedVid ? "selected" : ""}`}
                onClick={() => setSelectedVid(v.video_id)}
              >
                <div className="draft-meta">
                  <span className="mono">{v.video_id}</span>
                  <span>{v.published_date}</span>
                </div>
                <div className="draft-q">{v.title}</div>
                <div className="draft-meta">
                  <span>播放 {v.views_24h.toLocaleString()}</span>
                  <span>CTR {(v.ctr_24h * 100).toFixed(2)}%</span>
                  <span>完播 {(v.completion_24h * 100).toFixed(1)}%</span>
                </div>
              </button>
            ))}
          </div>
        </div>

        <div className="card stack-sm">
          {diagnosis ? (
            <>
              <div className="row-between">
                <div>
                  <h3>
                    {diagnosis.video.video_id} · {diagnosis.video.title}
                  </h3>
                  <p className="muted-sm">
                    主信号：<span className="pill pill-pending">{diagnosis.primary_signal}</span>{" "}
                    · 封面 {diagnosis.video.cover_style} · 发布 {diagnosis.video.publish_hour}:00
                  </p>
                </div>
                <button
                  type="button"
                  className="btn-primary"
                  onClick={() =>
                    onAskAI(
                      activeCreatorId,
                      `请深度诊断视频 ${diagnosis.video.video_id}《${diagnosis.video.title}》为什么表现如此？`
                    )
                  }
                >
                  让 AI 深度诊断
                </button>
              </div>

              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>指标</th>
                      <th>当前 (24h)</th>
                      <th>近{diagnosis.peer_sample_size}期均值</th>
                      <th>变化</th>
                    </tr>
                  </thead>
                  <tbody>
                    {diagnosis.comparison_rows.map((r) => {
                      const isPct = r.metric.includes("rate") || r.metric === "ctr" || r.metric === "retention_5s";
                      const fmt = (val: number) =>
                        isPct ? `${(val * 100).toFixed(2)}%` : val.toLocaleString();
                      const d = r.delta_pct;
                      return (
                        <tr key={r.metric}>
                          <td>{r.label}</td>
                          <td className="mono">{fmt(r.current)}</td>
                          <td className="mono">{fmt(r.baseline)}</td>
                          <td
                            className={`mono ${
                              d !== null && d <= -20 ? "err-txt" : d !== null && d >= 20 ? "ok-txt" : ""
                            }`}
                          >
                            {d === null ? "n/a" : `${d > 0 ? "+" : ""}${d.toFixed(1)}%`}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {diagnosis.what_if_ctr_recovery && (
                <div className="banner banner-ok" style={{ marginTop: 0 }}>
                  假设测算：若曝光保持 {diagnosis.what_if_ctr_recovery.assumption_impressions.toLocaleString()} 不变，点击率恢复到{" "}
                  {(diagnosis.what_if_ctr_recovery.target_ctr * 100).toFixed(1)}%，预计获得{" "}
                  <strong>{diagnosis.what_if_ctr_recovery.expected_clicks.toLocaleString()}</strong> 次点击（
                  +{diagnosis.what_if_ctr_recovery.additional_clicks.toLocaleString()}）。
                </div>
              )}

              <div className="chart-grid">
                {diagnosis.charts.map((c) => (
                  <DynamicChart key={c.chart_id} spec={c} height={220} />
                ))}
              </div>

              <div className="three-col-diag">
                <div className="quote-box">
                  <div className="label">数据事实</div>
                  {diagnosis.data_facts.map((f, i) => (
                    <div key={i} style={{ marginBottom: 4 }}>• {f}</div>
                  ))}
                </div>
                <div className="quote-box" style={{ borderLeftColor: "#d29922" }}>
                  <div className="label">可能原因</div>
                  {diagnosis.possible_causes.map((f, i) => (
                    <div key={i} style={{ marginBottom: 4 }}>• {f}</div>
                  ))}
                </div>
                <div className="quote-box" style={{ borderLeftColor: "#3fb950" }}>
                  <div className="label">待验证假设</div>
                  {diagnosis.hypotheses_to_verify.map((f, i) => (
                    <div key={i} style={{ marginBottom: 4 }}>• {f}</div>
                  ))}
                </div>
              </div>
            </>
          ) : (
            <div className="muted">请从左侧选择一条视频查看即时多维诊断。</div>
          )}
        </div>
      </section>
    </div>
  );
}
