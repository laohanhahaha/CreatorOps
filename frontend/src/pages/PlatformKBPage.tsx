import { useEffect, useState } from "react";
import {
  studioApi,
  type PlatformKBDoc,
  type PlatformKBSearchResponse,
} from "../api/studio";

const CATEGORIES = [
  "",
  "studio_guide",
  "upload_manage",
  "follower_comment",
  "account_auth",
  "monetization",
  "community_rules",
];

export function PlatformKBPage() {
  const [docs, setDocs] = useState<PlatformKBDoc[]>([]);
  const [filterCat, setFilterCat] = useState("");
  const [query, setQuery] = useState("怎么移除一个已经关注我的粉丝？");
  const [clientPlatform, setClientPlatform] = useState("android");
  const [clientVersion, setClientVersion] = useState("4.10.2");
  const [userRole, setUserRole] = useState("creator");
  const [effectiveOn, setEffectiveOn] = useState("2026-12-18");
  const [includeHist, setIncludeHist] = useState(false);
  const [res, setRes] = useState<PlatformKBSearchResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    studioApi
      .listKBDocs(filterCat || undefined)
      .then(setDocs)
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, [filterCat]);

  const runSearch = async () => {
    setBusy(true);
    setError(null);
    try {
      const r = await studioApi.searchKB({
        query,
        category: filterCat || null,
        client_platform: clientPlatform || null,
        client_version: clientVersion || null,
        user_role: userRole || null,
        effective_on: effectiveOn || null,
        include_superseded_for_history: includeHist,
        top_k: 5,
      });
      setRes(r);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="stack">
      <section className="card stack-sm">
        <div>
          <h2>平台规则与帮助知识库 · 混合检索调试台</h2>
          <p className="muted" style={{ marginBottom: 0 }}>
            Milvus (`creator_ops_platform_kb`) + SQLite FTS5 BM25 + RRF + Qwen3-Reranker · 支持客户端/版本/身份/生效日期前置过滤
          </p>
        </div>

        <div className="form-row">
          <input
            className="input flex-1"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="输入帮助或规则检索词..."
          />
          <button type="button" className="btn-primary" disabled={busy || !query.trim()} onClick={() => void runSearch()}>
            {busy ? "检索中..." : "执行混合检索"}
          </button>
        </div>

        <div className="form-row">
          <select className="input select-sm" value={clientPlatform} onChange={(e) => setClientPlatform(e.target.value)}>
            <option value="all">平台: all</option>
            <option value="web">web</option>
            <option value="ios">ios</option>
            <option value="android">android</option>
            <option value="desktop_win">desktop_win</option>
            <option value="desktop_mac">desktop_mac</option>
          </select>
          <input className="input" style={{ maxWidth: 120 }} value={clientVersion} onChange={(e) => setClientVersion(e.target.value)} placeholder="版本号" />
          <select className="input select-sm" value={userRole} onChange={(e) => setUserRole(e.target.value)}>
            <option value="creator">身份: creator</option>
            <option value="verified_creator">verified_creator</option>
            <option value="incentive_enabled">incentive_enabled</option>
            <option value="partner">partner</option>
          </select>
          <input className="input" style={{ maxWidth: 140 }} value={effectiveOn} onChange={(e) => setEffectiveOn(e.target.value)} placeholder="YYYY-MM-DD" />
          <label className="toggle-row" style={{ gap: 6 }}>
            <input type="checkbox" checked={includeHist} onChange={(e) => setIncludeHist(e.target.checked)} />
            回溯历史已废止规则
          </label>
        </div>

        {error && <div className="banner banner-err">{error}</div>}

        {res && (
          <div className="stack-xs">
            <div className="telemetry-bar">
              <span>Dense: {res.trace.dense_candidates}</span>
              <span>BM25: {res.trace.sparse_candidates}</span>
              <span>Fused: {res.trace.fused_candidates}</span>
              <span>过滤旧版: {res.trace.superseded_filtered}</span>
              <span>耗时: {res.trace.timings_ms.total ?? 0}ms</span>
              <span>缓存: {res.cache_metadata.hit ? `HIT (${res.cache_metadata.tier})` : "MISS"}</span>
            </div>
            <div className="mono muted-sm">filter_expr: {res.trace.filter_expr || "(none)"}</div>
            {res.citations.length === 0 ? (
              <div className="banner banner-err">当前过滤条件 / 身份权限下无授权命中文档。</div>
            ) : (
              res.citations.map((c) => (
                <div key={c.citation_id} className="mini-hit stack-xs">
                  <div className="row-between">
                    <div>
                      <span className="pill pill-blue">{c.citation_id}</span>{" "}
                      <strong>{c.doc_title}</strong>{" "}
                      <span className={`pill pill-${c.status}`}>{c.status}</span>
                    </div>
                    <span className="mono muted-sm">
                      rerank={c.rerank_score?.toFixed(4) ?? "n/a"} · {c.client_platform}
                    </span>
                  </div>
                  {c.entry_path && <div className="ok-txt" style={{ fontSize: 12 }}>📍 入口：{c.entry_path}</div>}
                  <div className="muted-sm">{c.parent_content.slice(0, 260)}...</div>
                </div>
              ))
            )}
          </div>
        )}
      </section>

      <section className="card">
        <div className="row-between" style={{ marginBottom: 10 }}>
          <h3>平台帮助与规则文档目录（{docs.length} 篇）</h3>
          <select className="input select-sm" value={filterCat} onChange={(e) => setFilterCat(e.target.value)}>
            {CATEGORIES.map((c) => (
              <option key={c || "all"} value={c}>
                {c ? `类目: ${c}` : "全部类目"}
              </option>
            ))}
          </select>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>doc_id</th>
                <th>标题</th>
                <th>类目</th>
                <th>客户端 / 版本</th>
                <th>权限</th>
                <th>生效期</th>
                <th>状态</th>
              </tr>
            </thead>
            <tbody>
              {docs.map((d) => (
                <tr key={d.doc_id}>
                  <td className="mono">{d.doc_id}</td>
                  <td>{d.title}</td>
                  <td>{d.category}</td>
                  <td className="mono">
                    {d.client_platform} {d.min_client_version || d.max_client_version ? `(${d.min_client_version || "0"}~${d.max_client_version || "*"})` : ""}
                  </td>
                  <td>{d.user_role}</td>
                  <td className="mono">{d.effective_from}~{d.effective_to || "长期"}</td>
                  <td>
                    <span className={`pill pill-${d.status}`}>{d.status}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
