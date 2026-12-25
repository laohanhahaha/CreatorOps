import { useEffect, useState } from "react";
import {
  api,
  type DocumentItem,
  type RAGSearchResponse,
  type VideoItem,
} from "../api/client";

export function KnowledgeWorkbench({
  videos,
  onDataChanged,
}: {
  videos: VideoItem[];
  onDataChanged: () => void;
}) {
  const [filterVideo, setFilterVideo] = useState<string>("");
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [seeding, setSeeding] = useState<boolean>(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Errata publishing state
  const [errataVideo, setErrataVideo] = useState<string>("ep01");
  const [errataTitle, setErrataTitle] = useState<string>("");
  const [errataContent, setErrataContent] = useState<string>("");
  const [errataSupersede, setErrataSupersede] = useState<string>("");
  const [publishing, setPublishing] = useState<boolean>(false);

  // Live RAG debugger state
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [searchVideo, setSearchVideo] = useState<string>("");
  const [enableDense, setEnableDense] = useState<boolean>(true);
  const [enableSparse, setEnableSparse] = useState<boolean>(true);
  const [enableRerank, setEnableRerank] = useState<boolean>(true);
  const [enableGov, setEnableGov] = useState<boolean>(true);
  const [searching, setSearching] = useState<boolean>(false);
  const [searchResult, setSearchResult] = useState<RAGSearchResponse | null>(null);

  const loadDocs = async () => {
    const list = await api.listDocuments(filterVideo || undefined);
    setDocs(list);
  };

  useEffect(() => {
    void loadDocs().catch((e) => setError(String(e)));
  }, [filterVideo]);

  const handleSeed = async () => {
    setSeeding(true);
    setError(null);
    setNotice(null);
    try {
      const res = await api.seedDemo();
      setNotice(
        `示例库载入完成：${res.videos_seeded} 期视频，新增索引 ${res.documents_indexed} 篇（跳过未变更 ${res.documents_skipped} 篇），共 ${res.total_children} 个子块写入 SQLite + Milvus。`
      );
      await loadDocs();
      onDataChanged();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSeeding(false);
    }
  };

  const handlePublishErrata = async () => {
    if (!errataTitle.trim() || !errataContent.trim()) return;
    setPublishing(true);
    setError(null);
    setNotice(null);
    try {
      const res = await api.publishErrata({
        video_id: errataVideo,
        title: errataTitle.trim(),
        content: errataContent.trim(),
        supersedes_doc_id: errataSupersede || null,
      });
      setNotice(
        `置顶更正 ${res.doc_id} 已生效（${res.video_id} KB v${res.kb_version}${res.superseded_doc_id ? `，已覆盖旧文档 ${res.superseded_doc_id}` : ""}）`
      );
      setErrataTitle("");
      setErrataContent("");
      setErrataSupersede("");
      await loadDocs();
      onDataChanged();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setPublishing(false);
    }
  };

  const handleSearch = async () => {
    if (!searchQuery.trim()) return;
    setSearching(true);
    setError(null);
    try {
      const res = await api.ragSearch({
        query: searchQuery.trim(),
        video_id: searchVideo || null,
        enable_dense: enableDense,
        enable_sparse: enableSparse,
        enable_rerank: enableRerank,
        enable_governance: enableGov,
        top_k: 5,
      });
      setSearchResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSearching(false);
    }
  };

  const currentDocsForErrata = docs.filter(
    (d) => d.video_id === errataVideo && d.status === "current"
  );

  return (
    <div className="stack">
      <section className="card">
        <div className="row-between">
          <div>
            <h2>多源视频知识库与版本治理</h2>
            <p className="muted">
              管理 SRT 字幕、置顶更正、配套资料与审核沉淀问答，支持一键载入 6 期 AI 教程示例库并追踪过期覆盖状态。
            </p>
          </div>
          <button
            type="button"
            className="btn-primary"
            disabled={seeding}
            onClick={() => void handleSeed()}
          >
            {seeding ? "GPU 向量化入库中..." : "一键载入 6 期 AI 示例库"}
          </button>
        </div>

        {notice && <div className="banner banner-ok">{notice}</div>}
        {error && <div className="banner banner-err">{error}</div>}

        <div className="form-row">
          <select
            className="input select-sm"
            value={filterVideo}
            onChange={(e) => setFilterVideo(e.target.value)}
          >
            <option value="">全部视频（{videos.length} 期）</option>
            {videos.map((v) => (
              <option key={v.video_id} value={v.video_id}>
                {v.video_id} · {v.title}
              </option>
            ))}
          </select>
          <button type="button" className="btn-ghost" onClick={() => void loadDocs()}>
            刷新文档列表
          </button>
        </div>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>doc_id</th>
                <th>视频</th>
                <th>来源类型</th>
                <th>标题</th>
                <th>状态</th>
                <th>覆盖旧文档</th>
                <th>父/子块</th>
              </tr>
            </thead>
            <tbody>
              {docs.map((d) => (
                <tr key={d.doc_id}>
                  <td className="mono">{d.doc_id}</td>
                  <td>{d.video_id}</td>
                  <td>{d.source_type}</td>
                  <td>{d.title || "-"}</td>
                  <td>
                    <span className={`pill pill-${d.status}`}>{d.status}</span>
                  </td>
                  <td className="mono">{d.supersedes_doc_id || "-"}</td>
                  <td>
                    {d.parent_count} / {d.child_count}
                  </td>
                </tr>
              ))}
              {docs.length === 0 && (
                <tr>
                  <td colSpan={7} className="muted">
                    暂无文档，请点击右上角「一键载入 6 期 AI 示例库」。
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      <div className="two-col">
        <section className="card">
          <h3>发布置顶更正（版本覆盖）</h3>
          <p className="muted-sm">
            新增 `pinned_errata` 并原子将指定旧文档在 SQLite 与 Milvus 同步标记为 `superseded`。
          </p>
          <div className="stack-xs">
            <select
              className="input"
              value={errataVideo}
              onChange={(e) => {
                setErrataVideo(e.target.value);
                setErrataSupersede("");
              }}
            >
              {videos.map((v) => (
                <option key={v.video_id} value={v.video_id}>
                  {v.video_id} · {v.title}
                </option>
              ))}
              {videos.length === 0 && <option value="ep01">ep01</option>}
            </select>
            <input
              className="input"
              placeholder="更正标题（例如：启动脚本链接已迁移）"
              value={errataTitle}
              onChange={(e) => setErrataTitle(e.target.value)}
            />
            <select
              className="input"
              value={errataSupersede}
              onChange={(e) => setErrataSupersede(e.target.value)}
            >
              <option value="">可选：选择被本条更正覆盖的旧文档</option>
              {currentDocsForErrata.map((d) => (
                <option key={d.doc_id} value={d.doc_id}>
                  {d.doc_id} ({d.source_type}: {d.title})
                </option>
              ))}
            </select>
            <textarea
              className="textarea"
              rows={3}
              placeholder="输入最新置顶更正正文..."
              value={errataContent}
              onChange={(e) => setErrataContent(e.target.value)}
            />
            <button
              type="button"
              className="btn-primary"
              disabled={publishing || !errataTitle.trim() || !errataContent.trim()}
              onClick={() => void handlePublishErrata()}
            >
              {publishing ? "发布并增量索引中..." : "发布置顶更正"}
            </button>
          </div>
        </section>

        <section className="card">
          <h3>混合检索实时调试器（RAG Pipeline）</h3>
          <p className="muted-sm">
            自由开关 Dense / BM25 / Reranker / Governance，直观对比各阶段召回排名与毫秒耗时。
          </p>
          <div className="stack-xs">
            <div className="form-row">
              <select
                className="input select-sm"
                value={searchVideo}
                onChange={(e) => setSearchVideo(e.target.value)}
              >
                <option value="">全库检索</option>
                {videos.map((v) => (
                  <option key={v.video_id} value={v.video_id}>
                    仅 {v.video_id}
                  </option>
                ))}
              </select>
              <input
                className="input flex-1"
                placeholder="输入检索 Query，例如：CUDA_ERROR_OUT_OF_MEMORY"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !searching) void handleSearch();
                }}
              />
            </div>
            <div className="toggle-row">
              <label>
                <input
                  type="checkbox"
                  checked={enableDense}
                  onChange={(e) => setEnableDense(e.target.checked)}
                />{" "}
                Milvus Dense
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={enableSparse}
                  onChange={(e) => setEnableSparse(e.target.checked)}
                />{" "}
                BM25 Sparse
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={enableRerank}
                  onChange={(e) => setEnableRerank(e.target.checked)}
                />{" "}
                Qwen3 Reranker
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={enableGov}
                  onChange={(e) => setEnableGov(e.target.checked)}
                />{" "}
                Governance
              </label>
            </div>
            <button
              type="button"
              className="btn-secondary"
              disabled={searching || !searchQuery.trim()}
              onClick={() => void handleSearch()}
            >
              {searching ? "检索中..." : "执行检索"}
            </button>

            {searchResult && (
              <div className="stack-xs">
                <div className="telemetry-bar">
                  <span>充分: {String(searchResult.has_sufficient_evidence)}</span>
                  <span>总耗时: {searchResult.trace.timings_ms.total ?? 0}ms</span>
                  <span>Dense: {searchResult.trace.timings_ms.dense_recall ?? 0}ms</span>
                  <span>BM25: {searchResult.trace.timings_ms.sparse_recall ?? 0}ms</span>
                  <span>Rerank: {searchResult.trace.timings_ms.rerank ?? 0}ms</span>
                </div>
                {searchResult.citations.map((c, idx) => (
                  <div key={c.child_id} className="mini-hit">
                    <div>
                      <strong>#{idx + 1}</strong> {c.video_id} · {c.location_label} ({c.source_type}) ·{" "}
                      <span className="mono">
                        rr={c.rerank_score != null ? c.rerank_score.toFixed(4) : "-"} d#{c.dense_rank ?? "-"} b#{c.bm25_rank ?? "-"}
                      </span>
                    </div>
                    <div className="muted-sm">{c.quote}</div>
                  </div>
                ))}
                {searchResult.citations.length === 0 && (
                  <p className="muted-sm">无通过阈值的证据（已触发拒答门控，过滤 {searchResult.trace.dropped_low_confidence} 条低分候选）。</p>
                )}
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
