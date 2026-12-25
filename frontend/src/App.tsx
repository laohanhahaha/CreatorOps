import { useEffect, useState } from "react";
import { api, type HealthPayload, type VideoItem } from "./api/client";
import {
  studioApi,
  type CreatorListItem,
  type DataAgentSummary,
  type PlatformSummary,
} from "./api/studio";
import { AgentWorkbench } from "./pages/AgentWorkbench";
import { AnalyticsWorkbench } from "./pages/AnalyticsWorkbench";
import { CreatorDashboardPage } from "./pages/CreatorDashboardPage";
import { KnowledgeWorkbench } from "./pages/KnowledgeWorkbench";
import { PlatformKBPage } from "./pages/PlatformKBPage";
import { ReviewWorkbench } from "./pages/ReviewWorkbench";
import { StudioAssistantPage } from "./pages/StudioAssistantPage";

type TabId =
  | "studio_ai"
  | "studio_dashboard"
  | "platform_kb"
  | "review"
  | "knowledge"
  | "analytics"
  | "agent";

const DATA_AND_TOOLS_TABS: Array<{ id: TabId; label: string }> = [
  { id: "studio_dashboard", label: "数据查看与诊断" },
  { id: "platform_kb", label: "平台规则知识库" },
  { id: "review", label: "评论审核台" },
  { id: "knowledge", label: "教程勘误库" },
  { id: "analytics", label: "选题缺口与调试" },
  { id: "agent", label: "环境与工具调试" },
];

function StatusBadge({ ok, label }: { ok: boolean; label: string }) {
  return (
    <span className={`badge ${ok ? "badge-ok" : "badge-warn"}`}>
      <span className="dot" />
      {label}
    </span>
  );
}

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>("studio_ai");
  const [showToolsNav, setShowToolsNav] = useState<boolean>(false);
  const [health, setHealth] = useState<HealthPayload | null>(null);
  const [videos, setVideos] = useState<VideoItem[]>([]);
  const [creators, setCreators] = useState<CreatorListItem[]>([]);
  const [platformSummary, setPlatformSummary] = useState<PlatformSummary | null>(null);
  const [dataAgentSummary, setDataAgentSummary] = useState<DataAgentSummary | null>(null);
  const [activeCreatorId, setActiveCreatorId] = useState<string>("kr_author_6476");
  const [pendingPrompt, setPendingPrompt] = useState<{ creatorId: string; question: string } | null>(null);
  const [refreshTick, setRefreshTick] = useState<number>(0);
  const [error, setError] = useState<string | null>(null);

  const loadGlobal = async () => {
    try {
      const [h, v, cList, pSum, daSum] = await Promise.all([
        api.health(),
        api.listVideos(),
        studioApi.listUnifiedCreators(100).catch(() => studioApi.listCreators(100)),
        studioApi.summary(),
        studioApi.dataAgentSummary().catch(() => null),
      ]);
      setHealth(h);
      setVideos(v);
      setCreators(cList);
      setPlatformSummary(pSum);
      setDataAgentSummary(daSum);
      if (cList.length > 0 && !cList.some((c) => c.creator_id === activeCreatorId)) {
        setActiveCreatorId(cList[0].creator_id);
      }
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  useEffect(() => {
    void loadGlobal();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [refreshTick]);

  const bumpRefresh = () => setRefreshTick((t) => t + 1);

  const jumpToAssistant = (creatorId: string, question: string) => {
    setActiveCreatorId(creatorId);
    setPendingPrompt({ creatorId, question });
    setActiveTab("studio_ai");
  };

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-title">CreatorOps</div>
          <div className="brand-sub">
            基于 LangGraph 多智能体动态编排与 Agentic RAG 的创作者智能运营助手
          </div>
        </div>
        <div className="status-row">
          {error ? (
            <StatusBadge ok={false} label={`API 离线 (${error})`} />
          ) : health ? (
            <>
              <StatusBadge
                ok={health.orchestrator.available}
                label={`LangGraph ${health.orchestrator.version ?? ""}`.trim()}
              />
              <StatusBadge ok={health.llm.available} label={`LLM: ${health.llm.model ?? "N/A"}`} />
              <StatusBadge ok={health.gpu.cuda_available} label={health.gpu.device_name ?? "CPU Mode"} />
              <StatusBadge ok={health.milvus.ok} label={health.milvus.ok ? "Milvus 就绪" : "BM25 模式"} />
              <StatusBadge
                ok={Boolean(dataAgentSummary?.kuairec?.ready)}
                label={
                  dataAgentSummary?.kuairec?.ready
                    ? `KuaiRec ${dataAgentSummary.kuairec.counts?.videos?.toLocaleString() ?? 0} 视频`
                    : "KuaiRec 未导入"
                }
              />
              <StatusBadge
                ok={Boolean(platformSummary?.seeded)}
                label={
                  platformSummary?.seeded
                    ? `平台账号 ${platformSummary.counts.creators ?? 0}`
                    : "平台数据未灌入"
                }
              />
            </>
          ) : (
            <StatusBadge ok={false} label="检测运行环境..." />
          )}
        </div>
      </header>

      <div className="workspace">
        <nav className="sidebar">
          <div className="nav-group-label">统一智能助手</div>
          <button
            type="button"
            className={`nav-btn ${activeTab === "studio_ai" ? "active" : ""}`}
            onClick={() => setActiveTab("studio_ai")}
          >
            ✦ 智能运营助手
          </button>

          <div className="nav-divider" />
          <button
            type="button"
            className="nav-collapse-btn"
            onClick={() => setShowToolsNav((v) => !v)}
          >
            <span>数据查看与调试工具</span>
            <span>{showToolsNav || activeTab !== "studio_ai" ? "▾" : "▸"}</span>
          </button>
          {(showToolsNav || activeTab !== "studio_ai") &&
            DATA_AND_TOOLS_TABS.map((tab) => (
              <button
                key={tab.id}
                type="button"
                className={`nav-btn nav-btn-sub ${tab.id === activeTab ? "active" : ""}`}
                onClick={() => setActiveTab(tab.id)}
              >
                {tab.label}
              </button>
            ))}
        </nav>

        <main className="main">
          {activeTab === "studio_ai" && (
            <StudioAssistantPage
              creators={creators}
              activeCreatorId={activeCreatorId}
              onChangeCreator={setActiveCreatorId}
              pendingPrompt={pendingPrompt}
              onClearPendingPrompt={() => setPendingPrompt(null)}
            />
          )}
          {activeTab === "studio_dashboard" && (
            <CreatorDashboardPage
              creators={creators.filter((c) => c.data_source !== "kuairec_real")}
              activeCreatorId={
                activeCreatorId.startsWith("kr_author_")
                  ? (creators.find((c) => c.data_source !== "kuairec_real")?.creator_id ?? "cr_0001")
                  : activeCreatorId
              }
              onChangeCreator={setActiveCreatorId}
              onAskAI={jumpToAssistant}
            />
          )}
          {activeTab === "platform_kb" && <PlatformKBPage />}
          {activeTab === "review" && (
            <ReviewWorkbench videos={videos} onDataChanged={bumpRefresh} />
          )}
          {activeTab === "knowledge" && (
            <KnowledgeWorkbench videos={videos} onDataChanged={bumpRefresh} />
          )}
          {activeTab === "analytics" && <AnalyticsWorkbench refreshTick={refreshTick} />}
          {activeTab === "agent" && <AgentWorkbench health={health} />}
        </main>
      </div>
    </div>
  );
}
