import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  studioApi,
  type AnalysisPlanItem,
  type AssistantQueryResult,
  type ChartSpec,
  type CreatorListItem,
  type ExecutionMode,
  type ExecutionPlan,
  type HypothesisItem,
  type StreamEvent,
} from "../api/studio";
import { DynamicChart } from "../components/DynamicChart";

interface LiveStep {
  tool: string;
  toolCallId?: string;
  status: "running" | "done" | "error";
  parallel?: boolean;
  detail?: string;
}

interface LiveAgentRun {
  taskId: string;
  agentName: string;
  displayName: string;
  objective: string;
  status: "running" | "completed" | "partial" | "failed" | "timeout";
  parallel?: boolean;
  latencyMs?: number;
  stepsExecuted?: number;
  evidenceIds: string[];
  toolsUsed: string[];
  summary?: string;
}

interface ChatTurn {
  id: string;
  creatorId: string;
  creatorLabel: string;
  dataSource: string;
  question: string;
  streaming: boolean;
  executionMode: ExecutionMode;
  executionPlan: ExecutionPlan | null;
  agentRuns: LiveAgentRun[];
  handoffs: Array<{ from_agent: string; recommended_agent?: string; reason: string }>;
  replanCount: number;
  steps: LiveStep[];
  ragStages: Array<{ stage: string; round?: number; strategy?: string; stop_reason?: string; returned?: number }>;
  analysisPlans: AnalysisPlanItem[];
  analysisSteps: Array<{ step_id: string; action: string; status: string; evidence_id?: string }>;
  liveHypotheses: HypothesisItem[];
  verificationStatus: { passed?: boolean; outcome?: string } | null;
  hookBlocks: Array<{ tool: string; rule: string; reason: string }>;
  liveCharts: ChartSpec[];
  draftTokens: string;
  result: AssistantQueryResult | null;
  error: string | null;
  aborted?: boolean;
}

interface SessionRecord {
  id: string;
  creatorId: string;
  title: string;
  updatedAt: number;
  turns: ChatTurn[];
}

const STORAGE_KEY = "creator_ops_sessions_v2";

const PRESET_PROMPTS: Array<{ creatorId: string; tag: string; label: string; question: string }> = [
  {
    creatorId: "kr_author_6476",
    tag: "直接对话",
    label: "能力介绍",
    question: "你能帮我做什么？",
  },
  {
    creatorId: "kr_author_6476",
    tag: "快捷查数",
    label: "近 7 天播放量",
    question: "我最近七天的播放量是多少？",
  },
  {
    creatorId: "kr_author_6476",
    tag: "Data Agent",
    label: "播放与转粉深度归因",
    question: "帮我深入分析最近一个月视频播放量和每千次播放涨粉效率变化的原因，并验证到底是哪类视频造成的。",
  },
  {
    creatorId: "cr_0001",
    tag: "Knowledge Agent",
    label: "激励政策版本变化对比",
    question: "比较不同版本的平台激励政策，告诉我哪些条件发生了变化，以及这些变化对我有什么影响。",
  },
  {
    creatorId: "kr_author_6476",
    tag: "多智能体协作",
    label: "数据+规则+优质视频增长计划",
    question: "分析我最近的运营表现，结合平台规则和历史优质视频，制定下个月的增长计划。",
  },
  {
    creatorId: "kr_author_6476",
    tag: "多目标+边界",
    label: "数据+政策+评论区意见",
    question: "分析我的账号数据、查询平台最新政策，并总结最近评论区的用户意见。",
  },
  {
    creatorId: "cr_0007",
    tag: "版本操作",
    label: "Android 4.10 移除粉丝",
    question: "怎么移除一个已经关注我的粉丝？",
  },
];

const MODE_LABELS: Record<ExecutionMode, string> = {
  direct_answer: "Direct Answer",
  direct_tool_use: "Direct Tool Use",
  single_agent_delegation: "Single Agent Delegation",
  multi_agent_collaboration: "Multi-Agent Collaboration",
};

function hypothesisBadge(status: HypothesisItem["status"]): { cls: string; text: string } {
  if (status === "supported") return { cls: "pill-approved", text: "已验证支持" };
  if (status === "contradicted") return { cls: "pill-rejected", text: "数据证伪" };
  if (status === "inconclusive") return { cls: "pill-pending", text: "暂未定论" };
  return { cls: "pill-muted", text: "数据不可验证" };
}

function sourceBadgeText(src?: string): string {
  if (src === "kuairec_real") return "KuaiRec 真实历史数据集 (2020-07-05 ~ 2020-09-05)";
  if (src === "user_hypothetical") return "用户假设情景测算";
  return "CreatorOps 模拟平台账号数据";
}

function loadStoredSessions(): SessionRecord[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as SessionRecord[];
    if (!Array.isArray(parsed)) return [];
    return parsed.slice(0, 30).map((s) => ({
      ...s,
      turns: (s.turns ?? []).map((t) => ({ ...t, streaming: false })),
    }));
  } catch {
    return [];
  }
}

function saveStoredSessions(sessions: SessionRecord[]): void {
  try {
    const compact = sessions.slice(0, 25).map((s) => ({
      ...s,
      turns: s.turns.slice(-12).map((t) => ({ ...t, streaming: false })),
    }));
    localStorage.setItem(STORAGE_KEY, JSON.stringify(compact));
  } catch {
    // Ignore storage quota errors
  }
}

function createEmptySession(creatorId: string): SessionRecord {
  return {
    id: crypto.randomUUID(),
    creatorId,
    title: "新对话",
    updatedAt: Date.now(),
    turns: [],
  };
}

function isComplexTurn(turn: ChatTurn): boolean {
  const mode = turn.result?.execution_mode ?? turn.executionMode;
  if (mode === "single_agent_delegation" || mode === "multi_agent_collaboration") return true;
  if (turn.agentRuns.length > 0 || (turn.result?.task_results?.length ?? 0) > 0) return true;
  if (turn.executionPlan || turn.result?.execution_plan) return true;
  const nonSubmitTools = turn.steps.filter((s) => s.tool !== "submit_assistant_answer");
  return nonSubmitTools.length >= 2 || turn.analysisSteps.length > 0;
}

export function StudioAssistantPage({
  creators,
  activeCreatorId,
  onChangeCreator,
  pendingPrompt,
  onClearPendingPrompt,
}: {
  creators: CreatorListItem[];
  activeCreatorId: string;
  onChangeCreator: (cid: string) => void;
  pendingPrompt: { creatorId: string; question: string } | null;
  onClearPendingPrompt: () => void;
}) {
  const [sessions, setSessions] = useState<SessionRecord[]>(() => {
    const stored = loadStoredSessions();
    return stored.length > 0 ? stored : [createEmptySession(activeCreatorId)];
  });
  const [activeSessionId, setActiveSessionId] = useState<string>(() => {
    const stored = loadStoredSessions();
    const match = stored.find((s) => s.creatorId === activeCreatorId);
    return match?.id ?? stored[0]?.id ?? "";
  });
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [copiedEntry, setCopiedEntry] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  // Ensure an active session always exists for the active creator
  const creatorSessions = sessions
    .filter((s) => s.creatorId === activeCreatorId)
    .sort((a, b) => b.updatedAt - a.updatedAt);

  const activeSession =
    creatorSessions.find((s) => s.id === activeSessionId) ?? creatorSessions[0] ?? null;

  useEffect(() => {
    if (!activeSession) {
      const fresh = createEmptySession(activeCreatorId);
      setSessions((prev) => [fresh, ...prev]);
      setActiveSessionId(fresh.id);
    } else if (activeSession.id !== activeSessionId) {
      setActiveSessionId(activeSession.id);
    }
  }, [activeCreatorId, activeSession, activeSessionId]);

  useEffect(() => {
    saveStoredSessions(sessions);
  }, [sessions]);

  const visibleTurns = activeSession?.turns ?? [];
  const activeCreator = creators.find((c) => c.creator_id === activeCreatorId) ?? null;
  const kuairecCreators = creators.filter((c) => c.data_source === "kuairec_real");
  const simCreators = creators.filter((c) => c.data_source !== "kuairec_real");

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [visibleTurns.length, activeSessionId]);

  useEffect(() => {
    if (pendingPrompt) {
      onChangeCreator(pendingPrompt.creatorId);
      const q = pendingPrompt.question;
      onClearPendingPrompt();
      void sendQuestion(q, pendingPrompt.creatorId);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingPrompt]);

  const startNewSession = (cid = activeCreatorId) => {
    if (busy) return;
    const fresh = createEmptySession(cid);
    setSessions((prev) => [fresh, ...prev]);
    setActiveSessionId(fresh.id);
    setInput("");
  };

  const deleteSession = (sid: string) => {
    if (busy) return;
    setSessions((prev) => {
      const next = prev.filter((s) => s.id !== sid);
      if (!next.some((s) => s.creatorId === activeCreatorId)) {
        const fresh = createEmptySession(activeCreatorId);
        setActiveSessionId(fresh.id);
        return [fresh, ...next];
      }
      return next;
    });
  };

  const sendQuestion = async (question: string, creatorOverride?: string) => {
    const q = question.trim();
    const cid = creatorOverride || activeCreatorId;
    if (!q || !cid || busy) return;

    let targetSessionId = activeSession?.id ?? "";
    if (creatorOverride && creatorOverride !== activeCreatorId) {
      onChangeCreator(creatorOverride);
      const existingForTarget = sessions.find((s) => s.creatorId === creatorOverride);
      if (existingForTarget) {
        targetSessionId = existingForTarget.id;
      } else {
        const fresh = createEmptySession(creatorOverride);
        targetSessionId = fresh.id;
        setSessions((prev) => [fresh, ...prev]);
      }
      setActiveSessionId(targetSessionId);
    } else if (!targetSessionId) {
      const fresh = createEmptySession(cid);
      targetSessionId = fresh.id;
      setSessions((prev) => [fresh, ...prev]);
      setActiveSessionId(targetSessionId);
    }

    const cMeta = creators.find((c) => c.creator_id === cid);
    const turnId = crypto.randomUUID();
    setInput("");
    setBusy(true);

    const newTurn: ChatTurn = {
      id: turnId,
      creatorId: cid,
      creatorLabel: cMeta ? `${cMeta.display_name} (${cid})` : cid,
      dataSource: cMeta?.data_source ?? (cid.startsWith("kr_author_") ? "kuairec_real" : "platform_simulated"),
      question: q,
      streaming: true,
      executionMode: "direct_answer",
      executionPlan: null,
      agentRuns: [],
      handoffs: [],
      replanCount: 0,
      steps: [],
      ragStages: [],
      analysisPlans: [],
      analysisSteps: [],
      liveHypotheses: [],
      verificationStatus: null,
      hookBlocks: [],
      liveCharts: [],
      draftTokens: "",
      result: null,
      error: null,
    };

    setSessions((prev) =>
      prev.map((s) =>
        s.id === targetSessionId
          ? {
              ...s,
              title: s.turns.length === 0 ? q.slice(0, 26) : s.title,
              updatedAt: Date.now(),
              turns: [...s.turns, newTurn],
            }
          : s
      )
    );

    const patchTurn = (fn: (t: ChatTurn) => ChatTurn) =>
      setSessions((prev) =>
        prev.map((s) =>
          s.id === targetSessionId
            ? { ...s, updatedAt: Date.now(), turns: s.turns.map((t) => (t.id === turnId ? fn(t) : t)) }
            : s
        )
      );

    const ctrl = new AbortController();
    abortRef.current = ctrl;
    try {
      await studioApi.streamAsk(
        { creator_id: cid, question: q, session_id: targetSessionId },
        (ev: StreamEvent) => {
          if (ev.event === "execution_mode") {
            const mode = String(ev.data.mode ?? "direct_answer") as ExecutionMode;
            patchTurn((t) => ({ ...t, executionMode: mode }));
          } else if (ev.event === "plan_update") {
            patchTurn((t) => ({ ...t, executionPlan: ev.data as unknown as ExecutionPlan }));
          } else if (ev.event === "replan") {
            patchTurn((t) => ({ ...t, replanCount: t.replanCount + 1 }));
          } else if (ev.event === "agent_start") {
            const run: LiveAgentRun = {
              taskId: String(ev.data.task_id ?? crypto.randomUUID()),
              agentName: String(ev.data.agent_name ?? ""),
              displayName: String(ev.data.display_name ?? ev.data.agent_name ?? "Agent"),
              objective: String(ev.data.objective ?? ""),
              status: "running",
              parallel: Boolean(ev.data.parallel),
              evidenceIds: [],
              toolsUsed: [],
            };
            patchTurn((t) => ({ ...t, agentRuns: [...t.agentRuns, run] }));
          } else if (ev.event === "agent_end") {
            const tid = String(ev.data.task_id ?? "");
            patchTurn((t) => ({
              ...t,
              agentRuns: t.agentRuns.map((r) =>
                r.taskId === tid
                  ? {
                      ...r,
                      status: String(ev.data.status ?? "completed") as LiveAgentRun["status"],
                      latencyMs: typeof ev.data.latency_ms === "number" ? ev.data.latency_ms : undefined,
                      stepsExecuted:
                        typeof ev.data.steps_executed === "number" ? ev.data.steps_executed : undefined,
                      evidenceIds: Array.isArray(ev.data.evidence_ids)
                        ? (ev.data.evidence_ids as string[])
                        : [],
                      toolsUsed: Array.isArray(ev.data.tools_used)
                        ? (ev.data.tools_used as string[])
                        : [],
                      summary: typeof ev.data.summary === "string" ? ev.data.summary : undefined,
                    }
                  : r
              ),
            }));
          } else if (ev.event === "handoff") {
            patchTurn((t) => ({
              ...t,
              handoffs: [
                ...t.handoffs,
                {
                  from_agent: String(ev.data.from_agent ?? ""),
                  recommended_agent:
                    typeof ev.data.recommended_agent === "string"
                      ? ev.data.recommended_agent
                      : undefined,
                  reason: String(ev.data.reason ?? ""),
                },
              ],
            }));
          } else if (ev.event === "tool_start") {
            const tool = String(ev.data.tool ?? "");
            patchTurn((t) => ({
              ...t,
              steps: [
                ...t.steps,
                {
                  tool,
                  toolCallId:
                    typeof ev.data.tool_call_id === "string" ? ev.data.tool_call_id : undefined,
                  status: "running",
                  parallel: Boolean(ev.data.parallel),
                  detail: String(ev.data.args_preview ?? ""),
                },
              ],
            }));
          } else if (ev.event === "tool_end") {
            const tool = String(ev.data.tool ?? "");
            const tcId = typeof ev.data.tool_call_id === "string" ? ev.data.tool_call_id : undefined;
            const isErr = Boolean(ev.data.is_error);
            patchTurn((t) => {
              const steps = [...t.steps];
              for (let i = steps.length - 1; i >= 0; i -= 1) {
                const match = tcId ? steps[i].toolCallId === tcId : steps[i].tool === tool;
                if (match && steps[i].status === "running") {
                  steps[i] = { ...steps[i], status: isErr ? "error" : "done" };
                  break;
                }
              }
              return { ...t, steps };
            });
          } else if (ev.event === "rag_stage") {
            patchTurn((t) => ({
              ...t,
              ragStages: [
                ...t.ragStages,
                {
                  stage: String(ev.data.stage ?? ""),
                  round: typeof ev.data.round === "number" ? ev.data.round : undefined,
                  strategy:
                    typeof ev.data.strategy === "string"
                      ? ev.data.strategy
                      : typeof ev.data.method === "string"
                        ? ev.data.method
                        : undefined,
                  stop_reason:
                    typeof ev.data.stop_reason === "string" ? ev.data.stop_reason : undefined,
                  returned: typeof ev.data.returned === "number" ? ev.data.returned : undefined,
                },
              ],
            }));
          } else if (ev.event === "analysis_plan") {
            const plan = ev.data as unknown as AnalysisPlanItem;
            patchTurn((t) => ({ ...t, analysisPlans: [...t.analysisPlans, plan] }));
          } else if (ev.event === "analysis_step") {
            const st = {
              step_id: String(ev.data.step_id ?? ""),
              action: String(ev.data.action ?? ""),
              status: String(ev.data.status ?? "running"),
              evidence_id: typeof ev.data.evidence_id === "string" ? ev.data.evidence_id : undefined,
            };
            patchTurn((t) => {
              const list = [...t.analysisSteps];
              const idx = list.findIndex((x) => x.step_id === st.step_id);
              if (idx >= 0) list[idx] = st;
              else list.push(st);
              return { ...t, analysisSteps: list };
            });
          } else if (ev.event === "hypotheses_update") {
            const hyps = (ev.data.hypotheses ?? []) as HypothesisItem[];
            patchTurn((t) => ({ ...t, liveHypotheses: hyps }));
          } else if (ev.event === "verification") {
            patchTurn((t) => ({
              ...t,
              verificationStatus: {
                passed: Boolean(ev.data.passed),
                outcome: String(ev.data.outcome ?? ""),
              },
            }));
          } else if (ev.event === "hook_block") {
            patchTurn((t) => ({
              ...t,
              hookBlocks: [
                ...t.hookBlocks,
                {
                  tool: String(ev.data.tool ?? ""),
                  rule: String(ev.data.rule ?? ""),
                  reason: String(ev.data.reason ?? ""),
                },
              ],
            }));
          } else if (ev.event === "chart") {
            const ch = ev.data as unknown as ChartSpec;
            patchTurn((t) =>
              t.liveCharts.some((x) => x.chart_id === ch.chart_id)
                ? t
                : { ...t, liveCharts: [...t.liveCharts, ch] }
            );
          } else if (ev.event === "token") {
            const delta = String(ev.data.delta ?? "");
            patchTurn((t) => ({ ...t, draftTokens: t.draftTokens + delta }));
          } else if (ev.event === "result") {
            const res = ev.data as unknown as AssistantQueryResult;
            patchTurn((t) => ({
              ...t,
              result: res,
              executionMode: res.execution_mode ?? t.executionMode,
              executionPlan: res.execution_plan ?? t.executionPlan,
              streaming: false,
            }));
          } else if (ev.event === "error") {
            patchTurn((t) => ({
              ...t,
              error: String(ev.data.message ?? "请求失败"),
              streaming: false,
            }));
          } else if (ev.event === "done") {
            patchTurn((t) => ({ ...t, streaming: false }));
          }
        },
        ctrl.signal
      );
    } catch (err) {
      if ((err as Error).name === "AbortError") {
        patchTurn((t) => ({ ...t, streaming: false, aborted: true, error: "已手动停止生成" }));
      } else {
        patchTurn((t) => ({
          ...t,
          error: err instanceof Error ? err.message : String(err),
          streaming: false,
        }));
      }
    } finally {
      abortRef.current = null;
      setBusy(false);
    }
  };

  const copyEntry = (entry: string) => {
    void navigator.clipboard?.writeText(entry);
    setCopiedEntry(entry);
    setTimeout(() => setCopiedEntry(null), 1500);
  };

  return (
    <div className="assistant-shell">
      <aside className="session-rail card">
        <div className="row-between" style={{ marginBottom: 10 }}>
          <strong style={{ fontSize: 13 }}>历史会话</strong>
          <button
            type="button"
            className="chip-btn"
            disabled={busy}
            onClick={() => startNewSession()}
          >
            + 新对话
          </button>
        </div>
        <div className="session-list">
          {creatorSessions.map((s) => (
            <div
              key={s.id}
              className={`session-item ${s.id === activeSession?.id ? "selected" : ""}`}
            >
              <button
                type="button"
                className="session-select-btn"
                disabled={busy}
                onClick={() => setActiveSessionId(s.id)}
              >
                <div className="session-title">{s.title}</div>
                <div className="muted-sm">
                  {s.turns.length} 轮 · {new Date(s.updatedAt).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
                </div>
              </button>
              {creatorSessions.length > 1 && (
                <button
                  type="button"
                  className="session-del-btn"
                  title="删除会话"
                  disabled={busy}
                  onClick={() => deleteSession(s.id)}
                >
                  ×
                </button>
              )}
            </div>
          ))}
        </div>
      </aside>

      <div className="stack studio-page flex-1">
        <section className="card">
          <div className="row-between">
            <div>
              <h2>CreatorOps 智能运营助手</h2>
              <p className="muted" style={{ marginBottom: 0 }}>
                统一自然语言入口 · 自主决策直接回答、普通工具调用或动态委派 Knowledge / Data 专业智能体协作
              </p>
            </div>
            <div className="form-row" style={{ marginBottom: 0 }}>
              <label className="muted-sm" htmlFor="creator-select">当前创作者：</label>
              <select
                id="creator-select"
                disabled={busy}
                className="input select-sm"
                style={{ maxWidth: 320 }}
                value={activeCreatorId}
                onChange={(e) => onChangeCreator(e.target.value)}
              >
                {kuairecCreators.length > 0 && (
                  <optgroup label="KuaiRec 真实历史作者（2020-07-05 ~ 2020-09-05）">
                    {kuairecCreators.map((c) => (
                      <option key={c.creator_id} value={c.creator_id}>
                        [真实] {c.display_name} ({c.video_count}视频)
                      </option>
                    ))}
                  </optgroup>
                )}
                <optgroup label="CreatorOps 平台账号（含多版本客户端与 24h 漏斗）">
                  {simCreators.map((c) => (
                    <option key={c.creator_id} value={c.creator_id}>
                      [模拟] {c.creator_id} · {c.display_name} ({c.client_platform} {c.client_version})
                    </option>
                  ))}
                </optgroup>
              </select>
            </div>
          </div>

          {activeCreator && (
            <div className="source-context-bar">
              <span
                className={`pill ${
                  activeCreator.data_source === "kuairec_real" ? "pill-approved" : "pill-blue"
                }`}
              >
                {sourceBadgeText(activeCreator.data_source)}
              </span>
              <span>主分类：{activeCreator.primary_category}</span>
              <span>样本视频：{activeCreator.video_count} 条</span>
              {activeCreator.data_source === "kuairec_real" ? (
                <>
                  {activeCreator.date_range?.start && activeCreator.date_range?.end && (
                    <span>
                      观测窗口：{activeCreator.date_range.start} ~ {activeCreator.date_range.end}
                    </span>
                  )}
                  {activeCreator.total_plays !== undefined && (
                    <span>累计播放：{activeCreator.total_plays.toLocaleString()}</span>
                  )}
                </>
              ) : (
                <>
                  <span>粉丝：{activeCreator.follower_count.toLocaleString()}</span>
                  <span>
                    客户端：{activeCreator.client_platform} {activeCreator.client_version}
                  </span>
                </>
              )}
            </div>
          )}

          <div className="preset-row" style={{ marginTop: 10, marginBottom: 0 }}>
            {PRESET_PROMPTS.map((p) => (
              <button
                key={p.label}
                type="button"
                className="chip-btn"
                disabled={busy}
                onClick={() => void sendQuestion(p.question, p.creatorId)}
              >
                <span className="muted-sm">[{p.tag}]</span> {p.label}
              </button>
            ))}
          </div>
        </section>

        <section className="chat-stream stack">
          {visibleTurns.length === 0 && (
            <div className="card empty-hero">
              <div className="empty-title">直接提问即可，无需选择工作流或智能体</div>
              <p className="muted">
                简单问题即时回答或单步查数；复杂归因、版本政策对比与增长策略会自动调度专业智能体并行协作与事实核验。
              </p>
            </div>
          )}

          {visibleTurns.map((turn) => {
            const charts = turn.result?.charts?.length ? turn.result.charts : turn.liveCharts;
            const hyps = turn.result?.hypotheses?.length ? turn.result.hypotheses : turn.liveHypotheses;
            const evidences = turn.result?.data_evidences ?? [];
            const activeRange = turn.result?.data_date_range;
            const complex = isComplexTurn(turn);
            const execSummary = turn.result?.execution_summary;
            const mode = turn.result?.execution_mode ?? turn.executionMode;
            const plan = turn.result?.execution_plan ?? turn.executionPlan;
            const parallelSavedMs = (execSummary?.parallel_batches ?? []).reduce(
              (acc, b) => acc + (b.saved_ms ?? 0),
              0
            );
            const nonSubmitSteps = turn.steps.filter((s) => s.tool !== "submit_assistant_answer");

            return (
              <article key={turn.id} className="stack-sm">
                <div className="chat-user">
                  <div className="chat-meta">
                    {turn.creatorLabel} ·{" "}
                    {turn.dataSource === "kuairec_real" ? "KuaiRec历史样本" : "模拟平台"}
                  </div>
                  <div>{turn.question}</div>
                </div>

                <div className="card chat-assistant stack-sm">
                  {/* Complex tasks: clean real-time collaboration checklist (ZERO fake timers) */}
                  {complex && (
                    <div className="collab-box">
                      <div className="row-between">
                        <div className="form-row" style={{ marginBottom: 0 }}>
                          <span className="pill pill-blue">{MODE_LABELS[mode]}</span>
                          {execSummary?.parallel_execution_used && (
                            <span className="pill pill-approved">
                              ⚡ 并行协作{parallelSavedMs > 5 ? ` · 节省 ${(parallelSavedMs / 1000).toFixed(2)}s` : ""}
                            </span>
                          )}
                          {turn.replanCount > 0 && (
                            <span className="pill pill-pending">动态重规划 ×{turn.replanCount}</span>
                          )}
                        </div>
                        {turn.streaming && <span className="muted-sm">实时执行中...</span>}
                      </div>

                      <ul className="progress-checklist">
                        {plan && (
                          <li className="progress-item done">
                            ✓ 已识别并规划 {plan.tasks.length} 个子任务（修订 R{plan.revision}）
                          </li>
                        )}
                        {turn.agentRuns.map((ar) => {
                          const icon =
                            ar.status === "running"
                              ? "●"
                              : ar.status === "failed" || ar.status === "timeout"
                                ? "✕"
                                : "✓";
                          const cls =
                            ar.status === "running"
                              ? "running"
                              : ar.status === "failed" || ar.status === "timeout"
                                ? "error"
                                : "done";
                          const dur =
                            ar.latencyMs !== undefined ? ` (${(ar.latencyMs / 1000).toFixed(2)}s)` : "";
                          return (
                            <li key={ar.taskId} className={`progress-item ${cls}`}>
                              {icon} {ar.displayName}{" "}
                              {ar.status === "running"
                                ? `正在执行：${ar.objective}`
                                : ar.status === "failed" || ar.status === "timeout"
                                  ? `未完成（${ar.status}）`
                                  : `已完成${ar.evidenceIds.length ? `（${ar.evidenceIds.length} 条证据）` : ""}`}
                              {dur}
                            </li>
                          );
                        })}
                        {turn.handoffs.map((h, i) => (
                          <li key={`ho-${i}`} className="progress-item done">
                            ↪ 受控 Handoff：{h.from_agent} → Supervisor（建议协作：{h.recommended_agent ?? "补充查询"}）
                          </li>
                        ))}
                        {turn.verificationStatus ? (
                          <li
                            className={`progress-item ${
                              turn.verificationStatus.passed ? "done" : "error"
                            }`}
                          >
                            {turn.verificationStatus.passed
                              ? `✓ 已完成事实与规则核验 (${turn.verificationStatus.outcome})`
                              : `✕ 核验发现问题，触发自动修正`}
                          </li>
                        ) : turn.streaming && turn.steps.some((s) => s.tool === "submit_assistant_answer") ? (
                          <li className="progress-item running">● 正在核验数据与规则</li>
                        ) : turn.streaming ? (
                          <li className="progress-item pending">○ 待核验并整合最终回答</li>
                        ) : null}
                      </ul>

                      <details className="trace-drawer">
                        <summary className="muted-sm">
                          展开执行详情（{turn.agentRuns.length} 个专业智能体 · {nonSubmitSteps.length} 次工具调用）
                        </summary>
                        <div className="stack-xs" style={{ marginTop: 8 }}>
                          {nonSubmitSteps.length > 0 && (
                            <div className="step-strip">
                              {nonSubmitSteps.map((s, idx) => (
                                <span
                                  key={`${s.tool}-${idx}`}
                                  className={`pill ${
                                    s.status === "done"
                                      ? "pill-approved"
                                      : s.status === "error"
                                        ? "pill-rejected"
                                        : "pill-blue"
                                  }`}
                                >
                                  {s.status === "running" ? "● " : s.status === "error" ? "✕ " : "✓ "}
                                  {s.tool}
                                  {s.parallel ? " [并行]" : ""}
                                </span>
                              ))}
                            </div>
                          )}
                          {turn.agentRuns.map((ar) => (
                            <div key={`det-${ar.taskId}`} className="mini-hit">
                              <strong>{ar.displayName}</strong> · <span className="mono">{ar.taskId}</span>{" "}
                              · 工具：{ar.toolsUsed.join(", ") || "无"} · 证据：{ar.evidenceIds.join(", ") || "无"}
                              {ar.summary && <div className="muted-sm" style={{ marginTop: 4 }}>{ar.summary}</div>}
                            </div>
                          ))}
                        </div>
                      </details>
                    </div>
                  )}

                  {/* Simple tasks while streaming: subtle single-line indicator only */}
                  {!complex && turn.streaming && (
                    <div className="muted-sm">
                      {nonSubmitSteps.length > 0
                        ? `● 正在执行 ${nonSubmitSteps[nonSubmitSteps.length - 1].tool}...`
                        : "● 正在思考..."}
                    </div>
                  )}

                  {turn.hookBlocks.length > 0 && (
                    <div className="banner banner-err" style={{ marginTop: 0 }}>
                      <strong>事实与口径核验拦截（自动纠错）：</strong>
                      {turn.hookBlocks.map((hb, i) => (
                        <div key={i} className="mono" style={{ fontSize: 12, marginTop: 4 }}>
                          [{hb.rule}] {hb.tool}: {hb.reason}
                        </div>
                      ))}
                    </div>
                  )}

                  {turn.error && (
                    <div className="banner banner-err row-between">
                      <span>{turn.error}</span>
                      <button
                        type="button"
                        className="chip-btn"
                        disabled={busy}
                        onClick={() => void sendQuestion(turn.question, turn.creatorId)}
                      >
                        ↻ 重试
                      </button>
                    </div>
                  )}

                  {turn.result?.eligibility_assessments?.map((el) => (
                    <div key={el.rule_id} className="elig-card">
                      <div className="row-between">
                        <strong>
                          {el.program_name}（{el.version}）· 满足 {el.passed_count} / {el.total_count} 项
                        </strong>
                        <span className={`pill ${el.overall_eligible ? "pill-approved" : "pill-pending"}`}>
                          {el.overall_eligible ? "符合条件" : "暂未达标"}
                        </span>
                      </div>
                      <div className="telemetry-bar">
                        <span>近 7 天播放：{el.views_last_7d.toLocaleString()}</span>
                        <span>日均：{el.avg_daily_views_7d.toLocaleString()}</span>
                        <span>未来 3 天即将失效：{el.expiring_views_next_3d.toLocaleString()}</span>
                        {el.views_shortfall !== null && (
                          <span className="warn-txt">差额：{el.views_shortfall.toLocaleString()} 次</span>
                        )}
                      </div>
                    </div>
                  ))}

                  {turn.result ? (
                    <div className="md-body">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {turn.result.answer_markdown}
                      </ReactMarkdown>
                    </div>
                  ) : turn.draftTokens ? (
                    <div className="md-body muted-stream">{turn.draftTokens}</div>
                  ) : null}

                  {charts.length > 0 && (
                    <div className="chart-grid">
                      {charts.map((spec) => (
                        <DynamicChart key={spec.chart_id} spec={spec} height={250} />
                      ))}
                    </div>
                  )}

                  {hyps.length > 0 && (
                    <div className="stack-xs">
                      <div className="label">假设检验矩阵（{hyps.length}）</div>
                      <div className="hyp-grid">
                        {hyps.map((h) => {
                          const b = hypothesisBadge(h.status);
                          return (
                            <div key={h.id} className="hyp-card">
                              <div className="row-between">
                                <strong>{h.statement}</strong>
                                <span className={`pill ${b.cls}`}>{b.text}</span>
                              </div>
                              <div className="muted-sm" style={{ marginTop: 4 }}>
                                {h.summary}
                                {h.evidence_ids.length > 0 && ` · 依据 [${h.evidence_ids.join(", ")}]`}
                              </div>
                              {h.limitation && (
                                <div className="muted-sm" style={{ marginTop: 2, opacity: 0.85 }}>
                                  限制：{h.limitation}
                                </div>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {evidences.length > 0 && (
                    <details className="evidence-card">
                      <summary>
                        <strong>结构化数据证据（{evidences.length}）</strong>
                        <span className="muted-sm"> · 点击展开查询口径与时间范围</span>
                      </summary>
                      <div className="stack-xs" style={{ marginTop: 8 }}>
                        {evidences.map((ev) => (
                          <details key={ev.evidence_id} className="evidence-card">
                            <summary>
                              <span className="pill pill-approved">[{ev.evidence_id}]</span>{" "}
                              <strong>{ev.operator}</strong>{" "}
                              <span className="muted-sm">
                                ({ev.data_source} · 样本 {ev.sample_size} · {ev.calculation_method})
                              </span>
                            </summary>
                            <pre className="code-block">
                              {JSON.stringify(
                                {
                                  data_source: ev.data_source,
                                  time_range: ev.time_range,
                                  dimensions: ev.dimensions,
                                  filters: ev.filters,
                                  caveats: ev.caveats,
                                },
                                null,
                                2
                              )}
                            </pre>
                          </details>
                        ))}
                      </div>
                    </details>
                  )}

                  {turn.result && turn.result.entry_paths.length > 0 && (
                    <div className="entry-row">
                      <span className="muted-sm">功能入口：</span>
                      {turn.result.entry_paths.map((ep) => (
                        <button
                          key={ep}
                          type="button"
                          className="chip-btn"
                          onClick={() => copyEntry(ep)}
                        >
                          {copiedEntry === ep ? "✓ 已复制：" : "📍 "}
                          {ep}
                        </button>
                      ))}
                    </div>
                  )}

                  {turn.result && turn.result.citations.length > 0 && (
                    <details className="evidence-card">
                      <summary>
                        <strong>平台知识库引用（{turn.result.citations.length}）</strong>
                        <span className="muted-sm"> · 点击查看原文与适用条件</span>
                      </summary>
                      <div className="stack-xs" style={{ marginTop: 8 }}>
                        {turn.result.citations.map((c, idx) => (
                          <details key={`${c.doc_id}-${idx}`} className="evidence-card">
                            <summary>
                              <span className="pill pill-blue">{c.ref_id ?? c.citation_id}</span>{" "}
                              <strong>{c.doc_title}</strong>{" "}
                              <span className="muted-sm">
                                ({c.doc_id} · {c.client_platform} · 生效 {c.effective_from})
                              </span>
                            </summary>
                            <pre className="code-block">{c.parent_content}</pre>
                          </details>
                        ))}
                      </div>
                    </details>
                  )}

                  {turn.result && (
                    <div className="telemetry-bar">
                      <span>模式：{MODE_LABELS[mode]}</span>
                      <span>数据源：{turn.result.data_source ?? turn.dataSource}</span>
                      {activeRange?.start && activeRange?.end && (
                        <span>
                          区间：{activeRange.start} ~ {activeRange.end}
                        </span>
                      )}
                      <span>耗时：{(turn.result.latency_ms / 1000).toFixed(2)}s</span>
                      <span>Tokens：{turn.result.usage.total_tokens.toLocaleString()}</span>
                      {turn.result.timing?.model_calls !== undefined && (
                        <span>模型调用：{turn.result.timing.model_calls}</span>
                      )}
                      {turn.result.verification?.outcome && (
                        <span>核验：{turn.result.verification.outcome}</span>
                      )}
                    </div>
                  )}

                  {turn.result && turn.result.follow_up_suggestions.length > 0 && (
                    <div className="preset-row" style={{ marginBottom: 0 }}>
                      {turn.result.follow_up_suggestions.map((s) => (
                        <button
                          key={s}
                          type="button"
                          className="btn-ghost"
                          disabled={busy}
                          onClick={() => void sendQuestion(s)}
                        >
                          ↳ {s}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              </article>
            );
          })}
          <div ref={bottomRef} />
        </section>

        <section className="card composer">
          <div className="form-row" style={{ marginBottom: 0 }}>
            <input
              className="input flex-1"
              placeholder="输入任意运营问题或连续追问，例如：为什么会下降？排除表现最差的三条视频再看看？对比上个月同期？"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void sendQuestion(input);
                }
              }}
              disabled={busy}
            />
            {busy ? (
              <button
                type="button"
                className="btn-danger"
                onClick={() => abortRef.current?.abort()}
              >
                停止生成
              </button>
            ) : (
              <button
                type="button"
                className="btn-primary"
                disabled={!input.trim()}
                onClick={() => void sendQuestion(input)}
              >
                发送
              </button>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
