export interface PlatformSummary {
  seeded: boolean;
  meta: Record<string, string>;
  date_range: { start_date: string | null; end_date: string | null };
  counts: Record<string, number>;
  creators_by_category: Record<string, number>;
  creators_by_tier: Record<string, number>;
  scenarios_by_type: Record<string, number>;
}

export interface DataAgentSummary {
  kuairec: {
    ready: boolean;
    data_source?: string;
    data_version?: string;
    date_min?: string;
    date_max?: string;
    reference_date?: string;
    collect_available_from?: string;
    counts?: Record<string, number>;
  };
  video_semantic_index: {
    collection: string;
    indexed_videos: number;
  };
  analytics_cache: {
    entries: number;
    hits: number;
    misses: number;
    hit_rate: number;
  };
  metric_registry_version: string;
}

export interface CreatorListItem {
  creator_id: string;
  handle: string;
  display_name: string;
  primary_category: string;
  tier: string;
  follower_count: number;
  is_real_name_verified: boolean;
  is_incentive_enabled: boolean;
  client_platform: string;
  client_version: string;
  account_status: string;
  video_count: number;
  data_source?: "kuairec_real" | "platform_simulated";
  date_range?: { start: string | null; end: string | null } | null;
  sample_note?: string;
  total_plays?: number;
}

export interface CreatorRolling30d {
  window_days: number;
  window_start: string;
  window_end: string;
  rolling_valid_views: number;
  rolling_ctr: number;
  views_last_7d: number;
  expiring_views_next_3d: number;
  original_uploads: number;
  new_followers: number;
  unfollows: number;
  net_follower_change: number;
  active_high_violations_90d: number;
}

export interface CreatorEvent {
  event_id: string;
  event_type: string;
  severity: string;
  occurred_at: string;
  expires_at: string | null;
  status: string;
  summary: string;
}

export interface CreatorProfile extends CreatorListItem {
  joined_at: string;
  bio: string;
  baseline_ctr: number;
  baseline_completion_rate: number;
  rolling_30d: CreatorRolling30d;
  recent_events: CreatorEvent[];
}

export interface PlatformVideoListItem {
  video_id: string;
  creator_id: string;
  title: string;
  category: string;
  topic_cluster: string;
  series_name: string;
  duration_sec: number;
  is_original: boolean;
  published_at: string;
  published_date: string;
  publish_hour: number;
  cover_style: string;
  title_has_scenario: boolean;
  imp_24h: number;
  views_24h: number;
  ctr_24h: number;
  completion_24h: number;
  retention_5s: number;
  likes_24h: number;
  favorites_24h: number;
}

export interface ChartSeries {
  name: string;
  data: Array<number | null>;
  yAxisIndex?: number;
  dashed?: boolean;
}

export interface ChartSpec {
  chart_id: string;
  type:
    | "bar"
    | "horizontal_bar"
    | "line"
    | "multi_metric"
    | "funnel"
    | "pie"
    | "scatter"
    | "waterfall"
    | "kpi_cards"
    | "table";
  title: string;
  subtitle?: string;
  unit?: string;
  secondary_unit?: string;
  data_source?: string;
  sample_info?: string;
  evidence_id?: string;
  time_range?: {
    start_date?: string;
    end_date?: string;
    window_days?: number;
    reference_date?: string;
    is_historical_dataset?: boolean;
  };
  x_axis?: string[];
  series?: ChartSeries[];
  stages?: Array<{
    stage: string;
    label: string;
    value: number;
    conversion_from_prev: number;
  }>;
  items?: Array<{ name: string; value: number }>;
  x_label?: string;
  y_label?: string;
  x_unit?: string;
  y_unit?: string;
  points?: Array<{ label: string; x: number; y: number; group?: string }>;
  steps?: Array<{ label: string; value: number; kind: "start" | "delta" | "end" }>;
  cards?: Array<{
    metric_id?: string;
    label: string;
    value: number | null;
    formatted: string;
    unit?: string;
    delta_text?: string | null;
  }>;
  columns?: Array<{ key: string; label: string }>;
  rows?: Array<Record<string, unknown>>;
}

export interface DataEvidenceItem {
  evidence_id: string;
  data_source: string;
  data_version: string;
  query_id: string;
  operator: string;
  metric_definitions: Record<string, string>;
  time_range: Record<string, unknown>;
  dimensions: string[];
  filters: Array<Record<string, unknown>>;
  sample_size: number;
  calculation_method: string;
  coverage?: Record<string, unknown>;
  caveats?: string[];
  chart_ids?: string[];
  cached?: boolean;
}

export interface AnalysisPlanItem {
  objective: string;
  revision: number;
  rationale: string;
  steps: Array<{ id: string; action: string; depends_on?: string[] }>;
}

export interface HypothesisItem {
  id: string;
  statement: string;
  status: "supported" | "contradicted" | "inconclusive" | "unavailable";
  evidence_ids: string[];
  summary: string;
  limitation?: string;
}

export interface EligibilityCriterionResult {
  metric: string;
  label: string;
  op: string;
  threshold: number | string | boolean;
  actual: number | string | boolean;
  passed: boolean;
  gap: number | null;
  unit: string;
}

export interface EligibilityAssessment {
  creator_id: string;
  creator_name: string;
  rule_id: string;
  program_name: string;
  version: string;
  rule_status: string;
  policy_doc_ref: string;
  as_of_date: string;
  window_start_30d: string;
  window_end_30d: string;
  overall_eligible: boolean;
  passed_count: number;
  total_count: number;
  criteria: EligibilityCriterionResult[];
  views_last_7d: number;
  avg_daily_views_7d: number;
  expiring_views_next_3d: number;
  views_shortfall: number | null;
  estimated_days_to_target: number | null;
  top_series: Array<{
    series_name: string;
    topic_cluster: string;
    views_last_30d: number;
    views_last_7d: number;
  }>;
  active_blockers: string[];
  markdown_table: string;
}

export interface VideoDiagnosisPayload {
  video: {
    video_id: string;
    title: string;
    series_name: string;
    published_at: string;
    duration_sec: number;
    cover_style: string;
    publish_hour: number;
    title_has_scenario: boolean;
  };
  peer_sample_size: number;
  primary_signal: string;
  signals: string[];
  comparison_table: string;
  comparison_rows: Array<{
    metric: string;
    label: string;
    current: number;
    baseline: number;
    delta_abs: number;
    delta_pct: number | null;
  }>;
  what_if_ctr_recovery: {
    assumption_impressions: number;
    current_ctr: number;
    target_ctr: number;
    expected_clicks: number;
    additional_clicks: number;
  } | null;
  data_facts: string[];
  possible_causes: string[];
  hypotheses_to_verify: string[];
  charts: ChartSpec[];
}

export interface FollowerTrendsPayload {
  creator_id: string;
  window_start: string;
  window_end: string;
  current_followers: number;
  signals: string[];
  recent_10d: {
    new_followers: number;
    unfollows: number;
    net_change: number;
    avg_daily_net: number;
    avg_daily_unfollows: number;
  };
  prior_window: {
    days: number;
    avg_daily_net: number;
    avg_daily_unfollows: number;
  };
  worst_days: Array<{
    metric_date: string;
    new_followers: number;
    unfollows: number;
    net_follower_change: number;
  }>;
  correlated_events: CreatorEvent[];
  charts: ChartSpec[];
}

export interface ContentInsightsPayload {
  creator_id: string;
  sample_videos: number;
  by_topic: Array<{
    key: string;
    video_count: number;
    avg_views_24h: number;
    avg_ctr_24h: number;
    avg_completion_24h: number;
  }>;
  by_cover_style: Array<{
    key: string;
    video_count: number;
    avg_views_24h: number;
    avg_ctr_24h: number;
  }>;
  top_videos: Array<{
    video_id: string;
    title: string;
    views_24h: number;
    ctr_24h: number;
  }>;
  caveat: string;
  charts: ChartSpec[];
}

export interface PlatformKBDoc {
  doc_id: string;
  category: string;
  source_type: string;
  title: string;
  status: "current" | "superseded" | "archived";
  supersedes_doc_id: string | null;
  authority_weight: number;
  client_platform: string;
  min_client_version: string;
  max_client_version: string;
  user_role: string;
  effective_from: string;
  effective_to: string;
  entry_path: string;
  deep_link: string;
  rule_ref: string;
}

export interface PlatformCitation {
  ref_id?: string;
  citation_id: string;
  doc_id: string;
  doc_title: string;
  category: string;
  source_type: string;
  status: string;
  client_platform: string;
  min_client_version: string;
  max_client_version: string;
  user_role: string;
  effective_from: string;
  effective_to: string;
  entry_path: string;
  deep_link: string;
  rule_ref: string;
  quote: string;
  parent_content: string;
  rerank_score: number | null;
  final_score: number;
}

export interface PlatformKBSearchResponse {
  query: string;
  has_sufficient_evidence: boolean;
  top_score: number;
  citations: PlatformCitation[];
  trace: {
    filter_expr: string;
    dense_candidates: number;
    sparse_candidates: number;
    fused_candidates: number;
    superseded_filtered: number;
    timings_ms: Record<string, number>;
  };
  cache_metadata: { hit?: boolean; tier?: string; similarity?: number };
}

export type ExecutionMode =
  | "direct_answer"
  | "direct_tool_use"
  | "single_agent_delegation"
  | "multi_agent_collaboration";

export interface PlanTaskItem {
  task_id: string;
  objective: string;
  assigned_agent: string;
  dependencies?: string[];
  status: string;
  result_summary?: string;
  evidence_ids?: string[];
  skip_reason?: string;
}

export interface ExecutionPlan {
  plan_id: string;
  goal: string;
  revision: number;
  rationale?: string;
  waves?: string[][];
  tasks: PlanTaskItem[];
}

export interface AgentTaskResult {
  task_id: string;
  agent_name: string;
  status: string;
  summary: string;
  findings?: Array<Record<string, unknown>>;
  evidence_ids?: string[];
  limitations?: string[];
  followup_requests?: Array<Record<string, unknown>>;
  error?: string | null;
  latency_ms?: number;
  steps_executed?: number;
  tokens_used?: number;
  tools_used?: string[];
}

export interface UnifiedEvidenceItem {
  evidence_id: string;
  source_type: string;
  source_agent: string;
  source_tool: string;
  source_reference: string;
  content: string;
  time_range?: Record<string, unknown>;
  applicability?: Record<string, unknown>;
  created_at?: string;
}

export interface ExecutionSummary {
  request_id?: string;
  trace_id?: string;
  session_id?: string | null;
  plan_id?: string | null;
  execution_mode?: ExecutionMode;
  agents_invoked?: string[];
  specialist_agents_invoked?: string[];
  tools_called?: string[];
  parallel_batches?: Array<{
    batch_id: string;
    turn: number;
    size: number;
    wall_ms: number;
    sum_worker_ms: number;
    saved_ms: number;
    items: Array<{ tool: string; agent: string; duration_ms: number; is_error: boolean }>;
  }>;
  parallel_execution_used?: boolean;
  failed_tasks?: Array<Record<string, unknown>>;
  replan_count?: number;
  handoff_count?: number;
  retry_count?: number;
  model_calls?: number;
  verification_status?: string;
  evidence_ids_cited?: string[];
  stage_latency_ms?: Record<string, number>;
  stage_tokens?: Record<string, number>;
}

export interface AssistantQueryResult {
  creator_id: string;
  client_platform: string;
  client_version: string;
  user_role: string;
  as_of_date: string;
  question: string;
  intent: string;
  answer_markdown: string;
  citation_ids: string[];
  citations: PlatformCitation[];
  rule_ids: string[];
  entry_paths: string[];
  follow_up_suggestions: string[];
  eligibility_assessments: EligibilityAssessment[];
  charts: ChartSpec[];
  skills_loaded: string[];
  resources_read: string[];
  search_rounds: number;
  hook_blocks: Array<{ tool: string; rule: string; reason: string }>;
  usage: { total_tokens: number; cost_usd: number; input_tokens: number; output_tokens: number };
  latency_ms: number;
  used_fallback: boolean;
  timing?: {
    trace_id?: string;
    model_calls?: number;
    first_model_event_ms?: number | null;
    submitted_ms?: number | null;
    node_timings_ms?: Record<string, number>;
    events?: Array<Record<string, unknown>>;
  };
  verification?: {
    passed?: boolean;
    outcome?: string;
    violations?: Array<{ rule: string; reason: string }>;
  };
  subquestion_coverage?: Array<{
    part: string;
    refs: string[];
    status: string;
    missing_field?: string | null;
  }>;
  thread_id?: string | null;
  data_source?: string;
  data_date_range?: {
    start?: string | null;
    end?: string | null;
    reference_date?: string;
    is_historical_dataset?: boolean;
  };
  data_evidences?: DataEvidenceItem[];
  analysis_plans?: AnalysisPlanItem[];
  hypotheses?: HypothesisItem[];
  analysis_context?: Record<string, unknown>;
  request_id?: string | null;
  execution_mode?: ExecutionMode;
  execution_plan?: ExecutionPlan | null;
  task_results?: AgentTaskResult[];
  evidence_store?: Record<string, UnifiedEvidenceItem>;
  handoff_events?: Array<Record<string, unknown>>;
  execution_summary?: ExecutionSummary;
}

export interface StreamEvent {
  event:
    | "session"
    | "execution_mode"
    | "plan_update"
    | "replan"
    | "agent_start"
    | "agent_end"
    | "handoff"
    | "rag_stage"
    | "analysis_stage"
    | "analysis_plan"
    | "analysis_step"
    | "hypotheses_update"
    | "verification"
    | "tool_start"
    | "tool_end"
    | "hook_block"
    | "chart"
    | "token"
    | "result"
    | "error"
    | "done";
  data: Record<string, unknown>;
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!resp.ok) {
    const txt = await resp.text();
    throw new Error(`HTTP ${resp.status}: ${txt.slice(0, 240)}`);
  }
  return (await resp.json()) as T;
}

export const studioApi = {
  summary: () => fetchJson<PlatformSummary>("/api/platform/summary"),
  dataAgentSummary: () => fetchJson<DataAgentSummary>("/api/data-agent/summary"),
  listUnifiedCreators: (limit = 100) =>
    fetchJson<CreatorListItem[]>(`/api/data-agent/creators?limit=${limit}`),
  listCreators: (limit = 100) =>
    fetchJson<CreatorListItem[]>(`/api/platform/creators?limit=${limit}`),
  getCreator: (creatorId: string) =>
    fetchJson<CreatorProfile>(`/api/platform/creators/${encodeURIComponent(creatorId)}`),
  getCreatorVideos: (creatorId: string, limit = 30) =>
    fetchJson<PlatformVideoListItem[]>(
      `/api/platform/creators/${encodeURIComponent(creatorId)}/videos?limit=${limit}`
    ),
  getEligibility: (creatorId: string, ruleId = "creator_incentive_v2") =>
    fetchJson<EligibilityAssessment>(
      `/api/platform/creators/${encodeURIComponent(creatorId)}/eligibility?rule_id=${encodeURIComponent(ruleId)}`
    ),
  getVideoDiagnosis: (videoId: string, creatorId: string) =>
    fetchJson<VideoDiagnosisPayload>(
      `/api/platform/videos/${encodeURIComponent(videoId)}/diagnosis?creator_id=${encodeURIComponent(creatorId)}`
    ),
  getFollowerTrends: (creatorId: string, days = 30) =>
    fetchJson<FollowerTrendsPayload>(
      `/api/platform/creators/${encodeURIComponent(creatorId)}/follower-trends?days=${days}`
    ),
  getContentInsights: (creatorId: string, days = 90) =>
    fetchJson<ContentInsightsPayload>(
      `/api/platform/creators/${encodeURIComponent(creatorId)}/content-insights?days=${days}`
    ),
  listKBDocs: (category?: string, status?: string) => {
    const params = new URLSearchParams();
    if (category) params.set("category", category);
    if (status) params.set("status", status);
    const qs = params.toString();
    return fetchJson<PlatformKBDoc[]>(`/api/platform/kb/documents${qs ? `?${qs}` : ""}`);
  },
  searchKB: (body: {
    query: string;
    category?: string | null;
    client_platform?: string | null;
    client_version?: string | null;
    user_role?: string | null;
    effective_on?: string | null;
    include_superseded_for_history?: boolean;
    creator_id?: string | null;
    top_k?: number;
  }) =>
    fetchJson<PlatformKBSearchResponse>("/api/platform/kb/search", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  listAssistantSkills: () =>
    fetchJson<Array<{ name: string; description: string; tags: string[]; resources: string[] }>>(
      "/api/assistant/skills"
    ),
  listAgents: () =>
    fetchJson<{
      orchestrator: string;
      supervisor: Record<string, unknown>;
      specialists: Array<Record<string, unknown>>;
    }>("/api/assistant/agents"),
  listTraces: (limit = 20, creatorId?: string) => {
    const qs = new URLSearchParams({ limit: String(limit) });
    if (creatorId) qs.set("creator_id", creatorId);
    return fetchJson<Array<Record<string, unknown>>>(`/api/assistant/traces?${qs.toString()}`);
  },
  async streamAsk(
    body: { creator_id: string; question: string; session_id?: string },
    onEvent: (ev: StreamEvent) => void,
    signal?: AbortSignal
  ): Promise<void> {
    const resp = await fetch("/api/assistant/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
    if (!resp.ok || !resp.body) {
      throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    const flushBlock = (block: string) => {
      if (!block.trim()) return;
      let evName = "message";
      const dataLines: string[] = [];
      for (const line of block.split(/\r?\n/)) {
        if (line.startsWith("event:")) evName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
      }
      if (!dataLines.length) return;
      try {
        const parsed = JSON.parse(dataLines.join("\n")) as Record<string, unknown>;
        onEvent({ event: evName as StreamEvent["event"], data: parsed });
      } catch {
        // Ignore malformed partial frame
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() ?? "";
      for (const p of parts) flushBlock(p);
    }
    if (buffer.trim()) flushBlock(buffer);
  },
};
