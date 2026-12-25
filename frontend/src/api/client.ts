export interface HealthPayload {
  status: string;
  version: string;
  sqlite: { ok: boolean; path: string };
  milvus: { ok: boolean; uri: string; detail: string };
  gpu: {
    torch_version: string | null;
    cuda_available: boolean;
    device_name?: string | null;
    error?: string;
  };
  orchestrator: {
    framework: string;
    version?: string;
    available: boolean;
    error?: string;
  };
  llm: {
    available: boolean;
    model?: string;
    provider?: string;
    base_url?: string | null;
    deepseek_key_configured?: boolean;
    error?: string;
  };
  models: {
    embedding: string;
    reranker: string;
    embedding_dim: number;
  };
}

export interface VideoItem {
  video_id: string;
  title: string;
  series: string;
  published_at: string;
  software_name: string;
  software_version: string;
  summary: string;
}

export interface DocumentItem {
  doc_id: string;
  video_id: string;
  source_type: string;
  title: string;
  status: "current" | "superseded" | "archived";
  supersedes_doc_id: string | null;
  authority_weight: number;
  software_version: string;
  updated_at: string;
  parent_count: number;
  child_count: number;
}

export interface CitationItem {
  ref_id?: string;
  citation_id?: string;
  child_id: string;
  parent_id: string;
  doc_id: string;
  video_id: string;
  video_title: string;
  source_type: string;
  location_label: string;
  quote: string;
  parent_content: string;
  dense_rank: number | null;
  bm25_rank: number | null;
  rrf_score: number;
  rerank_score: number | null;
  final_score: number;
  governance_notes?: string[];
}

export interface RetrievalTrace {
  original_query: string;
  executed_queries: string[];
  filter_expr: string;
  dense_candidates: number;
  sparse_candidates: number;
  fused_candidates: number;
  reranked_candidates: number;
  returned_citations: number;
  dropped_low_confidence: number;
  superseded_filtered: number;
  timings_ms: Record<string, number>;
  candidate_debug: Array<Record<string, unknown>>;
}

export interface RAGSearchResponse {
  query: string;
  has_sufficient_evidence: boolean;
  top_score: number;
  context_text: string;
  citations: CitationItem[];
  trace: RetrievalTrace;
}

export interface TokenUsage {
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens: number;
  total_tokens: number;
  cost_usd: number;
}

export interface AgentTriageResponse {
  comment_id: string;
  video_id: string | null;
  comment: string;
  action: "reply_with_citation" | "ask_clarification" | "check_resource" | "escalate_human" | "knowledge_gap";
  draft_text: string;
  intent: string;
  reasoning: string;
  draft_id: string | null;
  citation_ids: string[];
  citations: CitationItem[];
  logged_gaps: Array<Record<string, unknown>>;
  skills_loaded: string[];
  resources_read: string[];
  search_rounds: number;
  hook_blocks: Array<{ tool: string; rule: string; reason: string }>;
  retrieval_traces: Array<Record<string, unknown>>;
  usage: TokenUsage;
  latency_ms: number;
  used_fallback: boolean;
}

export interface ReviewDraftItem {
  draft_id: string;
  comment_id: string;
  video_id: string;
  comment_text: string | null;
  action: string;
  draft_text: string;
  citations: CitationItem[];
  retrieval_traces: Array<Record<string, unknown>>;
  review_status: "pending" | "approved" | "edited_approved" | "rejected";
  final_text: string | null;
  promoted_doc_id: string | null;
  created_at: string;
  updated_at: string;
}

export interface ReviewDecisionResponse {
  draft_id: string;
  review_status: string;
  final_text: string | null;
  promoted_doc_id: string | null;
  superseded_doc_id: string | null;
  resolved_gap_count: number;
  kb_version: number;
}

export interface GapItem {
  gap_id: string;
  video_id: string;
  comment_id: string | null;
  question: string;
  category: string;
  status: "open" | "resolved" | "ignored";
  created_at: string;
}

export interface SkillItem {
  name: string;
  description: string;
  tags: string[];
  resources: string[];
}

export interface AnalyticsSummary {
  knowledge: {
    videos: number;
    current_docs: number;
    superseded_docs: number;
    archived_docs: number;
    parent_chunks: number;
    active_child_chunks: number;
    video_versions: Array<{
      video_id: string;
      title: string;
      software_name: string;
      software_version: string;
      kb_version: number;
      current_docs: number;
      superseded_docs: number;
    }>;
  };
  reviews: {
    total: number;
    pending: number;
    approved: number;
    edited_approved: number;
    rejected: number;
    promoted_to_kb: number;
    adoption_rate: number | null;
    by_action: Record<string, number>;
  };
  pin_candidates: Array<{
    video_id: string;
    doc_id: string;
    location_label: string;
    quote: string;
    count: number;
    sample_questions: string[];
    has_resource_alert: boolean;
  }>;
  gaps: {
    open_count: number;
    total_count: number;
    by_category: Record<string, GapItem[]>;
  };
}

export interface TopicReportResponse {
  generated_by: string;
  markdown_report: string;
  open_gap_count: number;
  existing_video_count: number;
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(`HTTP ${resp.status}: ${text.slice(0, 240)}`);
  }
  return (await resp.json()) as T;
}

export const api = {
  health: () => requestJson<HealthPayload>("/api/health"),
  listVideos: () => requestJson<VideoItem[]>("/api/videos"),
  listDocuments: (videoId?: string) =>
    requestJson<DocumentItem[]>(
      videoId ? `/api/documents?video_id=${encodeURIComponent(videoId)}` : "/api/documents"
    ),
  seedDemo: () =>
    requestJson<{
      videos_seeded: number;
      documents_indexed: number;
      documents_skipped: number;
      total_parents: number;
      total_children: number;
    }>("/api/demo/seed", { method: "POST" }),
  publishErrata: (body: {
    video_id: string;
    title: string;
    content: string;
    supersedes_doc_id?: string | null;
    software_version?: string;
  }) =>
    requestJson<{
      doc_id: string;
      video_id: string;
      superseded_doc_id: string | null;
      child_count: number;
      kb_version: number;
    }>("/api/errata", { method: "POST", body: JSON.stringify(body) }),
  ingestDocument: (body: {
    doc_id: string;
    video_id: string;
    source_type: string;
    title: string;
    content: string;
    supersedes_doc_id?: string | null;
    software_version?: string;
  }) => requestJson<Record<string, unknown>>("/api/documents", { method: "POST", body: JSON.stringify(body) }),
  ragSearch: (body: {
    query: string;
    video_id?: string | null;
    enable_dense?: boolean;
    enable_sparse?: boolean;
    enable_rerank?: boolean;
    enable_governance?: boolean;
    top_k?: number;
  }) => requestJson<RAGSearchResponse>("/api/rag/search", { method: "POST", body: JSON.stringify(body) }),
  agentTriage: (body: { comment: string; video_id?: string | null; persist?: boolean }) =>
    requestJson<AgentTriageResponse>("/api/agent/triage", { method: "POST", body: JSON.stringify(body) }),
  listReviews: () => requestJson<ReviewDraftItem[]>("/api/reviews"),
  decideReview: (
    draftId: string,
    body: {
      decision: "approve" | "edit_approve" | "reject";
      final_text?: string;
      promote_to_kb?: boolean;
      supersedes_doc_id?: string | null;
    }
  ) =>
    requestJson<ReviewDecisionResponse>(`/api/reviews/${encodeURIComponent(draftId)}/decision`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  listGaps: () => requestJson<GapItem[]>("/api/gaps"),
  updateGapStatus: (gapId: string, status: "open" | "resolved" | "ignored") =>
    requestJson<{ ok: boolean }>(`/api/gaps/${encodeURIComponent(gapId)}/status`, {
      method: "POST",
      body: JSON.stringify({ status }),
    }),
  listSkills: () => requestJson<SkillItem[]>("/api/skills"),
  analyticsSummary: () => requestJson<AnalyticsSummary>("/api/analytics/summary"),
  topicReport: (useLlm: boolean) =>
    requestJson<TopicReportResponse>("/api/analytics/topic-report", {
      method: "POST",
      body: JSON.stringify({ use_llm: useLlm }),
    }),
};
