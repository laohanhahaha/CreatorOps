import { useEffect, useState } from "react";
import { api, type HealthPayload, type SkillItem } from "../api/client";

export function AgentWorkbench({ health }: { health: HealthPayload | null }) {
  const [skills, setSkills] = useState<SkillItem[]>([]);

  useEffect(() => {
    void api.listSkills().then(setSkills).catch(() => setSkills([]));
  }, []);

  return (
    <div className="stack">
      <section className="card">
        <h2>LangGraph 渐进式 Skills 目录（L1 目录 + 按需 L2/L3 加载）</h2>
        <p className="muted">
          运行时仅将以下 4 个核心 Skill 的精简元数据注入系统提示保持 Prompt Cache，触发任务时由 LangGraph Agent 动态加载正文与 L3 规范文件。
        </p>
        <div className="grid">
          {skills.map((s) => (
            <div key={s.name} className="metric">
              <div className="metric-value mono">{s.name}</div>
              <div className="muted-sm" style={{ marginTop: 6 }}>
                {s.description}
              </div>
              <div className="metric-sub" style={{ marginTop: 8 }}>
                L3 资源: {s.resources.join(", ") || "无"}
              </div>
            </div>
          ))}
        </div>
      </section>

      <section className="card">
        <h3>LangGraph 确定性安全与引用门控（comment_verify_draft）</h3>
        <div className="grid">
          <div className="metric">
            <div className="metric-label">检索重试熔断</div>
            <div className="metric-value">max_search_rounds = 2</div>
            <div className="metric-sub">防止无限反思循环与 Token 失控</div>
          </div>
          <div className="metric">
            <div className="metric-label">商业与退款红线</div>
            <div className="metric-value">commercial_red_line</div>
            <div className="metric-sub">退款/授权/发票/商单强制 escalate_human</div>
          </div>
          <div className="metric">
            <div className="metric-label">引用 ID 真实性校验</div>
            <div className="metric-value">fabricated_citation_id</div>
            <div className="metric-sub">拦截任何非本轮 rag_search 返回的引用 ID</div>
          </div>
          <div className="metric">
            <div className="metric-label">时间戳幻觉拦截</div>
            <div className="metric-value">ungrounded_timestamp</div>
            <div className="metric-sub">拦截草稿中未出现在引用原文里的虚假时间戳</div>
          </div>
        </div>
      </section>

      {health && (
        <section className="card">
          <h3>运行环境诊断</h3>
          <pre className="code-block">{JSON.stringify(health, null, 2)}</pre>
        </section>
      )}
    </div>
  );
}
