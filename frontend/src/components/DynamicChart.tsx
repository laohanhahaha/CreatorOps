import { useEffect, useRef } from "react";
import * as echarts from "echarts";
import type { ChartSpec } from "../api/studio";

const PALETTE = ["#58a6ff", "#3fb950", "#f0883e", "#bc8cff", "#ff7b72", "#39c5cf"];

function sourceLabel(src?: string): string {
  if (src === "kuairec_real") return "KuaiRec真实样本";
  if (src === "kuairec_derived") return "KuaiRec衍生指标";
  if (src === "user_hypothetical") return "假设情景测算";
  if (src === "platform_simulated") return "平台模拟数据";
  return src ?? "";
}

function buildOption(spec: ChartSpec): echarts.EChartsOption {
  const baseText = { color: "#c9d1d9" };
  const axisLine = { lineStyle: { color: "#30363d" } };
  const splitLine = { lineStyle: { color: "#21262d" } };

  if (spec.type === "funnel" && spec.stages) {
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "item",
        backgroundColor: "#161b22",
        borderColor: "#30363d",
        textStyle: baseText,
        formatter: (params: unknown) => {
          const p = params as { name: string; value: number; dataIndex: number };
          const st = spec.stages?.[p.dataIndex];
          const conv = st ? ` (较上一步 ${(st.conversion_from_prev * 100).toFixed(2)}%)` : "";
          return `${p.name}: <b>${Number(p.value).toLocaleString()}</b>${conv}`;
        },
      },
      color: PALETTE,
      series: [
        {
          name: spec.title,
          type: "funnel",
          left: "8%",
          right: "8%",
          top: 12,
          bottom: 12,
          sort: "none",
          gap: 3,
          label: {
            show: true,
            position: "inside",
            color: "#e6edf3",
            fontSize: 12,
            formatter: (params: unknown) => {
              const p = params as { name: string; value: number };
              return `${p.name} ${Number(p.value).toLocaleString()}`;
            },
          },
          itemStyle: { borderColor: "#0d1117", borderWidth: 1 },
          data: spec.stages.map((s) => ({ name: s.label, value: s.value })),
        },
      ],
    };
  }

  if (spec.type === "pie" && spec.items) {
    return {
      backgroundColor: "transparent",
      color: PALETTE,
      tooltip: {
        trigger: "item",
        backgroundColor: "#161b22",
        borderColor: "#30363d",
        textStyle: baseText,
        formatter: "{b}: <b>{c}</b> ({d}%)",
      },
      legend: {
        type: "scroll",
        bottom: 0,
        textStyle: { color: "#8b949e", fontSize: 11 },
      },
      series: [
        {
          name: spec.title,
          type: "pie",
          radius: ["40%", "68%"],
          center: ["50%", "44%"],
          itemStyle: { borderColor: "#0d1117", borderWidth: 2 },
          label: { color: "#c9d1d9", fontSize: 11, formatter: "{b} {d}%" },
          data: spec.items.map((it) => ({ name: it.name, value: it.value })),
        },
      ],
    };
  }

  if (spec.type === "scatter" && spec.points) {
    return {
      backgroundColor: "transparent",
      color: PALETTE,
      tooltip: {
        trigger: "item",
        backgroundColor: "#161b22",
        borderColor: "#30363d",
        textStyle: baseText,
        formatter: (params: unknown) => {
          const p = params as { name: string; value: [number, number]; dataIndex: number };
          const pt = spec.points?.[p.dataIndex];
          const grp = pt?.group ? ` (${pt.group})` : "";
          return `<b>${p.name}</b>${grp}<br/>${spec.x_label ?? "X"}: ${p.value[0]}${spec.x_unit ?? ""}<br/>${spec.y_label ?? "Y"}: ${p.value[1]}${spec.y_unit ?? ""}`;
        },
      },
      grid: { top: 24, right: 20, bottom: 38, left: 56 },
      xAxis: {
        type: "value",
        name: spec.x_label ? `${spec.x_label}${spec.x_unit ? `(${spec.x_unit})` : ""}` : undefined,
        nameLocation: "middle",
        nameGap: 22,
        nameTextStyle: { color: "#8b949e", fontSize: 11 },
        axisLine,
        splitLine,
        axisLabel: { color: "#8b949e", fontSize: 11 },
      },
      yAxis: {
        type: "value",
        name: spec.y_label ? `${spec.y_label}${spec.y_unit ? `(${spec.y_unit})` : ""}` : undefined,
        nameTextStyle: { color: "#8b949e", fontSize: 11 },
        axisLine,
        splitLine,
        axisLabel: { color: "#8b949e", fontSize: 11 },
      },
      series: [
        {
          type: "scatter",
          symbolSize: 10,
          data: spec.points.map((pt) => ({
            name: pt.label,
            value: [pt.x, pt.y],
          })),
        },
      ],
    };
  }

  if (spec.type === "waterfall" && spec.steps) {
    const labels = spec.steps.map((s) => s.label);
    const bases: number[] = [];
    const values: Array<{ value: number; itemStyle: { color: string } }> = [];
    let running = 0;
    for (const st of spec.steps) {
      if (st.kind === "start") {
        bases.push(0);
        values.push({ value: st.value, itemStyle: { color: "#58a6ff" } });
        running = st.value;
      } else if (st.kind === "end") {
        bases.push(0);
        values.push({ value: st.value, itemStyle: { color: "#bc8cff" } });
        running = st.value;
      } else {
        const next = running + st.value;
        const base = st.value >= 0 ? running : next;
        bases.push(Number(base.toFixed(4)));
        values.push({
          value: Number(Math.abs(st.value).toFixed(4)),
          itemStyle: { color: st.value >= 0 ? "#3fb950" : "#ff7b72" },
        });
        running = next;
      }
    }
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
        backgroundColor: "#161b22",
        borderColor: "#30363d",
        textStyle: baseText,
        formatter: (params: unknown) => {
          const arr = params as Array<{ dataIndex: number }>;
          const idx = arr[0]?.dataIndex ?? 0;
          const st = spec.steps?.[idx];
          if (!st) return "";
          const sign = st.kind === "delta" && st.value > 0 ? "+" : "";
          return `${st.label}: <b>${sign}${st.value.toLocaleString()}</b> ${spec.unit ?? ""}`;
        },
      },
      grid: { top: 24, right: 18, bottom: 34, left: 60 },
      xAxis: {
        type: "category",
        data: labels,
        axisLine,
        axisLabel: { color: "#8b949e", fontSize: 11, interval: 0, rotate: labels.length > 5 ? 16 : 0 },
      },
      yAxis: {
        type: "value",
        name: spec.unit ?? undefined,
        nameTextStyle: { color: "#8b949e", fontSize: 11 },
        axisLine,
        splitLine,
        axisLabel: { color: "#8b949e", fontSize: 11 },
      },
      series: [
        {
          name: "base",
          type: "bar",
          stack: "wf",
          silent: true,
          itemStyle: { borderColor: "transparent", color: "transparent" },
          data: bases,
        },
        {
          name: spec.title,
          type: "bar",
          stack: "wf",
          barMaxWidth: 34,
          label: {
            show: true,
            position: "top",
            color: "#c9d1d9",
            fontSize: 10,
            formatter: (params: unknown) => {
              const p = params as { dataIndex: number };
              const st = spec.steps?.[p.dataIndex];
              if (!st) return "";
              const sign = st.kind === "delta" && st.value > 0 ? "+" : "";
              return `${sign}${st.value}`;
            },
          },
          data: values,
        },
      ],
    };
  }

  if (spec.type === "horizontal_bar") {
    const labels = [...(spec.x_axis ?? [])].reverse();
    return {
      backgroundColor: "transparent",
      color: PALETTE,
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
        backgroundColor: "#161b22",
        borderColor: "#30363d",
        textStyle: baseText,
      },
      grid: { top: 24, right: 24, bottom: 24, left: 115 },
      xAxis: {
        type: "value",
        name: spec.unit ?? undefined,
        axisLine,
        splitLine,
        axisLabel: { color: "#8b949e", fontSize: 11 },
      },
      yAxis: {
        type: "category",
        data: labels,
        axisLine,
        axisLabel: { color: "#c9d1d9", fontSize: 11 },
      },
      series: (spec.series ?? []).map((s) => ({
        name: s.name,
        type: "bar",
        barMaxWidth: 20,
        data: [...s.data].reverse(),
      })),
    };
  }

  const isLine = spec.type === "line" || spec.type === "multi_metric";
  const hasSecondary = Boolean(spec.secondary_unit) || (spec.series ?? []).some((s) => s.yAxisIndex === 1);
  return {
    backgroundColor: "transparent",
    color: PALETTE,
    tooltip: {
      trigger: "axis",
      backgroundColor: "#161b22",
      borderColor: "#30363d",
      textStyle: baseText,
    },
    legend: {
      top: 0,
      textStyle: { color: "#8b949e", fontSize: 11 },
    },
    grid: { top: 34, right: hasSecondary ? 52 : 18, bottom: 28, left: 56 },
    xAxis: {
      type: "category",
      data: spec.x_axis ?? [],
      axisLine,
      axisLabel: { color: "#8b949e", fontSize: 11 },
    },
    yAxis: hasSecondary
      ? [
          {
            type: "value",
            name: spec.unit ?? undefined,
            nameTextStyle: { color: "#8b949e", fontSize: 10 },
            axisLine,
            splitLine,
            axisLabel: { color: "#8b949e", fontSize: 11 },
          },
          {
            type: "value",
            name: spec.secondary_unit ?? undefined,
            nameTextStyle: { color: "#8b949e", fontSize: 10 },
            axisLine,
            splitLine: { show: false },
            axisLabel: { color: "#8b949e", fontSize: 11 },
          },
        ]
      : {
          type: "value",
          name: spec.unit ?? undefined,
          nameTextStyle: { color: "#8b949e", fontSize: 10 },
          axisLine,
          splitLine,
          axisLabel: { color: "#8b949e", fontSize: 11 },
        },
    series: (spec.series ?? []).map((s, idx) => ({
      name: s.name,
      type: isLine ? "line" : "bar",
      yAxisIndex: hasSecondary ? (s.yAxisIndex ?? 0) : 0,
      smooth: isLine,
      symbolSize: 5,
      barMaxWidth: 28,
      lineStyle: isLine
        ? {
            width: 2,
            type: s.dashed || (idx === 1 && spec.title.includes("留存")) ? "dashed" : "solid",
          }
        : undefined,
      areaStyle: isLine && idx === 0 && spec.title.includes("留存") ? { opacity: 0.12 } : undefined,
      data: s.data,
    })),
  };
}

function ChartFooter({ spec }: { spec: ChartSpec }) {
  const parts: string[] = [];
  if (spec.data_source) parts.push(`来源: ${sourceLabel(spec.data_source)}`);
  if (spec.time_range?.start_date && spec.time_range?.end_date) {
    parts.push(`区间: ${spec.time_range.start_date} ~ ${spec.time_range.end_date}`);
  }
  if (spec.sample_info) parts.push(spec.sample_info);
  if (spec.unit) parts.push(`单位: ${spec.unit}`);
  if (spec.evidence_id) parts.push(`证据: [${spec.evidence_id}]`);
  if (parts.length === 0) return null;
  return <div className="chart-meta-footer">{parts.join(" · ")}</div>;
}

export function DynamicChart({ spec, height = 240 }: { spec: ChartSpec; height?: number }) {
  const ref = useRef<HTMLDivElement | null>(null);
  const isDomOnly = spec.type === "kpi_cards" || spec.type === "table";

  useEffect(() => {
    if (isDomOnly) return;
    const el = ref.current;
    if (!el) return;
    const instance = echarts.init(el);
    instance.setOption(buildOption(spec));
    const ro = new ResizeObserver(() => instance.resize());
    ro.observe(el);
    return () => {
      ro.disconnect();
      instance.dispose();
    };
  }, [spec, isDomOnly]);

  if (spec.type === "kpi_cards" && spec.cards) {
    return (
      <div className="chart-card chart-card-wide">
        <div className="chart-title">{spec.title}</div>
        <div className="kpi-grid">
          {spec.cards.map((card, i) => (
            <div key={`${card.label}-${i}`} className="kpi-tile">
              <div className="kpi-label">{card.label}</div>
              <div className="kpi-value">{card.formatted}</div>
              {card.delta_text && (
                <div
                  className={`kpi-delta ${
                    card.delta_text.startsWith("+")
                      ? "ok-txt"
                      : card.delta_text.startsWith("-")
                        ? "err-txt"
                        : "muted-txt"
                  }`}
                >
                  {card.delta_text}
                </div>
              )}
            </div>
          ))}
        </div>
        <ChartFooter spec={spec} />
      </div>
    );
  }

  if (spec.type === "table" && spec.columns && spec.rows) {
    return (
      <div className="chart-card chart-card-wide">
        <div className="chart-title">{spec.title}</div>
        <div className="data-table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                {spec.columns.map((c) => (
                  <th key={c.key}>{c.label}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {spec.rows.map((row, idx) => (
                <tr key={idx}>
                  {spec.columns!.map((c) => (
                    <td key={c.key}>{String(row[c.key] ?? "-")}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <ChartFooter spec={spec} />
      </div>
    );
  }

  return (
    <div className="chart-card">
      <div className="chart-title">{spec.title}</div>
      <div ref={ref} style={{ width: "100%", height }} />
      <ChartFooter spec={spec} />
    </div>
  );
}
