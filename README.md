# CreatorOps · 创作者运营助手

CreatorOps 基于 LangGraph，让视频创作者用自然语言查数据、问规则、做复盘。简单问题可直接调用工具，复杂问题由知识和数据两个智能体协作回答。

- **规则问答**　对比不同版本的激励政策，结合模拟账号计算达标缺口，并标注规则出处。
- **数据分析**　基于 KuaiRec 历史数据，对比播放量和涨粉效率，定位影响整体表现的视频。
- **运营复盘**　结合账号表现、历史优质视频和平台规则，给出下一步创作建议。

## 快速启动

在仓库根目录打开 PowerShell，使用 Python 3.12 和 Node.js 24。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch -e ./backend
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

在 `.env` 中填写 `DEEPSEEK_API_KEY`，再初始化模拟账号和知识库，启动后端。此模式无需 Milvus。

```powershell
creator-ops-seed-platform
creator-ops-seed-platform-kb --no-vector
creator-ops-api
```

另开终端运行 `npm --prefix frontend ci` 和 `npm --prefix frontend run dev`，打开 [本地助手](http://127.0.0.1:5173)，选择模拟账号体验。

如需分析 KuaiRec 数据，在启动后端前依次运行 `creator-ops-kuairec-download` 和 `creator-ops-kuairec-etl`。

## 评测

编排评测集共 200 题。使用其中 160 道开发题对比 8 种策略，记录任务通过率、Token 消耗和端到端耗时，另留 40 题独立测试。

[系统架构](docs/langgraph_architecture.md) · [指标定义](docs/data_dictionary_and_metrics.md) · [评测题集](backend/evals/orchestration_v2/dataset) · [逐题结果](backend/evals/results/orchestration_v2/dev/ABCDEFGH/repeat_01/cases.csv) · [CI 测试](.github/workflows/ci.yml)
