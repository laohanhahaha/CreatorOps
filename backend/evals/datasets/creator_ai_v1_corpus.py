"""Creator AI Tutorial v1 corpus: 6 realistic videos with SRT subtitles, errata, resources, Q&As, and notes."""

from __future__ import annotations

from creator_ops.rag.types import DocumentInput, VideoMeta

VIDEOS: tuple[VideoMeta, ...] = (
    VideoMeta(
        video_id="ep01",
        title="第 1 期：vLLM 0.8 本地部署 Qwen2.5-7B 显存优化实战",
        series="本地大模型工程实战",
        published_at="2026-09-01",
        software_name="vLLM",
        software_version="0.8",
        summary="在 Windows WSL2 上用 vLLM 0.8 部署 Qwen2.5-7B-Instruct，涵盖 8GB 显存 OOM 排查、AWQ 量化、OpenAI 兼容接口与鉴权。",
    ),
    VideoMeta(
        video_id="ep02",
        title="第 2 期：Ollama 0.6 极速部署与 Modelfile 深度调优",
        series="本地大模型工程实战",
        published_at="2026-09-12",
        software_name="Ollama",
        software_version="0.6",
        summary="零 WSL 门槛的 Ollama 0.6 本地部署方案，涵盖 Q4_K_M 量化、11434 局域网开放、Flash Attention 与 KV Cache 量化。",
    ),
    VideoMeta(
        video_id="ep03",
        title="第 3 期：Milvus 2.5 单容器部署与 Hybrid RAG 原理实操",
        series="企业级 RAG 实战",
        published_at="2026-09-25",
        software_name="Milvus",
        software_version="2.5",
        summary="Windows Docker Desktop 单容器运行 Milvus Standalone（内置 etcd + local storage），配置 .wslconfig 防 OOM 与 RRF 混合检索。",
    ),
    VideoMeta(
        video_id="ep04",
        title="第 4 期：RTX 5080 本地跑 Qwen3-Embedding 与 Qwen3-Reranker 避坑指南",
        series="企业级 RAG 实战",
        published_at="2026-10-08",
        software_name="PyTorch",
        software_version="2.11+cu128",
        summary="Blackwell sm_120 架构安装 PyTorch cu128，手写 Qwen3-Embedding-0.6B last_token_pool 与 Qwen3-Reranker-0.6B yes/no logits 精排。",
    ),
    VideoMeta(
        video_id="ep05",
        title="第 5 期：基于 Stratum SDK 搭建垂直业务 Agent 与渐进式 Skills",
        series="Agent 工程实战",
        published_at="2026-10-20",
        software_name="Stratum",
        software_version="0.1",
        summary="使用 AgentProfile、SkillsPlugin 三层按需加载、Three-Zone Prompt Cache 纪律、HookPipeline 安全审批门控与 WorkflowPlugin。",
    ),
    VideoMeta(
        video_id="ep06",
        title="第 6 期：FastAPI + React TypeScript 全栈 RAG 工作台与 SSE 流式输出",
        series="Agent 工程实战",
        published_at="2026-11-02",
        software_name="FastAPI / Vite",
        software_version="FastAPI 0.115 + React 19",
        summary="前后端联调、Vite /api 代理、Uvicorn 单 Worker 保护 GPU 显存、SQLite WAL 防锁库与 SSE 流式状态展示。",
    ),
)

_EP01_SRT = """1
00:00:18,000 --> 00:00:38,000
欢迎来到本地大模型工程实战第 1 期，今天我们用 vLLM 0.8 在 Windows WSL2 Ubuntu 22.04 里部署 Qwen2.5-7B-Instruct。

2
00:02:10,000 --> 00:02:32,000
安装完成后，用 vllm serve 命令启动 OpenAI 兼容服务，默认监听端口是 8000，测试地址是 http://127.0.0.1:8000/v1/chat/completions。

3
00:04:05,000 --> 00:04:28,000
如果你想给接口加鉴权，不要暴露裸接口，启动时加上 --api-key sk-my-secret，客户端请求头带 Authorization Bearer 即可。

4
00:08:14,000 --> 00:08:36,000
很多同学用 RTX 4060 8GB 跑 7B 模型会直接遇到 CUDA_ERROR_OUT_OF_MEMORY 爆显存，第一件事是把 --gpu-memory-utilization 降到 0.85，不要用默认的 0.90。

5
00:08:37,000 --> 00:08:58,000
第二件事是必须改用 AWQ 4bit 量化权重，并加上 --max-model-len 4096 和 --enforce-eager 关闭 CUDA Graph 额外显存预留，实测显存可以压到 6.4 GB。

6
00:11:20,000 --> 00:11:42,000
顺便说一下，在 vLLM 0.8 里如果要开启工具调用 Tool Calling，必须显式传 --enable-auto-tool-choice 和 --tool-call-parser hermes，否则 Agent 调用工具会报 400。

7
00:14:05,000 --> 00:14:26,000
如果多卡服务器要做张量并行，传 --tensor-parallel-size 2 即可，但消费级单卡切记保持默认 1，不要乱加这个参数。
"""

_EP02_SRT = """1
00:00:22,000 --> 00:00:44,000
第 2 期来看 Ollama 0.6 的极速部署方案，完全不需要装 WSL2，Windows 原生安装器点下一步就能跑起本地大模型。

2
00:02:45,000 --> 00:03:08,000
下载模型直接执行 ollama run qwen2.5:7b，Ollama 默认拉取的是 GGUF 格式的 Q4_K_M 量化版本，大约占 4.7 GB 磁盘和 5.5 GB 显存。

3
00:04:12,000 --> 00:04:35,000
Ollama 本地 HTTP API 的默认端口是 11434，接口兼容 OpenAI 路径在 http://127.0.0.1:11434/v1，注意不要和 vLLM 的 8000 端口搞混。

4
00:06:30,000 --> 00:06:54,000
如果你想让局域网里的另一台电脑或手机连上你本机的 Ollama，必须在系统环境变量里设置 OLLAMA_HOST=0.0.0.0 并重启 Ollama 托盘程序。

5
00:09:18,000 --> 00:09:42,000
很多同学问长文档为什么会截断，因为 Ollama 默认上下文只有 2048，在自定义 Modelfile 里写 PARAMETER num_ctx 8192 再 ollama create 就能扩到 8192。

6
00:12:05,000 --> 00:12:30,000
扩完 8192 上下文后显存不够怎么办？打开这两个环境变量：OLLAMA_FLASH_ATTENTION=1 和 OLLAMA_KV_CACHE_TYPE=q8_0，可以把 KV 缓存显存砍掉将近一半。

7
00:15:10,000 --> 00:15:32,000
想把模型文件从 C 盘迁到 D 盘，只需要新增环境变量 OLLAMA_MODELS=D:\\ollama_models，然后把旧 blobs 目录挪过去重启即可。
"""

_EP03_SRT = """1
00:00:25,000 --> 00:00:48,000
第 3 期我们用 Docker Desktop 在 Windows 上搭 Milvus 2.5 Standalone，重点是给 16GB 内存笔记本做极致瘦身。

2
00:03:15,000 --> 00:03:40,000
标准版 Compose 会同时起 etcd、MinIO 和 Milvus 三个容器太吃内存了。单容器瘦身只需要配两个环境变量：ETCD_USE_EMBED=true 和 COMMON_STORAGETYPE=local。

3
00:05:40,000 --> 00:06:04,000
Milvus 启动后对外暴露两个端口：19530 是 PyMilvus 客户端连接的 gRPC 业务端口，9091 是 HTTP 健康检查端口，访问 /healthz 返回 OK 就代表就绪。

4
00:08:20,000 --> 00:08:45,000
如果容器启动几分钟后突然退出并显示 Exit Code 137，基本是 WSL2 内存超限被 OOM Killer 干掉了，在用户目录建 .wslconfig 设置 memory=6GB 并给容器加 3072M 内存上限。

5
00:11:10,000 --> 00:11:36,000
索引怎么选？十万条以内小规模知识库优先用 FLAT 索引配 COSINE 度量，100% 精确召回而且内存占用最低；上百万条再换 IVF_FLAT 或 HNSW。

6
00:14:30,000 --> 00:14:55,000
为什么 Hybrid Search 必须用 RRF 而不是把向量分和 BM25 分直接相加？因为两者的分数尺度完全不可比，RRF 只看各自排名，平滑常数 k 通常取 60。

7
00:17:05,000 --> 00:17:28,000
做完 upsert 立刻搜索查不到新数据，是因为 Milvus 默认一致级别是 Bounded 有延迟，建集合时设 consistency_level="Strong" 就能保证读写强一致。
"""

_EP04_SRT = """1
00:00:20,000 --> 00:00:42,000
第 4 期专门解决 RTX 50 系列 Blackwell 显卡本地跑 Qwen3-Embedding-0.6B 和 Qwen3-Reranker-0.6B 的所有坑。

2
00:02:50,000 --> 00:03:15,000
RTX 5080 是 sm_120 架构，如果装了旧版 cu121 或 cu124 的 PyTorch，一跑推理就会报 CUDA error: no kernel image is available for execution on the device。

3
00:03:16,000 --> 00:03:40,000
正确做法是强制安装 CUDA 12.8 版本，例如 pip install torch==2.11.0+cu128，注意不要混用普通 PyPI extra-index-url 否则容易被高版本号的 CPU 包覆盖。

4
00:06:45,000 --> 00:07:10,000
调用 Qwen3-Embedding-0.6B 有两个必踩细节：Tokenizer 必须设 padding_side="left"，池化必须用 last_token_pool 再做 L2 归一化，默认向量维度是 1024。

5
00:07:12,000 --> 00:07:36,000
另外查询文本 Query 要拼上 Instruct 前缀，但入库的文档 Passage 直接原样编码，不要加 Instruct 前缀，否则语义空间会偏移。

6
00:10:25,000 --> 00:10:50,000
Qwen3-Reranker-0.6B 本质上是因果语言模型，把指令、Query、Document 拼进对话模板后，取最后一个 token 位置上 yes 和 no 的 logits 做 softmax 概率打分。

7
00:13:10,000 --> 00:13:32,000
国内下载 HuggingFace 权重慢的话，在环境变量里配置 HF_ENDPOINT=https://hf-mirror.com 即可高速拉取，两个 0.6B 模型 bfloat16 共占约 2.5 GB 显存。
"""

_EP05_SRT = """1
00:00:15,000 --> 00:00:38,000
第 5 期演示如何把 Stratum 当作独立 Python SDK 复用，在不改 Stratum 源码的前提下搭一个垂直业务 Agent。

2
00:03:05,000 --> 00:03:30,000
核心入口是声明一个 AgentProfile，把系统提示词和业务 CapabilityPlugin 组合起来，再传给 assemble_agent() 就能拿到完整的 AgentSession。

3
00:06:12,000 --> 00:06:38,000
Stratum 的 SkillsPlugin 遵循三层渐进式加载：L1 只把名称和简介冻结在 Zone B 半静态前缀里不破坏 Prompt Cache，L2 按需调 skill_load，L3 调 skill_read_resource 读规范文件。

4
00:09:40,000 --> 00:10:05,000
为什么我建议 v1 业务只写 3 到 4 个核心 Skill 而不是拆成 9 个？因为过多近似 Skill 会导致路由漂移，把细节放进 references/ 作为 L3 资源效果更稳。

5
00:12:30,000 --> 00:12:56,000
怎么防止 Agent 擅自自动发评论或越权承诺退款？在 HookPipeline 的 before_tool 阶段挂审批门控 Hook，把高风险写操作拦截下来转人工审核。

6
00:15:18,000 --> 00:15:42,000
对接云端 DeepSeek 模型非常省事，Stratum 的 MODEL_CATALOG 已经内置了 deepseek/deepseek-chat 和 deepseek/deepseek-reasoner，配置环境变量 DEEPSEEK_API_KEY 即可。

7
00:17:40,000 --> 00:18:05,000
如果是批量评论聚类再生成下期选题报告这种确定性多步流程，推荐用 Stratum 的 WorkflowPlugin 编排 DAG 节点，而不是全靠单次 ReAct 自由发挥。
"""

_EP06_SRT = """1
00:00:20,000 --> 00:00:42,000
第 6 期我们把后端 RAG 引擎接上 FastAPI，并用 React 19 + TypeScript + Vite 做出评论审核与检索 Trace 透视工作台。

2
00:03:10,000 --> 00:03:35,000
前端开发服务器跑在 5173 端口，在 vite.config.ts 里把 /api 代理转发到 127.0.0.1:8000，同时 FastAPI 开启 CORSMiddleware 白名单避免跨域报错。

3
00:06:22,000 --> 00:06:48,000
非常关键的一个坑：Uvicorn 启动时千万不要开多进程 --workers 4，否则每个进程都会单独把 Qwen3 模型加载一份到显存，16GB 显存会被直接撑爆，保持单 Worker 即可。

4
00:09:15,000 --> 00:09:40,000
如果评论批量入库和前台审核查询并发触发 SQLite database is locked 报错，记得在建连时开启 PRAGMA journal_mode = WAL，读写并发就顺畅很多。

5
00:12:40,000 --> 00:13:05,000
审核台每条草稿旁边一定要展示 RetrievalTrace 面板，把 dense_rank、bm25_rank、rrf_score、rerank_score 和父块原文一起透出来，作者一眼就能判断有没有错引。
"""

DOCUMENTS: tuple[DocumentInput, ...] = (
    # --- EP01 ---
    DocumentInput(
        doc_id="ep01_sub",
        video_id="ep01",
        source_type="subtitle",
        title="vLLM 0.8 部署完整字幕",
        content=_EP01_SRT,
        software_version="0.8",
    ),
    DocumentInput(
        doc_id="ep01_res_old",
        video_id="ep01",
        source_type="resource_link",
        title="旧版 vLLM 部署脚本网盘",
        content="第 1 期 vLLM 一键启动脚本与 docker-compose 配置文件请前往旧百度网盘 pan.old.example/vllm-ep01 下载，提取码 8888。",
        software_version="0.8",
    ),
    DocumentInput(
        doc_id="ep01_errata_res",
        video_id="ep01",
        source_type="pinned_errata",
        title="第 1 期脚本下载入口更新",
        supersedes_doc_id="ep01_res_old",
        content="置顶更正：旧百度网盘链接已永久失效！第 1 期 vLLM 启动脚本与配置文件已全部迁移至 GitHub Releases v2 免费下载，无需提取码。",
        software_version="0.8",
    ),
    DocumentInput(
        doc_id="ep01_note_quant_old",
        video_id="ep01",
        source_type="doc_note",
        title="旧版 AWQ 量化启动命令笔记",
        content="启动 Qwen2.5-7B-Instruct-AWQ 时请使用旧版参数 --quantization awq --dtype half。",
        software_version="0.6",
    ),
    DocumentInput(
        doc_id="ep01_errata_quant",
        video_id="ep01",
        source_type="pinned_errata",
        title="vLLM 0.8 AWQ 量化参数更正",
        supersedes_doc_id="ep01_note_quant_old",
        content="置顶更正：升级 vLLM 0.8 后请把 --quantization awq 改为 --quantization awq_marlin，吞吐速度提升约 40% 且兼容 RTX 40/50 系显卡。",
        software_version="0.8",
    ),
    # --- EP02 ---
    DocumentInput(
        doc_id="ep02_sub",
        video_id="ep02",
        source_type="subtitle",
        title="Ollama 0.6 部署完整字幕",
        content=_EP02_SRT,
        software_version="0.6",
    ),
    DocumentInput(
        doc_id="ep02_res",
        video_id="ep02",
        source_type="resource_link",
        title="第 2 期 Ollama 配套脚本",
        content="第 2 期 Ollama 自定义 Modelfile 模板和 Windows 环境变量配置脚本放在 Gitee 仓库主页置顶发行版下载。",
        software_version="0.6",
    ),
    DocumentInput(
        doc_id="ep02_qa_mac",
        video_id="ep02",
        source_type="approved_qa",
        title="Apple Silicon 16GB 运行建议",
        content="审核沉淀问答：M2/M3 16GB 统一内存跑 Ollama 0.6 推荐 qwen2.5:7b (Q4_K_M)，开 8192 上下文仍然很流畅；14B 模型建议至少 24GB 内存。",
        software_version="0.6",
    ),
    # --- EP03 ---
    DocumentInput(
        doc_id="ep03_sub",
        video_id="ep03",
        source_type="subtitle",
        title="Milvus 2.5 部署与 Hybrid RAG 字幕",
        content=_EP03_SRT,
        software_version="2.5",
    ),
    DocumentInput(
        doc_id="ep03_note_lite_old",
        video_id="ep03",
        source_type="doc_note",
        title="早期 milvus-lite 本地安装笔记",
        content="如果不想装 Docker，可以直接 pip install milvus-lite 在 Windows 本地文件模式下跑 MilvusClient('./milvus.db')。",
        software_version="2.4",
    ),
    DocumentInput(
        doc_id="ep03_errata_windows",
        video_id="ep03",
        source_type="pinned_errata",
        title="Windows 下 milvus-lite 不可用更正",
        supersedes_doc_id="ep03_note_lite_old",
        content="置顶更正：milvus-lite 官方不支持原生 Windows（仅提供 Linux/macOS wheel）！Windows 同学请直接使用本仓库 docker/docker-compose.milvus.yml 单容器方案。",
        software_version="2.5",
    ),
    DocumentInput(
        doc_id="ep03_res",
        video_id="ep03",
        source_type="resource_link",
        title="第 3 期 Milvus Compose 配置文件",
        content="第 3 期单容器 Milvus 的 docker-compose.milvus.yml 与 embedEtcd.yaml 配置文件已放在项目根目录 docker/ 文件夹下。",
        software_version="2.5",
    ),
    # --- EP04 ---
    DocumentInput(
        doc_id="ep04_sub",
        video_id="ep04",
        source_type="subtitle",
        title="RTX 5080 Qwen3 双模型实战字幕",
        content=_EP04_SRT,
        software_version="2.11+cu128",
    ),
    DocumentInput(
        doc_id="ep04_qa_old_gpu",
        video_id="ep04",
        source_type="approved_qa",
        title="RTX 20/30 系列老显卡半精度设置",
        content="审核沉淀问答：RTX 2060 / 3060 / 3070 等非 Blackwell 显卡运行 Qwen3-Embedding-0.6B 和 Reranker 时，如果 bfloat16 报错或变慢，请把 CREATOR_OPS_MODEL_DTYPE 改为 float16，PyTorch 用 cu124 或 cu128 均可。",
        software_version="2.11+cu128",
    ),
    DocumentInput(
        doc_id="ep04_note_mirror",
        video_id="ep04",
        source_type="doc_note",
        title="国内镜像加速速查表",
        content="# 国内镜像配置\n\n## PyTorch cu128 镜像\n使用南京大学镜像 `https://mirrors.nju.edu.cn/pytorch/whl/cu128` 配合 `--no-deps` 安装 `torch==2.11.0+cu128`。\n\n## HuggingFace 模型镜像\n设置 `HF_ENDPOINT=https://hf-mirror.com` 下载 Qwen3 权重。",
        software_version="2.11+cu128",
    ),
    # --- EP05 ---
    DocumentInput(
        doc_id="ep05_sub",
        video_id="ep05",
        source_type="subtitle",
        title="Stratum SDK 与 Skills 实战字幕",
        content=_EP05_SRT,
        software_version="0.1",
    ),
    DocumentInput(
        doc_id="ep05_res",
        video_id="ep05",
        source_type="resource_link",
        title="第 5 期 Stratum 业务模板仓库",
        content="第 5 期基于 Stratum SDK 搭建 CreatorProfile 和自定义 Skills 的完整示例仓库可在视频置顶评论的 GitHub Template 链接获取。",
        software_version="0.1",
    ),
    DocumentInput(
        doc_id="ep05_note_cache",
        video_id="ep05",
        source_type="doc_note",
        title="Stratum 三区上下文纪律",
        content="# Three-Zone Prompt Cache 纪律\n\n- Zone A（静态前缀）：System Prompt 与排序后的工具 Schema。\n- Zone B（半静态区）：Skills L1 精简目录，跨轮次字节级不变以命中 Prompt Cache。\n- Zone C（动态区）：对话历史、按需加载的 Skill 正文（L2/L3）与 RAG 检索结果。",
        software_version="0.1",
    ),
    # --- EP06 ---
    DocumentInput(
        doc_id="ep06_sub",
        video_id="ep06",
        source_type="subtitle",
        title="FastAPI + React 工作台实战字幕",
        content=_EP06_SRT,
        software_version="FastAPI 0.115 + React 19",
    ),
    DocumentInput(
        doc_id="ep06_note_sse_old",
        video_id="ep06",
        source_type="doc_note",
        title="旧版前端 SSE 连接代码片段",
        content="在 React useEffect 中直接 new EventSource('/api/stream') 监听服务端推送即可，无需额外清理函数。",
        software_version="React 18",
    ),
    DocumentInput(
        doc_id="ep06_errata_sse",
        video_id="ep06",
        source_type="pinned_errata",
        title="React 19 StrictMode SSE 重复连接更正",
        supersedes_doc_id="ep06_note_sse_old",
        content="置顶更正：React 19 StrictMode 开发模式下 useEffect 会双次触发，必须在 useEffect 的 return 清理函数里调用 controller.abort() 或 eventSource.close()，否则会建立重复 SSE 连接导致回答输出两遍。",
        software_version="React 19",
    ),
)
