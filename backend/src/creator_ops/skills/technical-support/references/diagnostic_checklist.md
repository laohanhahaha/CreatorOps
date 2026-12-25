# 排障追问清单（L3 Reference）

仅在知识库无法直接定位根因时，从以下维度选 **1 个最关键信息** 追问：

| 现象 | 最优先追问的 1 个条件 |
|---|---|
| 启动模型报显存错误或卡死 | 显卡型号与显存大小（如 8GB / 12GB / 16GB） |
| 命令参数报 unrecognized / 400 | 当前安装的软件具体版本号（如 `vllm --version` / `ollama -v`） |
| CUDA / PyTorch 报 kernel 错误 | `torch.__version__` 和 `nvidia-smi` 显示的显卡型号 |
| Docker / Milvus 容器异常退出 | `docker logs` 末尾报错或退出码（如是否 Exit Code 137） |
| 前后端联调或界面不一致 | 浏览器控制台报错或所用框架版本 |
