# 三份文档入库

入口为 `scripts/ingest_files.py`，默认读取项目根目录 `files` 中的 PDF 和 DOCX。

## 模型与存储

- 文本：DeepSeek 官方 API，`deepseek-v4-flash`，默认关闭思考模式。
- 图片：同一账号和接口，`deepseek-flash`。
- Embedding：本地 `BAAI/bge-m3`，1024 维归一化稠密向量，默认 CPU。
- 解析：MinerU 3.4.1，`auto`，中文，默认 `pipeline` 后端以适配 CPU。
- 向量：NanoVectorDBStorage；图谱：NetworkXStorage；文档及状态：本地 JSON。

实际密钥保存在根目录 `.env`，该文件已被现有 `.gitignore` 忽略。
脚本先读取这个文件，已存在的环境变量优先。示例配置不含真实密钥。

入库阶段需要 LLM：LightRAG 要提取实体和关系，RAGAnything 要分析图片、表格和公式。
Embedding 负责向量化，不能代替以上步骤。本脚本不在入库之后执行问答。

DeepSeek 官方目前将旧名 `deepseek-v4-flash` 路由到最新 Flash；视觉接口使用当前
`deepseek-flash` 标识。配置假设使用官方服务，而非第三方中转。

## 准备与执行（用户自行运行）

在项目根目录创建并激活 Python 3.10 或更高版本的虚拟环境，再执行：

```powershell
pip install -r scripts/requirements-ingest.txt
python scripts/ingest_files.py --dry-run
python scripts/ingest_files.py
```

当前机器已有 conda 环境 `ra`，也可以直接执行：

```powershell
conda run --no-capture-output -n ra python scripts/ingest_files.py
```

依赖文件固定 MinerU 3.4.1、pdftext 0.6.3（对应 pypdfium2 4.30.0）和
sentence-transformers 5.1.2，避免 CLI、PDF 接口及 Transformers 版本冲突。
脚本先加载并预热 Embedding 模型，再开始文档入库；CPU Embedding 超时为 600 秒。

DOCX 经 MinerU 处理时需要 LibreOffice，脚本检查命令及 Windows 常见安装位置。
非标准安装目录使用 `.env` 中的 `LIBREOFFICE_DIR`；当前机器为 `E:/LibreOffice/program`。
MinerU 首次使用可能需要下载解析模型。BGE-M3 首次实际调用会下载模型至
`.cache/embedding`，权重为 GB 量级；CPU 推理速度取决于机器。
也可以将 `EMBEDDING_MODEL` 改为已下载的本地模型目录。

## 输出

- `rag_storage/`：向量、知识图谱、文档、处理状态和缓存。
- `output/ingest/`：解析产物和逐文件 `ingest_report.json`。
- 顺序处理；单份失败后继续其余文档，存在失败时返回非零退出码。
- 重跑沿用 RAGAnything 的内容 ID、解析缓存和处理状态机制。
- 后续查询必须使用同一个存储目录、Embedding 模型、维度和归一化方式。
  切换 Embedding 模型后应使用新的存储目录重新入库。

参考：[DeepSeek 视觉接口](https://api-docs.deepseek.com/guides/vision/)、
[DeepSeek 模型标识](https://api-docs.deepseek.com/)、
[BGE-M3 模型说明](https://huggingface.co/BAAI/bge-m3)。
