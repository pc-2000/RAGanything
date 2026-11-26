# 24 份 PDF 的入库与检索评测

本流程使用项目现有 RAGAnything/MinerU 和 LightRAG，不引入 LangChain。旧的 `rag_storage`、三份文档及七道手工题均不参与。所有新数据写入 `output/benchmark24/`。

## 运行

在项目根目录使用 conda 环境 `ra`：

```powershell
conda activate ra
python scripts/benchmark_preflight.py api
python scripts/benchmark_preflight.py reranker
python -m unittest discover -s tests -p test_benchmark_structure.py -v
python scripts/run_benchmark24.py
```

本机 BGE-M3 已在 `.cache/embedding`，入口会离线复用。若在新环境复现，先在允许联网的终端执行 `python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3', cache_folder='.cache/embedding', device='cpu')"`，再运行统一入口；不要在计时阶段下载模型。MinerU 本地解析模型也需要预先可用。

`.env` 继续提供 DeepSeek 密钥、文本模型、视觉模型和 Embedding 配置。密钥不会写入报告。实验参数在 `scripts/benchmark24.json`。累计 API 成本保护经用户确认设为 10 美元（初始保护为 5 美元）；不会为了用完预算增加调用。费用按 API 返回的用量和已核实的峰值单价保守估算，实际扣费以服务商账单为准。预算变化不触发索引重建。

流程按解析、入库、评测分进程串行执行，阶段结束后释放模型内存。机器约 16GB 内存，实际配有 RTX 4060 Laptop 8GB；原 `ra` 只有 CPU PyTorch，前期入库因此走 CPU。GPU 环境放在项目内 `.venv-benchmark-gpu`，继承 `ra` 的其他依赖，仅覆盖同版本的 CUDA torch/torchvision，原 `ra` 保留。Embedding 使用 FP32，GPU reranker 使用 FP16；报告记录真实设备，不能当作 A6000 性能。

GPU 环境建立并通过 `benchmark_gpu_check.py --models` 后，使用 `.\.venv-benchmark-gpu\Scripts\python.exe scripts/run_benchmark24.py` 运行全流程。GPU 切换不改变切分与模型权重；同批输入的 CPU/GPU 向量差异和阶段耗时另存 `gpu_check.json`，只代表该批次的 Embedding 微基准，不是整个 RAG 的加速倍数。

重新运行会复用持久缓存和成功文档状态；若冻结后的语料或语义参数改变，流程拒绝把它混入旧索引，需要使用独立实验目录。CPU/GPU 阶段的文档耗时分开标注，预算调整不会重建索引。

运行中可用 `python scripts/benchmark_status.py` 查看实际完成数量、阶段、心跳、进程是否存在、累计费用估算及各方案已完成的题数。阶段主进程每 15 秒更新 `run_state.json`，必须同时核对进程存在和心跳时间，不能只依据旧日志判定仍在运行。

## 数据和隔离

- 固定 24 个 PDF 文件，1,106 个物理页；其中两份手册内容完全相同，实际为 23 份独立内容、去重后 1,062 页。SHA256 清单见 `manifest.json`，别名关系见 `document_aliases.json`。
- 从原始 Parquet 按完整文件名精确筛选，得到 187 道题，原始行号成为稳定题号。
- 通过文件内容 SHA256 固定 6 份独立开发文档、17 份独立测试文档（18 个文件名），对应开发 47 题、测试 140 题。相同内容及其不同文件名关联的题不会跨集合。
- 49 道题的标准答案为 `Not answerable`，没有证据页，单独统计拒答表现。
- 一道题的证据页为 115、116，而对应 PDF 实际只有 105 页。该题保留用于答案评估，但不进入页码指标分母；不擅自修改标注。
- 标准答案、证据页和证据类型不进入解析、切分、图像描述、实体关系抽取或检索提示词。查询输入为问题、标准表提供的目标文档名，以及公开的 `answer_format`（仅用于输出格式）。
- 检索面向整个知识库，不预先按文档过滤，但把文档名作为查询上下文；回答只能依据该目标文档的召回证据。这符合数据集中依赖给定文档的问题及拒答语义，同时加入全库干扰文档。不是官方单文档原榜单，也不代表没有文件名提示时的自动来源识别成绩。

## 入库路径

```mermaid
flowchart LR
  A[24 PDF + 文件哈希] --> B[MinerU: 文本/OCR/表格/图片/图表]
  B --> C[视觉描述缓存]
  B --> D[段落及表格切分]
  C --> D
  D --> E[带文档与页码的块]
  E --> F[BGE-M3 本地向量]
  E --> G[DeepSeek 单轮实体关系抽取]
  F --> H[独立 LightRAG 存储]
  G --> H
```

`benchmark_prepare.py` 调用 RAGAnything 的 `MineruParser`，保存原始结构、裁图和页码。当前 CPU 配置关闭专用公式识别模型以控制解析资源，公式作为 OCR/可见图像内容处理；这不是完整公式理解能力保证。

`benchmark_structure.py` 在调用图谱 LLM 前完成切分，并通过 LightRAG 的 `chunking_func` 扩展点传入预定块，避免再次按默认 1,200 Token 切分。使用 BGE tokenizer 实际计数，完整块最多 512 Token，预留文档名、章节、页码等元数据；Embedding 最大输入为 8,192 Token，重排配对最大为 768 Token，超长配对使用滑窗评分而非默默截尾。

正文尽量保留段落，长段按句子拆，单句超长才按 Token 拆；不跨物理页拼接，避免模糊来源页。当前不使用固定 Token 重叠；章节作为上下文重复保留。512 的依据是当前报告/手册/幻灯片混合语料的局部证据粒度及本地重排输入预算，不是根据测试答案反向调出来的“最佳值”。

### 表格和图片

- HTML 先展开 `rowspan/colspan`，保留多行逻辑表头，再按完整行分组；每组重复表头。
- 超长单行按单元格分片并重复行键；过宽表头按列分组并重复首列。极端到无法容纳的表头会报错保留原 HTML，不静默截断。
- 跨页表格优先使用连续物理页、相同表号和列数继承表头；缺少表号时，要求跨页边界几何、同章节及数值行等条件同时成立。无法判定的候选单独保留并记录到 `table_audit.json`，不能宣称任意续表都能自动识别。
- `pages` 只表示本块实际正文页，`header_pages` 单独记录继承的表头页，避免放大页码召回率。
- MinerU 的 `image` 和独立 `chart` 类型均处理。图表、图片及表格裁图使用视觉 API 描述，保存原图路径、图注、单位和可读数值。表格同时保存结构化内容和视觉转录，补充 OCR/布局错误。
- 图像描述超出初始输出额度时，只对未完整结束的请求扩展上限重试，最多 8,192 输出 Token；截断响应不当作成功缓存。
- 大表已有 HTML 数据行时，视觉模型只补充标题、层级表头、单位、行类别和脚注，避免为每一行重复支付视觉转录费用。

### 成本与失败恢复

`benchmark_runtime.py` 为付费请求统一记录模型实际返回名、输入/缓存命中/输出 Token、阶段、耗时、结束原因和保守费用。API 请求以完整输入、模型和生成选项生成哈希缓存，API 临时错误有限重试；认证或参数错误直接暴露。配置关闭额外 gleaning，图谱仍需要首次实体关系抽取及必要摘要/合并调用。

单文档成功状态与块清单持久化。中断文档通过 LightRAG 已有流水线继续处理，避免重复提交造成 duplicate 记录；如果恢复时切分计划改变会拒绝混用。不得同时启动两个入库进程写同一存储。

## 检索与实验

`benchmark_evaluate.py` 使用 `aquery_data` 只检索一次，将同一结果用于页码评估和回答生成。块 ID 从真实存储映射到文件名和 PDF 物理页，不让生成模型猜页码。

开发集预先固定五个方案：

| 方案 | 候选来源 | 候选量 | 重排 | 最终块数上限 |
|---|---|---:|---|---:|
| vector12_keep6 | 纯向量 | 12 | 无 | 6 |
| mix12_keep6 | 图谱与向量 | 12 | 无 | 6 |
| mix24_keep6 | 图谱与向量 | 24 | 无 | 6 |
| mix24_rerank6 | 图谱与向量 | 24 | bge-reranker-v2-m3 | 6 |
| mix24_rerank12 | 图谱与向量 | 24 | bge-reranker-v2-m3 | 12 |

图谱实体/关系的 top_k 固定 20；LightRAG 的 chunk_top_k 控制候选输出，而应用层另设最终块数，避免把两者混为一个参数。回答正文证据预算为 5,000 个 BGE Token；用于回答的图谱摘要必须关联已选块。

只在开发集比较五个方案，按事先写定的质量、延迟、上下文大小评分选择方案，再在测试集运行纯向量基线、混合基线及选中方案。选择结果和公式保存到 `selection.json`。若选中的是基线，测试方案可能去重为两组；不会事后改规则保证优化方案获胜。同内容别名仅索引一次，召回页码按内容身份对齐后评估，返回来源仍是实际存在的规范 PDF 路径。

### 输出与评测

生成器返回 `answer`、`answerable`、`evidence_ids` 的 JSON。数值保留百分号；列表使用 JSON 数组；无依据回答 `Not answerable`。应用层检查引用 ID，再关联真实文档和页码。原始输出与规范化结果都保留。

- 页码 Recall：最终块覆盖的标准证据页数 / 全部标准证据页数；同时报告至少命中一页、全部证据覆盖率。这里 K 表示块数，不是页数；页码命中也不等于命中了页内正确区域。
- 回答质量：先报告规范化精确匹配，再对非精确匹配使用 DeepSeek 判断语义等价。裁判与生成器同服务商，可能有偏差；这是本地评测，不是官方 GPT 裁判榜单分数。保留逐题裁判结果供人工复核。
- 速度：模型加载与预热单独记录，检索、重排、生成分别记录。候选和重排复用时不伪装成独立重复试验；回答若命中本地缓存，报告原首次 API 耗时和本次实际缓存访问耗时，避免用缓存零耗时制造方案加速。
- 成本：按阶段汇总实际发生的 API 请求用量；本地缓存命中不产生新的 API 费用。本地模型推理耗时不等于服务商 Token 费用。

五组方案共用含图谱的知识库，索引费用单列；纯向量基线只是不使用图谱召回，不能据此推断“只建向量索引”的完整部署成本。公开问题依赖的目标文档名作为显式查询条件；不提供标准证据页、标准答案或目标页图片。

## 交付目录

`results.md` 和 `results_summary.json` 为汇总；`predictions/<方案>/<题号>.json` 包含逐题问题、标准答案、模型答案、召回块 ID、PDF 页码、指标、耗时与裁判结论。`retrieval/` 保存候选与图谱上下文，`rerank_cache/` 保存分数；`api_usage.jsonl` 保存付费调用审计；`verification.json` 验证文档、块、来源映射、题目数量和最终方案完成状态。

报告在运行期间持续更新，必须以 `verification.json` 的 `complete=true` 确认全流程完成，不能把中间报表当最终结果。
