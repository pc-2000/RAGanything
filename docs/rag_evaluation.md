# 现有知识库的 RAG 问答样例

测试入口：`scripts/evaluate_rag.py`；样例：`tests/rag_eval_cases.json`。
复用入库脚本的模型和存储配置，仅初始化现有索引并查询，不重新解析或插入文档。
LightRAG 可能写入查询缓存。模型和数据目录必须与入库时一致。

```powershell
conda run --no-capture-output -n ra python scripts/evaluate_rag.py
```

默认运行 7 题，使用 `mix`，文本模型根据检索结果作答。
图片、表格和代码在入库时生成的描述同样可以参与检索。
默认不会让视觉模型再次读取原图；可以用 `--vlm` 测试该路径。

```powershell
# 只测论文框架，并让视觉模型读取检索到的原图
conda run --no-capture-output -n ra python scripts/evaluate_rag.py --case paper_modules --vlm --output-dir output/rag_eval_vlm

# 比较两种检索模式
conda run --no-capture-output -n ra python scripts/evaluate_rag.py --modes mix naive --output-dir output/rag_eval_modes

# 额外生成不使用检索的回答，作人工对照
conda run --no-capture-output -n ra python scripts/evaluate_rag.py --with-baseline --output-dir output/rag_eval_baseline
```

输出：`output/rag_eval/results.md` 为便于阅读的问答报告；`results.json` 还保存每题的
检索上下文、耗时、缺失要点和来源名检查。每题结束即保存，异常不影响后续样例。
重复运行同一输出目录会覆盖报告；比较不同运行时请指定不同目录。

预期答案依据当前三份文档的本地解析 Markdown 制定，并未作为提示词发送给模型。
自动检查只判断关键词/同义表述是否出现，不能识别所有语义错误、端口归属交换或
不受证据支持的回答。来源名出现在上下文中，也不能证明引用有效。
无答案题同时检查拒绝猜测的措辞和是否编造薪资数字，但这仍只是启发式检查。

人工复核时查看：事实是否与原文一致、回答要点是否完整、引用是否真正支持结论、
多文档信息是否混淆，以及无答案问题是否明确说明无法确定。
本套仅为小规模功能与效果检查，不能据此宣称通用准确率或衡量完整检索召回率。
返回非零退出码表示运行异常，关键词检查未通过不会使脚本报执行错误。
重复运行可能使用关键词或回答缓存，耗时不能作为首次查询的性能指标。

## 本次样例结果

在 `ra` 环境中运行默认 `mix` 模式，7 题均正常返回并命中所有预期要点。
关键事实已对照本地解析原文复核，跨文档题区分了简历和论文，薪资题未猜测金额。
Hadoop 上传章节的任务描述为 `/tmp/hdfs_data`，代码为 `/tmp/java_data/`，
样例明确要求识别这处源文档不一致，实际回答正确区分了两者。
这仍是有限样例验证，不是通用准确率；直接读取原图的 `--vlm` 路径未在本轮运行。
