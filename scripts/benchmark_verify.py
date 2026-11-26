"""Fail closed on incomplete runs; generate final human-readable delivery report."""
from __future__ import annotations
import csv, hashlib, json, platform, statistics
from pathlib import Path
from benchmark_prepare import ROOT, OUT, save
from benchmark_evaluate import ARMS, build_report
from benchmark_runtime import CONFIG

def load(path): return json.loads(path.read_text(encoding='utf-8'))

def main():
    corpus=load(OUT/'manifest.json'); cases=load(OUT/'cases.json')
    statuses=load(OUT/'ingest_status.json'); chunks=load(OUT/'chunk_manifest.json')
    stored=load(OUT/'storage/kv_store_text_chunks.json')
    selection=load(OUT/'selection.json'); checks={}
    checks['scoped_documents_processed']=len(statuses)==len(corpus)==CONFIG.get('expected_documents',24) and all(r['success'] for r in statuses.values())
    checks['filtered_questions_complete']=len(cases)==CONFIG.get('expected_questions',187)
    checks['all_chunks_stored']=set(chunks)<=set(stored)
    checks['all_stored_chunks_have_provenance']=set(stored)<=set(chunks)
    bydoc={r['doc_id']:r for r in corpus}
    checks['all_pages_in_range']=all(r['doc_id'] in bydoc and r['pages'] and all(1<=p<=bydoc[r['doc_id']]['pages'] for p in r['pages']) for r in chunks.values())
    checks['all_content_hashes_match']=all('chunk-'+hashlib.md5(r['content'].encode()).hexdigest()==cid for cid,r in chunks.items())
    aliases=load(OUT/'document_aliases.json')
    checks['old_corpus_excluded']={r['doc_id'] for r in chunks.values()}==set(aliases.values())
    checks['duplicate_content_split_isolation']=all(len({c['split'] for c in cases if c['canonical_doc_id']==name})<=1 for name in set(aliases.values()))
    allrows=[]
    expected={}
    for split in ['dev','test']:
        arms=list(ARMS) if split=='dev' else list(dict.fromkeys(['vector12_keep6','mix12_keep6',selection['selected_arm']]))
        expected[split]={}
        for arm in arms:
            subset=[c for c in cases if c['split']==split]
            expected[split][arm]=len(subset)
            rows=[]
            for case in subset:
                path=OUT/'predictions'/arm/f'{case["id"]}.json'
                if not path.exists(): continue
                row=load(path)
                if 'assessment' not in row: continue
                for source in row['retrieved_sources']+row['evidence']:
                    if source['chunk_id'] not in chunks: raise ValueError('Prediction source missing from manifest')
                    truth=chunks[source['chunk_id']]
                    if source['doc_id']!=truth['doc_id'] or source['pdf_pages']!=truth['pages']:
                        raise ValueError('Prediction source provenance mismatch')
                rows.append(row)
            checks[f'{split}/{arm}_complete']=len(rows)==len(subset)
            allrows.extend(rows)
    import networkx as nx
    graph=nx.read_graphml(OUT/'storage/graph_chunk_entity_relation.graphml')
    referenced=set()
    for _,r in graph.nodes(data=True): referenced.update(r.get('source_id','').split('<SEP>'))
    for _,_,r in graph.edges(data=True): referenced.update(r.get('source_id','').split('<SEP>'))
    referenced.discard('')
    checks['graph_sources_mapped']=referenced<=set(chunks)
    complete=all(checks.values())
    versions={}
    import importlib.metadata as md
    for package in ['raganything','lightrag-hku','mineru','torch','sentence-transformers','transformers']:
        versions[package]=md.version(package)
    files=list((ROOT/'scripts').glob('benchmark*.py'))+list((ROOT/'scripts').glob('benchmark*.json'))+[ROOT/'scripts/run_benchmark24.py']
    source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    verification={'complete':complete,'checks':checks,'expected':expected,'documents':len(corpus),
        'pages':sum(r['pages'] for r in corpus),'questions':len(cases),'prediction_count':len(allrows),
        'chunks':len(chunks),'graph_entities':graph.number_of_nodes(),'graph_relations':graph.number_of_edges(),
        'versions':versions,'source_hashes':source_hashes,'platform':platform.platform()}
    save(OUT/'verification.json',verification)
    summary=build_report()
    with (OUT/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['question_id','split','arm','doc_id','question','reference_answer','answer','answerable',
                'correct','format_valid','page_recall','total_seconds','retrieved_sources','evidence']
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for r in allrows:
            row={k:r.get(k) for k in fields}; row['correct']=r['assessment']['correct']
            row['page_recall']=(r.get('page_metrics') or {}).get('recall')
            for k in ['answer','retrieved_sources','evidence']:
                if not isinstance(row[k],str): row[k]=json.dumps(row[k],ensure_ascii=False)
            writer.writerow(row)
    split_counts={s:sum(c['split']==s for c in cases) for s in ['dev','test']}
    runtime=load(OUT/'runtime.json')
    hardware=runtime.get('gpu_name') or runtime.get('device','unknown')
    noanswer=sum(c['answer']=='Not answerable' for c in cases)
    invalid=sum(not c['evidence_valid'] for c in cases)
    lines=[f'# {len(corpus)} 份 PDF：RAG 入库与测试结果','',f'全流程校验：{"通过" if complete else "未完成，禁止当作最终结果"}。',
        f'语料：{len(corpus)} 个 PDF 文件，{sum(r["pages"] for r in corpus)} 个物理页，{len(cases)} 道标准题；开发集 {split_counts["dev"]} 题，测试集 {split_counts["test"]} 题。',
        f'索引：{len(chunks)} 个块，{graph.number_of_nodes()} 个实体，{graph.number_of_edges()} 条关系。',
        f'开发集选中方案：`{selection["selected_arm"]}`。测试集不参与参数选择。','',
        f'评测硬件：{hardware}；重排精度：{runtime.get("reranker_dtype")}。这批文档的入库在 CPU 完成，检索评测使用单独记录的设备；不能混算为同一硬件的性能对照。答案正确率包含同服务商 DeepSeek 语义裁判判断，需结合逐题记录复核，不能声称是官方榜单成绩。',
        '测试输入包含问题和数据集给定的目标文档名；候选从整个知识库检索，回答限于该目标文档。没有传入标准答案或证据页，也不能据此声称无需文件名的自动来源识别效果。',
        f'页码 Recall 以最终召回块所覆盖的证据页计算；{noanswer} 道无答案题和 {invalid} 道证据页越界题不进入页码指标分母。','']
    for split,title in [('dev','开发集'),('test','测试集')]:
        lines.extend([f'## {title}','','| 方案 | 题数 | 回答正确率 | 页码 Recall | 全证据覆盖 | 格式合规 | P50 秒 | P95 秒 | 平均上下文 Token |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for arm,s in summary[split].items():
            lines.append(f'| {arm} | {s["questions"]} | {s["answer_accuracy"]:.1%} | {s["page_recall"]:.1%} | {s["all_evidence_coverage"]:.1%} | {s["format_valid_rate"]:.1%} | {s["p50_total_seconds"]:.2f} | {s["p95_total_seconds"]:.2f} | {s["mean_context_tokens"]:.0f} |')
        lines.append('')
    lines+=['## 回答质量补充','',
        '| 测试方案 | 有答案题数 | 有答案题正确率 | 无答案题数 | 无答案题拒答率 | 首次格式合规 | 最终格式合规 | 格式修复请求 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm,s in summary['test'].items():
        lines.append(f'| {arm} | {s["answerable_questions"]} | {s["answerable_accuracy"]:.1%} | {s["unanswerable_questions"]} | {s["unanswerable_refusal_rate"]:.1%} | {s["first_pass_format_valid_rate"]:.1%} | {s["format_valid_rate"]:.1%} | {s["format_repair_requests"]} |')
    repaired=sum(len(r.get('format_attempts',[]))-1 for r in allrows)
    lines+=['',f'{len(allrows)} 条方案记录中共发生 {repaired} 次格式修复请求。本轮主要是拒答时仍附带引用 ID，不符合预定的拒答输出约定；最终 100% 格式合规是校验和有限修复之后的结果，不是首次生成成功率。',
        '总体正确率包含无答案题；应同时查看有答案题正确率，当前不能据此宣称达到可直接部署的回答质量。','']
    cost=sum(p['cost_upper_usd'] for p in summary['usage_by_phase'].values())
    baseline=(load(OUT/'subset_bootstrap.json').get('baseline_cost_peak_estimate_usd',0) if (OUT/'subset_bootstrap.json').exists() else 0)
    lines+=['## 成本与耗时口径','',f'API 已返回用量按峰值单价估算的费用：**${cost:.4f}**。含返回了 usage 的输出扩展重试、图像描述、实体关系抽取、关键词、回答及裁判。连接中断而未返回 usage 的请求无法在本地精确核算，错误次数另记；实际扣费以服务商账单为准。',
        'P50/P95 是驻留模型下各阶段实际测得耗时之和。共享检索和重排耗时会复用；回答本地缓存命中时采用首次 API 耗时用于方案比较，并另存本次缓存访问耗时。这不是多次独立并发压测，也不含模型下载、加载与 PDF 解析耗时。',
        'Embedding 与 reranker 均为本地模型，不产生 API Token 费用；资源时间仍有部署成本。','',
        '## 失败样例分类','', '| 方案（测试集） | 错误回答 | 未召回任何标准页的错误题 | 已命中标准页仍回答错误 | 有答案却拒答 |',
        '|---|---:|---:|---:|---:|']
    if baseline:
        lines.insert(lines.index('## 成本与耗时口径')+2,f'暂停前历史消耗估算 ${baseline:.4f}（包含未完成第 10 份的已发生调用）；本次 9 文档评测新增估算 **${cost-baseline:.4f}**。没有重新抽取这 9 份文档的实体关系。')
    for arm in summary['test']:
        rs=[r for r in allrows if r['split']=='test' and r['arm']==arm]
        wrong=[r for r in rs if not r['assessment']['correct']]
        misses=sum(r.get('page_metrics') is not None and r['page_metrics']['hit']==0 for r in wrong)
        hitwrong=sum(r.get('page_metrics') is not None and r['page_metrics']['hit']==1 for r in wrong)
        refuses=sum(r['reference_answer']!='Not answerable' and not r['answerable'] for r in rs)
        lines.append(f'| {arm} | {len(wrong)} | {misses} | {hitwrong} | {refuses} |')
    lines+=['','这些分类只定位现象：页码命中不能证明页内相关区域或数值已正确解析。跨页表格自动衔接只覆盖可判定情况，模糊候选见 table_audit.json。',
        '', '## 后续改进方向（本轮未实施）','',
        '- 页码命中但回答错误：优先检查页内选中的片段是否足够，再在开发集验证邻近块/父块扩展，不用测试答案反向调参。',
        '- 需要计数或计算的表格题：考虑结构化表格与确定性计算工具，普通 top-K 原文召回无法保证拿到完整计算依据。',
        '- 图表数值题：抽查视觉描述是否正确关联类别、年份与数值，再决定是否增加查询时的原图核验。',
        '- 拒答格式：本轮付费修复次数偏多，后续可以验证确定性的引用清理，避免为可机械修正的格式重复调用 LLM。',
        '', '## 查看和复现','',
        '- 运行说明：`docs/benchmark9.md`；9 文档安全入口：`python scripts/benchmark9.py run`。',
        '- 逐题结果：`predictions.csv`；完整块、页码、答案和裁判：`predictions/<方案>/<题号>.json`。',
        '- API 消耗：`api_usage.jsonl`；模型与代码版本：`verification.json`；硬件与预热：`runtime.json`。',
        f'- 本实验只对当前 {len(corpus)} 份 PDF 的固定子集成立，不能外推到完整公开数据集。']
    if (OUT/'gpu_check.json').exists():
        micro=load(OUT/'gpu_check.json').get('embedding_same_batch',{})
        if micro:
            lines+=['','## Embedding 微基准','',f'相同 {micro["batch"]} 条文本、FP32、各 3 次预热后测量，中位数 CPU/GPU 耗时比为 {micro["median_speedup"]:.2f} 倍；最大向量绝对差 {micro["max_absolute_vector_difference"]:.2g}。仅代表这批输入的本地 Embedding 阶段，不是整个 RAG 的加速倍数。']
    (OUT/'最终测试报告.md').write_text('\n'.join(lines),encoding='utf-8')
    if complete:
        report=OUT/'results.md'; text=report.read_text(encoding='utf-8')
        report.write_text(text.replace('Status: partial until all expected questions/arms finish.','Status: COMPLETE; verification.json passed all checks.'),encoding='utf-8')
    print(json.dumps(verification,ensure_ascii=False,indent=2))
    if not complete: raise SystemExit(1)

if __name__=='__main__': main()
