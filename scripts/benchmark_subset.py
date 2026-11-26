"""Build a no-LLM snapshot of the nine committed documents, fail on foreign sources."""
import hashlib,json,shutil
from pathlib import Path
from benchmark_prepare import ROOT,OUT,save

def prepare():
    source=ROOT/'output/benchmark24'
    paused=json.loads((source/'paused_snapshot.json').read_text(encoding='utf-8'))
    names=set(paused['completed_documents'])
    if len(names)!=9: raise ValueError('Expected the explicitly agreed nine completed documents')
    if OUT==source: raise ValueError('Subset must be isolated from the interrupted 24-file run')
    done=OUT/'subset_bootstrap.json'
    if done.exists():
        info=json.loads(done.read_text(encoding='utf-8'))
        if set(info['documents'])!=names: raise ValueError('Frozen subset changed')
        print('Subset already frozen; preserving results and accounting ledger.',flush=True)
        return info
    manifest=[r for r in json.loads((source/'manifest.json').read_text(encoding='utf-8')) if r['doc_id'] in names]
    ids={'doc-'+r['sha256'][:32] for r in manifest}
    rows=[r for name in sorted(names) for r in json.loads((source/'chunks'/(Path(name).stem+'.json')).read_text(encoding='utf-8'))]
    chunks={r['chunk_id']:r for r in rows}
    import networkx as nx
    graph=nx.read_graphml(source/'storage/graph_chunk_entity_relation.graphml')
    refs=set()
    for _,r in graph.nodes(data=True): refs.update(r.get('source_id','').split('<SEP>'))
    for _,_,r in graph.edges(data=True): refs.update(r.get('source_id','').split('<SEP>'))
    refs.discard('')
    if not refs<=set(chunks): raise ValueError('Graph has sources outside the committed nine documents')
    stored=json.loads((source/'storage/kv_store_text_chunks.json').read_text(encoding='utf-8'))
    if set(stored)!=set(chunks): raise ValueError('Chunk store is contaminated or incomplete; cannot copy blindly')
    for name in ['vdb_chunks.json','vdb_entities.json','vdb_relationships.json']:
        vectors=json.loads((source/'storage'/name).read_text(encoding='utf-8'))['data']
        for row in vectors:
            refs=set(str(row.get('source_id','')).split('<SEP>'))-{''}
            if refs and not refs<=set(chunks): raise ValueError('Foreign vector source')
            if name=='vdb_chunks.json' and row['__id__'] not in chunks: raise ValueError('Foreign chunk vector')
    OUT.mkdir(parents=True,exist_ok=True)
    shutil.copytree(source/'storage',OUT/'storage',dirs_exist_ok=True)
    for filename in ['kv_store_full_docs.json','kv_store_doc_status.json','kv_store_full_entities.json','kv_store_full_relations.json']:
        path=OUT/'storage'/filename
        content=json.loads(path.read_text(encoding='utf-8'))
        save(path,{k:v for k,v in content.items() if k in ids})
    shutil.copytree(source/'api_cache',OUT/'api_cache',dirs_exist_ok=True)
    shutil.copy2(source/'api_usage.jsonl',OUT/'api_usage.jsonl')
    for folder in ['chunks','parsed','enriched']:
        (OUT/folder).mkdir(exist_ok=True)
        for name in names:
            f=source/folder/(Path(name).stem+'.json')
            if f.exists(): shutil.copy2(f,OUT/folder/f.name)
    save(OUT/'manifest.json',manifest)
    save(OUT/'chunk_manifest.json',chunks)
    statuses=json.loads((source/'ingest_status.json').read_text(encoding='utf-8'))
    save(OUT/'ingest_status.json',{n:{**statuses[n],'embedding_device':'cpu'} for n in sorted(names)})
    parsed=json.loads((source/'parse_status.json').read_text(encoding='utf-8'))
    save(OUT/'parse_status.json',[r for r in parsed if r['doc_id'] in names])
    save(OUT/'document_aliases.json',{n:n for n in sorted(names)})
    # Freeze three dev content groups BEFORE retrieval; six held-out groups remain.
    devhashes=set(sorted(r['sha256'] for r in manifest)[:3])
    docmap={r['doc_id']:r for r in manifest}
    cases=[r for r in json.loads((source/'cases.json').read_text(encoding='utf-8')) if r['doc_id'] in names]
    for r in cases: r['split']='dev' if docmap[r['doc_id']]['sha256'] in devhashes else 'test'
    if len(cases)!=72: raise ValueError('Expected 72 matched annotation rows')
    save(OUT/'cases.json',cases)
    audit=json.loads((source/'table_audit.json').read_text(encoding='utf-8')) if (source/'table_audit.json').exists() else []
    save(OUT/'table_audit.json',[r for r in audit if r['doc_id'] in names])
    info={'documents':sorted(names),'document_count':9,'pages':sum(r['pages'] for r in manifest),
        'chunks':len(chunks),'entities':graph.number_of_nodes(),'relations':graph.number_of_edges(),
        'qa_count':len(cases),'dev_qa':sum(r['split']=='dev' for r in cases),'test_qa':sum(r['split']=='test' for r in cases),
        'baseline_cost_peak_estimate_usd':paused['known_usage_peak_estimate_usd'],
        'note':'No LLM calls or reindexing. Historical ledger includes costs incurred before pause, including unfinished tenth document. Other PDFs are excluded from every retrieval storage.'}
    save(done,info)
    print(json.dumps(info,ensure_ascii=False,indent=2),flush=True)
    return info

if __name__=='__main__': prepare()
