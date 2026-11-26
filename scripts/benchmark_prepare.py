"""Freeze corpus/QA and cache MinerU output; contains no remote LLM calls."""
from __future__ import annotations
import ast, hashlib, json, logging, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = Path(os.environ.get('RAG_BENCHMARK_OUTPUT', str(ROOT / 'output/benchmark24'))).resolve()
DATA = ROOT / 'datasets/MMLongBench-Doc'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)

def freeze_cases(manifest):
    import pyarrow.parquet as pq
    byname={r['doc_id']:r for r in manifest}
    canonical={}
    for r in manifest: canonical.setdefault(r['sha256'],r['doc_id'])
    devhashes=set(sorted(canonical)[:6])
    cases=[]
    for i,r in enumerate(pq.read_table(DATA/'data/train-00000-of-00001.parquet').to_pylist()):
        if r['doc_id'] not in byname: continue
        pages=ast.literal_eval(r['evidence_pages'])
        if not isinstance(pages,list) or not all(isinstance(p,int) for p in pages): raise ValueError('Malformed evidence pages')
        doc=byname[r['doc_id']]
        valid=not any(p<1 or p>doc['pages'] for p in pages)
        cases.append({**r,'id':f'q{i:04d}','evidence_pages':pages,'evidence_valid':valid,
            'canonical_doc_id':canonical[doc['sha256']],
            'split':'dev' if doc['sha256'] in devhashes else 'test'})
    save(OUT/'cases.json',cases)
    save(OUT/'document_aliases.json',{r['doc_id']:canonical[r['sha256']] for r in manifest})
    return cases

def main():
    import pyarrow.parquet as pq
    from pypdf import PdfReader
    from raganything.parser import MineruParser
    os.environ['PATH'] = str(Path(sys.executable).parent/'Scripts') + os.pathsep + os.environ['PATH']
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    logging.basicConfig(level=logging.INFO)
    files = sorted((DATA/'documents').glob('*.pdf'))
    if len(files) != 24:
        raise ValueError('Expected the agreed 24 PDFs; review the corpus before changing it.')
    manifest = [{'doc_id':p.name,'sha256':digest(p),'pages':len(PdfReader(p).pages)} for p in files]
    old = OUT/'manifest.json'
    if old.exists() and json.loads(old.read_text(encoding='utf-8')) != manifest:
        raise ValueError('Corpus changed: use a new experiment output directory.')
    save(old,manifest)
    cases=freeze_cases(manifest)
    print(f'FROZEN: {len(files)} PDFs, {sum(r["pages"] for r in manifest)} pages, {len(cases)} QA',flush=True)
    statuses=[]; parsed_by_hash={}
    for i,p in enumerate(files):
        target=OUT/'parsed'/f'{p.stem}.json'
        start=time.perf_counter()
        try:
            if target.exists():
                blocks=json.loads(target.read_text(encoding='utf-8'))
            elif manifest[i]['sha256'] in parsed_by_hash:
                blocks=json.loads(parsed_by_hash[manifest[i]['sha256']].read_text(encoding='utf-8'))
                save(target,blocks)
            else:
                print(f'PARSE {i+1}/{len(files)} {p.name}',flush=True)
                blocks=MineruParser().parse_pdf(p,output_dir=str(OUT/'mineru'),
                    method='auto',lang='en',backend='pipeline',device='cpu',formula=False)
                save(target,blocks)
            parsed_by_hash[manifest[i]['sha256']]=target
            counts={t:sum(b.get('type')==t for b in blocks) for t in {b.get('type','unknown') for b in blocks}}
            statuses.append({'doc_id':p.name,'success':True,'blocks':len(blocks),'types':counts,
                             'seconds':time.perf_counter()-start})
            print('PARSED',p.name,counts,flush=True)
        except Exception as e:
            statuses.append({'doc_id':p.name,'success':False,'error':str(e)})
            logging.exception('Parse failed')
        save(OUT/'parse_status.json',statuses)
    if any(not r['success'] for r in statuses): raise SystemExit(1)

if __name__=='__main__': main()
