"""Lightweight progress view; never imports models or performs network requests."""
import json,time
from collections import Counter
from pathlib import Path
from benchmark_prepare import OUT

def read(name,default):
    p=OUT/name
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else default

def main():
    parsed=read('parse_status.json',[]); indexed=read('ingest_status.json',{})
    state=read('run_state.json',{}); live={}
    try:
        import psutil
        for role in ['runner_pid','child_pid']:
            pid=state.get(role)
            live[role]='visible_running' if pid and psutil.pid_exists(pid) else 'not_visible_or_exited'
    except ImportError: pass
    records=[]; p=OUT/'api_usage.jsonl'
    if p.exists(): records=[json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]
    predictions={}
    for arm in (OUT/'predictions').glob('*'):
        if arm.is_dir(): predictions[arm.name]=dict(Counter(json.loads(p.read_text(encoding='utf-8'))['split'] for p in arm.glob('*.json')))
    print(json.dumps({'parsed_files':sum(r['success'] for r in parsed),'expected_files':len(read('manifest.json',[])),
        'indexed_files_including_aliases':sum(r['success'] for r in indexed.values()),
        'indexed_unique_documents':sum(r['success'] and 'alias_of' not in r for r in indexed.values()),
        'last_completed':list(indexed)[-1] if indexed else None,'run_state':state,
        'heartbeat_age_seconds':round(time.time()-state['heartbeat_unix'],1) if state else None,
        'process_status':live,'process_note':'Restricted process namespaces can hide live processes; check from a normal terminal if not visible.',
        'known_usage_peak_estimate_usd':round(sum(r.get('cost_upper_usd',0) for r in records),6),
        'predictions':predictions,'verified_complete':read('verification.json',{}).get('complete',False)},
        ensure_ascii=False,indent=2))

if __name__=='__main__': main()
