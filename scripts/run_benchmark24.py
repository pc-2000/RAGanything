"""Run preparation -> ingestion -> evaluation in separate, memory-releasing processes."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/benchmark24'

def stage(name,script):
    path=OUT/f'{name}.log'
    print(f'START {name}; log={path}',flush=True)
    start=time.time()
    with path.open('a',encoding='utf-8') as log:
        process=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts'/script)],cwd=ROOT,
            stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy(),
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        while process.poll() is None:
            write_state({'state':'running','stage':name,'runner_pid':os.getpid(),
                         'child_pid':process.pid,'heartbeat_unix':time.time()})
            time.sleep(15)
    write_state({'state':'failed' if process.returncode else 'stage_complete','stage':name,
                 'exit_code':process.returncode,'heartbeat_unix':time.time()})
    if process.returncode: raise RuntimeError(f'{name} failed ({process.returncode}), see {path}')
    print(f'DONE {name}: {time.time()-start:.1f}s',flush=True)

def write_state(value):
    tmp=OUT/'run_state.json.tmp'; tmp.write_text(json.dumps(value),encoding='utf-8'); tmp.replace(OUT/'run_state.json')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--wait-for-existing-parse',action='store_true'); args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    os.environ['PYTHONIOENCODING']='utf-8'; os.environ['OMP_NUM_THREADS']='4'
    os.environ['TOKENIZERS_PARALLELISM']='false'; os.environ['HF_HUB_DISABLE_XET']='1'
    os.environ['MINERU_PROCESSING_WINDOW_SIZE']='8'
    if args.wait_for_existing_parse:
        while True:
            state=OUT/'parse_status.json'
            rows=json.loads(state.read_text(encoding='utf-8')) if state.exists() else []
            if any(not r['success'] for r in rows): raise RuntimeError('Existing parse has failures; inspect parse_status.json')
            if len(rows)==24: break
            time.sleep(5)
    else: stage('prepare','benchmark_prepare.py')
    # Restrict model access to pinned local snapshots for reproducible inference.
    os.environ['HF_HUB_OFFLINE']='1'
    stage('ingest','benchmark_ingest.py')
    stage('evaluate','benchmark_evaluate.py')
    stage('verify','benchmark_verify.py')
    write_state({'state':'complete','runner_pid':os.getpid(),'heartbeat_unix':time.time()})
    print(f'COMPLETE: {OUT / "results.md"}',flush=True)

if __name__=='__main__': main()
