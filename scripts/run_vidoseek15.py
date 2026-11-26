"""Resumable stage supervisor for the isolated ViDoSeek experiment."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/vidoseek15_v1'
GPU=ROOT/'.venv-benchmark-gpu/Scripts/python.exe'
PDF_PYTHON=Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'


def state(**values):
    OUT.mkdir(parents=True,exist_ok=True)
    from benchmark_prepare import save
    save(OUT/'run_state.json',dict(values,runner_pid=os.getpid(),heartbeat_unix=time.time()))


def stage(name,args,python=GPU):
    log=OUT/f'{name}.log'
    with log.open('a',encoding='utf-8') as stream:
        proc=subprocess.Popen([str(python),'-u',*map(str,args)],cwd=ROOT,
            stdout=stream,stderr=subprocess.STDOUT,env=os.environ.copy(),
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        while proc.poll() is None:
            state(state='running',stage=name,child_pid=proc.pid)
            time.sleep(10)
    if proc.returncode:
        state(state='failed',stage=name,exit_code=proc.returncode,log=str(log))
        raise RuntimeError(f'{name} failed: {log}')
    print('DONE',name,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-existing-prepare',action='store_true')
    args=parser.parse_args()
    os.environ['PYTHONIOENCODING']='utf-8'
    if args.wait_existing_prepare:
        while True:
            path=OUT/'parse_status.json'
            statuses=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
            if len(statuses)==15 and all(r['success'] for r in statuses.values()): break
            state(state='running',stage='waiting_for_existing_prepare',parsed_documents=len(statuses))
            time.sleep(10)
    else: stage('prepare',[ROOT/'scripts/vidoseek15.py','prepare'])
    stage('render',[ROOT/'scripts/vidoseek_render.py','--source',ROOT/'datasets/ViDoSeek/subset15/documents',
                    '--output',OUT/'pages'],PDF_PYTHON)
    stage('enrich',[ROOT/'scripts/vidoseek15.py','enrich'])
    stage('vector',[ROOT/'scripts/vidoseek15.py','vector'])
    stage('graph_pilot',[ROOT/'scripts/vidoseek15.py','graph','--limit','2'])
    statuses=json.loads((OUT/'graph_ingest_status.json').read_text(encoding='utf-8'))
    manifest=json.loads((OUT/'manifest.json').read_text(encoding='utf-8'))
    chunks=json.loads((OUT/'chunk_manifest.json').read_text(encoding='utf-8'))
    done_cost=sum(r['api_cost_upper_usd'] for r in statuses.values())
    done_chunks=sum(r['chunks'] for r in statuses.values())
    projected=done_cost/max(1,done_chunks)*len(chunks)
    from benchmark_prepare import save
    save(OUT/'graph_cost_projection.json',{'pilot_documents':len(statuses),'pilot_chunks':done_chunks,
        'pilot_actual_cost_upper_usd':done_cost,'projected_all_graph_cost_upper_usd':projected,
        'note':'Projection only; density and entity merges change cost. Hard cumulative budget guard remains active.'})
    stage('graph',[ROOT/'scripts/vidoseek15.py','graph'])
    stage('evaluate',[ROOT/'scripts/vidoseek15.py','evaluate'])
    stage('verify',[ROOT/'scripts/vidoseek15.py','verify'])
    state(state='complete',stage='complete')
    print('COMPLETE',OUT/'最终测试报告.md',flush=True)


if __name__=='__main__': main()
