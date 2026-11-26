"""Safe entrypoint for the agreed nine PDFs: never ingests the remaining PDFs."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/benchmark9'
os.environ['RAG_BENCHMARK_OUTPUT']=str(OUT)
os.environ['RAG_BENCHMARK_CONFIG']=str(ROOT/'scripts/benchmark9.json')
os.environ['PYTHONIOENCODING']='utf-8'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['OMP_NUM_THREADS']='4'
os.environ['TOKENIZERS_PARALLELISM']='false'

def state(**value):
    from benchmark_prepare import save
    save(OUT/'run_state.json',dict(value,runner_pid=os.getpid(),heartbeat_unix=time.time()))

def stage(python,name,script,args=()):
    state(state='running',stage=name)
    with (OUT/f'{name}.log').open('a',encoding='utf-8') as log:
        proc=subprocess.Popen([str(python),'-u',str(ROOT/'scripts'/script),*args],cwd=ROOT,
            stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy(),
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        while proc.poll() is None:
            state(state='running',stage=name,child_pid=proc.pid); time.sleep(10)
    if proc.returncode:
        state(state='failed',stage=name,exit_code=proc.returncode)
        raise RuntimeError(f'{name} failed; see {OUT / (name+".log")}')
    print('DONE',name,flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['prepare','status','run','report']); p.add_argument('--wait-gpu',action='store_true')
    a=p.parse_args()
    if a.action=='status':
        from benchmark_status import main as status
        status(); return
    from benchmark_subset import prepare
    prepare()
    if a.action=='prepare': return
    if a.action=='report':
        from benchmark_evaluate import build_report
        build_report(); return
    python=ROOT/'.venv-benchmark-gpu/Scripts/python.exe'
    while True:
        check=subprocess.run([str(python),'-c','import torch; assert torch.cuda.is_available(); print(torch.__version__)'],
            capture_output=True,text=True,timeout=60,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        if check.returncode==0: break
        if not a.wait_gpu: raise RuntimeError('GPU environment is not ready; see GPU install logs')
        state(state='running',stage='waiting_for_gpu_environment'); time.sleep(20)
    if not (OUT/'gpu_check.json').exists(): stage(python,'gpu_check','benchmark_gpu_check.py',['--models'])
    stage(python,'evaluate','benchmark_evaluate.py')
    stage(python,'verify','benchmark_verify.py')
    state(state='complete',stage='complete')
    print('COMPLETE',OUT/'最终测试报告.md',flush=True)

if __name__=='__main__': main()
