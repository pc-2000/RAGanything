"""Verify GPU and compare identical FP32 embedding inputs, without an LLM call."""
import argparse,json,os,time,statistics
from pathlib import Path
from benchmark_prepare import ROOT,OUT
os.environ['HF_HUB_OFFLINE']='1'

def main():
    p=argparse.ArgumentParser(); p.add_argument('--models',action='store_true'); a=p.parse_args()
    import torch
    import torchvision
    torch.set_num_threads(4)
    if not torch.cuda.is_available(): raise RuntimeError('GPU-enabled PyTorch is not working')
    x=torch.randn(64,64,device='cuda'); y=x@x; torch.cuda.synchronize()
    result={'torch':torch.__version__,'torchvision':torchvision.__version__,
        'gpu':torch.cuda.get_device_name(0),'cuda_runtime':torch.version.cuda,
        'cuda_compute_valid':bool(torch.isfinite(y).all()),'llm_requests':0}
    if a.models:
        import numpy as np
        from sentence_transformers import SentenceTransformer,CrossEncoder
        snapshots=list((ROOT/'.cache/embedding/models--BAAI--bge-m3/snapshots').glob('*'))
        model=SentenceTransformer(str(snapshots[0]),device='cpu',local_files_only=True)
        rows=json.loads((OUT/'chunks/05-03-18-political-release.json').read_text(encoding='utf-8'))
        texts=[r['content'] for r in sorted(rows,key=lambda r:r['tokens'])[::max(1,len(rows)//8)]][:8]
        model.encode(texts[:1],normalize_embeddings=True,show_progress_bar=False)
        cpu=[]
        for _ in range(3):
            start=time.perf_counter(); cv=model.encode(texts,batch_size=8,normalize_embeddings=True,show_progress_bar=False); cpu.append(time.perf_counter()-start)
        model.to('cuda'); model.encode(texts[:1],normalize_embeddings=True,show_progress_bar=False); torch.cuda.synchronize()
        gpu=[]
        for _ in range(3):
            torch.cuda.synchronize(); start=time.perf_counter()
            gv=model.encode(texts,batch_size=8,normalize_embeddings=True,show_progress_bar=False)
            torch.cuda.synchronize(); gpu.append(time.perf_counter()-start)
        difference=float(np.max(np.abs(cv-gv)))
        result['embedding_same_batch']={'batch':len(texts),'bge_tokens':[r['tokens'] for r in sorted(rows,key=lambda r:r['tokens'])[::max(1,len(rows)//8)]][:8],
            'cpu_seconds':cpu,'gpu_seconds':gpu,'median_speedup':statistics.median(cpu)/statistics.median(gpu),
            'max_absolute_vector_difference':difference,'precision':'FP32 on both devices'}
        if difference>1e-4: raise RuntimeError(f'CPU/GPU embedding mismatch: {difference}')
        del model; import gc; gc.collect(); torch.cuda.empty_cache()
        rerank=CrossEncoder(str(ROOT/'models/bge-reranker-v2-m3'),device='cuda',max_length=768,
            local_files_only=True,model_kwargs={'torch_dtype':torch.float16})
        start=time.perf_counter()
        scores=rerank.predict([('What does this report describe?',t) for t in texts[:4]],batch_size=4,show_progress_bar=False)
        torch.cuda.synchronize()
        result['reranker_gpu_smoke']={'pairs':len(scores),'seconds_including_first_inference':time.perf_counter()-start,
            'scores_finite':bool(np.isfinite(scores).all()),'precision':'float16'}
        if not np.isfinite(scores).all(): raise RuntimeError('Non-finite reranker scores')
    (OUT/'gpu_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
