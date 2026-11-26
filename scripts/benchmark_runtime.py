"""Shared paid-API accounting, persistent cache, local models and LightRAG adapter."""
from __future__ import annotations
import asyncio, contextvars, hashlib, json, logging, os, time
from pathlib import Path
from types import SimpleNamespace
from benchmark_prepare import ROOT, OUT, save

PHASE=contextvars.ContextVar('benchmark_phase',default='unknown')
CONFIG_PATH=Path(os.environ.get('RAG_BENCHMARK_CONFIG',str(ROOT/'scripts/benchmark24.json')))
CONFIG=json.loads(CONFIG_PATH.read_text(encoding='utf-8'))

class BudgetExceeded(RuntimeError): pass

class API:
    def __init__(self):
        from dotenv import dotenv_values
        from openai import AsyncOpenAI
        c=dotenv_values(ROOT/'.env')
        self.model=c['LLM_MODEL']; self.vision=c.get('VISION_MODEL',self.model)
        self.client=AsyncOpenAI(api_key=c.get('LLM_API_KEY') or c.get('OPENAI_API_KEY'),
            base_url=c.get('LLM_BASE_URL','https://api.deepseek.com'),timeout=180,max_retries=0)
        self.sem=asyncio.Semaphore(CONFIG['llm_concurrency']); self.lock=asyncio.Lock()
        self.cache=OUT/'api_cache'; self.cache.mkdir(parents=True,exist_ok=True)
        self.log=OUT/'api_usage.jsonl'; self.reserved=0
        self.last_call=contextvars.ContextVar('benchmark_last_api_call',default={})
        self.spent=sum(r.get('cost_upper_usd',0) for r in self.records())

    def records(self):
        if not self.log.exists(): return []
        return [json.loads(s) for s in self.log.read_text(encoding='utf-8').splitlines() if s.strip()]

    def record(self,row):
        with self.log.open('a',encoding='utf-8') as f: f.write(json.dumps(row,ensure_ascii=False)+'\n')

    async def request(self,messages,*,model=None,max_tokens=512,json_output=False):
        model=model or self.model
        payload={'model':model,'messages':messages,'max_tokens':max_tokens,'temperature':0,
                 'extra_body':{'thinking':{'type':'disabled'}}}
        if json_output: payload['response_format']={'type':'json_object'}
        key=hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        target=self.cache/f'{key}.json'
        if target.exists():
            cached=json.loads(target.read_text(encoding='utf-8'))
            self.record({'time':time.time(),'phase':PHASE.get(),'cache_hit':True,'key':key,'cost_upper_usd':0})
            self.last_call.set({'local_cache_hit':True,'provider_seconds':cached.get('seconds'),
                                'usage':cached.get('usage',{}),'key':key,'cost_upper_usd':0,
                                'original_cost_upper_usd':cached.get('cost_upper_usd')})
            return cached['content']
        # Worst-case reservation before dispatch; image bytes do not count as text tokens.
        reservation=0
        for msg in messages:
            content=msg['content']
            if isinstance(content,str): reservation+=len(content)*0.3/1e6
            else:
                for block in content:
                    reservation+=(32768 if block['type']=='image_url' else len(block.get('text','')))*0.3/1e6
        reservation+=max_tokens*1.2/1e6
        async with self.sem:
            async with self.lock:
                if self.spent+self.reserved+reservation>CONFIG['api_budget_usd']:
                    raise BudgetExceeded(f'API budget ${CONFIG["api_budget_usd"]} reached; cached work is preserved')
                self.reserved+=reservation
            try:
                for attempt in range(3):
                    start=time.perf_counter()
                    try:
                        response=await self.client.chat.completions.create(**payload)
                        usage=response.usage.model_dump()
                        hit=usage.get('prompt_cache_hit_tokens',0) or (usage.get('prompt_tokens_details') or {}).get('cached_tokens',0) or 0
                        total=usage.get('prompt_tokens',0); completion=usage.get('completion_tokens',0)
                        cost=((total-hit)*.3+hit*.006+completion*1.2)/1e6
                        self.spent+=cost
                        self.record({'time':time.time(),'phase':PHASE.get(),'cache_hit':False,
                            'key':key,'model':response.model,'usage':usage,'cost_upper_usd':cost,
                            'seconds':time.perf_counter()-start,'attempt':attempt,
                            'requested_max_tokens':payload['max_tokens'],
                            'finish_reason':response.choices[0].finish_reason})
                        text=response.choices[0].message.content or ''
                        if response.choices[0].finish_reason=='length':
                            # Dense charts can exceed the initial output allowance.
                            # Retry only incomplete output, increasing its reserved budget.
                            if attempt==2 or payload['max_tokens']>=8192:
                                raise RuntimeError('Model output still incomplete at adaptive output limit')
                            increased=min(payload['max_tokens']*2,8192)
                            extra=(increased-payload['max_tokens'])*1.2/1e6
                            async with self.lock:
                                if self.spent+self.reserved+extra>CONFIG['api_budget_usd']:
                                    raise BudgetExceeded('Budget exhausted while extending incomplete output')
                                self.reserved+=extra; reservation+=extra
                            payload['max_tokens']=increased
                            continue
                        seconds=time.perf_counter()-start
                        save(target,{'content':text,'model':response.model,'usage':usage,'seconds':seconds,'cost_upper_usd':cost})
                        self.last_call.set({'local_cache_hit':False,'provider_seconds':seconds,'usage':usage,'key':key,
                                            'cost_upper_usd':cost,'original_cost_upper_usd':cost})
                        return text
                    except Exception as e:
                        code=getattr(e,'status_code',None)
                        self.record({'time':time.time(),'phase':PHASE.get(),'key':key,
                            'error_type':type(e).__name__,'status_code':code,'attempt':attempt,'cost_upper_usd':0})
                        retry=code in {429,500,502,503,504} or type(e).__name__ in {'APIConnectionError','APITimeoutError'}
                        if not retry or attempt==2: raise
                        await asyncio.sleep(2**attempt)
            finally:
                async with self.lock: self.reserved-=reservation

    async def llm(self,prompt,system_prompt=None,history_messages=None,**kwargs):
        if PHASE.get()=='ingest_graph':
            prompt+='\nSource document, PDF pages and Section prefixes are provenance labels. Do not extract file paths or page numbers as entities merely because they appear in these labels.'
        if kwargs.pop('keyword_extraction',False):
            prompt+='\nReturn JSON with high_level_keywords and low_level_keywords, both arrays of strings.'
        messages=[]
        if system_prompt: messages.append({'role':'system','content':system_prompt})
        messages.extend(history_messages or [])
        messages.append({'role':'user','content':prompt})
        return await self.request(messages,max_tokens=min(kwargs.get('max_tokens') or CONFIG['max_extraction_tokens'],CONFIG['max_extraction_tokens']))

    async def close(self): await self.client.close()

async def create_index(api):
    import torch
    # dotenv uses override=False, so this operational device choice supersedes
    # the old CPU-only .env value without changing source/LLM/chunk settings.
    os.environ['EMBEDDING_DEVICE']='cuda' if torch.cuda.is_available() else 'cpu'
    os.environ['MAX_GLEANING']='0'
    os.environ['TOKENIZERS_PARALLELISM']='false'
    os.environ.setdefault('OMP_NUM_THREADS','4')
    from ingest_files import create_rag
    from benchmark_structure import custom_chunker
    args=SimpleNamespace(env_file=ROOT/'.env',working_dir=OUT/'storage',
                         output_dir=OUT/'mineru',parser='mineru')
    rag=await create_rag(args)
    # This adapter consumes cached MinerU blocks; it never invokes a parser here.
    rag._parser_installation_checked=True
    # LightRAG dataclasses.asdict deep-copies bound-method owners. A closure
    # avoids trying to pickle the HTTP client's locks during initialization.
    async def tracked_llm(prompt,system_prompt=None,history_messages=None,**kwargs):
        return await api.llm(prompt,system_prompt,history_messages,**kwargs)
    rag.llm_model_func=tracked_llm
    rag.lightrag_kwargs.update(chunking_func=custom_chunker,entity_extract_max_gleaning=0,
        addon_params={'language':'English'},llm_model_max_async=CONFIG['llm_concurrency'],
        vector_db_storage_cls_kwargs={'cosine_better_than_threshold':0.0})
    result=await rag._ensure_lightrag_initialized()
    if not result.get('success'): raise RuntimeError(str(result))
    return rag

def local_tokenizer():
    from transformers import AutoTokenizer
    paths=list((ROOT/'.cache/embedding/models--BAAI--bge-m3/snapshots').glob('*'))
    if not paths: raise FileNotFoundError('Cached BGE-M3 tokenizer not found')
    return AutoTokenizer.from_pretrained(str(paths[0]),local_files_only=True)

def parse_json(text):
    text=text.strip()
    if text.startswith('```'): text=text.split('\n',1)[1].rsplit('```',1)[0]
    return json.loads(text)
