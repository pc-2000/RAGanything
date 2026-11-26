"""Network/model preflight. Never prints credentials."""
from pathlib import Path
import argparse, json, os, time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('task', choices=['api', 'reranker'])
    a = p.parse_args()
    if a.task == 'reranker':
        from huggingface_hub import snapshot_download
        path = snapshot_download('BAAI/bge-reranker-v2-m3',
            local_dir=str(ROOT / 'models/bge-reranker-v2-m3'), max_workers=2,
            allow_patterns=['*.json', '*.safetensors', 'sentencepiece.bpe.model', '*.txt'])
        print(path)
    else:
        from dotenv import dotenv_values
        from openai import OpenAI
        c = dotenv_values(ROOT / '.env')
        client = OpenAI(api_key=c.get('LLM_API_KEY') or c.get('OPENAI_API_KEY'),
            base_url=c.get('LLM_BASE_URL', 'https://api.deepseek.com'), timeout=45, max_retries=0)
        start = time.perf_counter()
        r = client.chat.completions.create(model=c['LLM_MODEL'],
            messages=[{'role':'user','content':'Reply OK.'}], max_tokens=8,
            extra_body={'thinking':{'type':'disabled'}})
        print(json.dumps({'model':r.model, 'answer':r.choices[0].message.content,
            'usage':r.usage.model_dump(), 'seconds':time.perf_counter()-start}))

if __name__ == '__main__':
    main()
