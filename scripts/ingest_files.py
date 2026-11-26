"""Ingest files through RAGAnything into local LightRAG storage.

Run from any directory: python scripts/ingest_files.py
Preview inputs without dependencies or API calls: --dry-run
Copy scripts/ingest.env.example to .env and configure model credentials first.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LOG = logging.getLogger("ingest")


def arguments():
    parser = argparse.ArgumentParser(description="将 files 中的文档入库到 RAGAnything")
    parser.add_argument("--input-dir", type=Path, default=ROOT / "files")
    parser.add_argument("--working-dir", type=Path, default=ROOT / "rag_storage")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output" / "ingest")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--parser", choices=["mineru", "docling", "paddleocr"], default="mineru")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


async def create_rag(args):
    """Build the shared model/storage configuration without inserting documents."""
    try:
        from dotenv import load_dotenv

        load_dotenv(args.env_file, override=False)
        libreoffice_dir = os.getenv("LIBREOFFICE_DIR")
        if libreoffice_dir:
            if not Path(libreoffice_dir).is_dir():
                raise ValueError("LIBREOFFICE_DIR 指向的目录不存在")
            os.environ["PATH"] = libreoffice_dir + os.pathsep + os.environ.get("PATH", "")
    except ImportError as exc:
        raise RuntimeError("缺少依赖，请先执行 pip install -r scripts/requirements-ingest.txt") from exc

    def setting(name, fallback=None):
        value = os.getenv(name) or fallback
        if not value:
            raise ValueError(f"请在 {args.env_file} 或环境变量中设置 {name}")
        return value

    common_key = os.getenv("OPENAI_API_KEY")
    common_url = os.getenv("OPENAI_BASE_URL")
    llm_key = setting("LLM_API_KEY", common_key)
    llm_url = os.getenv("LLM_BASE_URL") or common_url
    llm_model = setting("LLM_MODEL")
    vision_key = setting("VISION_API_KEY", llm_key)
    vision_url = os.getenv("VISION_BASE_URL") or llm_url
    vision_model = setting("VISION_MODEL")
    embed_model = setting("EMBEDDING_MODEL")
    embed_dim = int(setting("EMBEDDING_DIM"))
    if embed_dim <= 0:
        raise ValueError("EMBEDDING_DIM 必须为正整数且与模型实际输出维度一致")

    try:
        from lightrag.llm.openai import openai_complete_if_cache
        from lightrag.utils import EmbeddingFunc
        from raganything import RAGAnything, RAGAnythingConfig
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("缺少依赖，请先执行 pip install -r scripts/requirements-ingest.txt") from exc

    thinking = os.getenv("DEEPSEEK_THINKING", "disabled").strip().lower()
    if thinking not in {"enabled", "disabled"}:
        raise ValueError("DEEPSEEK_THINKING 只能为 enabled 或 disabled")

    def request_options(kwargs):
        options = dict(kwargs)
        extra_body = dict(options.pop("extra_body", {}) or {})
        extra_body.setdefault("thinking", {"type": thinking})
        options["extra_body"] = extra_body
        return options

    async def llm(prompt, system_prompt=None, history_messages=None, **kwargs):
        # DeepSeek rejects the OpenAI JSON-schema response_format used by
        # LightRAG's keyword_extraction shortcut. Its query parser accepts JSON
        # text, so request that through ordinary chat completions instead.
        if kwargs.pop("keyword_extraction", False):
            kwargs.pop("response_format", None)
            prompt += '\n仅返回 JSON 对象，包含 high_level_keywords 和 low_level_keywords 两个字符串数组，不输出解释。'
        return await openai_complete_if_cache(
            llm_model, prompt, system_prompt=system_prompt,
            history_messages=history_messages or [], api_key=llm_key,
            base_url=llm_url, **request_options(kwargs),
        )

    async def vision(prompt, system_prompt=None, history_messages=None,
                     image_data=None, messages=None, **kwargs):
        if messages is not None or image_data:
            if messages is None:
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.extend(history_messages or [])
                image_url = image_data if image_data.startswith("data:") else f"data:image/jpeg;base64,{image_data}"
                messages.append({"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ]})
            return await openai_complete_if_cache(
                vision_model, "", messages=messages, api_key=vision_key,
                base_url=vision_url, **request_options(kwargs),
            )
        return await openai_complete_if_cache(
            vision_model, prompt, system_prompt=system_prompt,
            history_messages=history_messages or [], api_key=vision_key,
            base_url=vision_url, **request_options(kwargs),
        )

    embedding_model = None
    embedding_lock = asyncio.Lock()
    embedding_batch_size = int(os.getenv("EMBEDDING_BATCH_SIZE", "8"))
    if embedding_batch_size <= 0:
        raise ValueError("EMBEDDING_BATCH_SIZE 必须为正整数")

    async def embed(texts, **kwargs):
        # Serialize local inference and move CPU work off the event loop.
        nonlocal embedding_model
        async with embedding_lock:
            if embedding_model is None:
                LOG.info("加载本地 Embedding 模型：%s", embed_model)
                embedding_model = await asyncio.to_thread(
                    SentenceTransformer, embed_model,
                    device=os.getenv("EMBEDDING_DEVICE", "cpu"),
                    cache_folder=str(ROOT / ".cache" / "embedding"),
                    trust_remote_code=False,
                )
            actual_dim = embedding_model.get_sentence_embedding_dimension()
            if actual_dim != embed_dim:
                raise ValueError(f"Embedding 实际维度 {actual_dim} 与 EMBEDDING_DIM={embed_dim} 不一致")
            return await asyncio.to_thread(
                embedding_model.encode, list(texts),
                batch_size=embedding_batch_size, normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False,
            )

    # Downloads and cold model initialization must happen outside LightRAG's
    # timed embedding workers. Fail here before writing any document state.
    await embed(["初始化向量模型"])

    rag = RAGAnything(
        config=RAGAnythingConfig(
            working_dir=str(args.working_dir.resolve()),
            parser_output_dir=str(args.output_dir.resolve()),
            parser=args.parser, parse_method="auto", use_full_path=True,
            enable_image_processing=True, enable_table_processing=True,
            enable_equation_processing=True, max_concurrent_files=1,
        ),
        llm_model_func=llm, vision_model_func=vision,
        embedding_func=EmbeddingFunc(
            embedding_dim=embed_dim,
            max_token_size=int(os.getenv("EMBEDDING_MAX_TOKEN_SIZE", "8192")),
            func=embed,
        ),
        lightrag_kwargs={
            "vector_storage": "NanoVectorDBStorage",
            "kv_storage": "JsonKVStorage",
            "graph_storage": "NetworkXStorage",
            "doc_status_storage": "JsonDocStatusStorage",
            "addon_params": {"language": "Chinese"},
            "llm_model_name": llm_model,
            "llm_model_max_async": 4,
            "embedding_func_max_async": 1,
            "embedding_batch_num": embedding_batch_size,
            "default_embedding_timeout": 600,
            "default_llm_timeout": 180,
        },
    )
    return rag


async def ingest(args, files):
    rag = await create_rag(args)
    results = []
    try:
        if not rag.check_parser_installation():
            raise RuntimeError(f"解析器 {args.parser} 未正确安装")
        if args.parser == "mineru" and any(p.suffix.lower() == ".docx" for p in files):
            from raganything.parser import Parser

            if not any(shutil.which(candidate) or Path(candidate).is_file()
                       for candidate in Parser._libreoffice_command_candidates()):
                raise RuntimeError("MinerU 解析 DOCX 需要安装 LibreOffice")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for index, path in enumerate(files, 1):
            LOG.info("[%s/%s] 开始入库：%s", index, len(files), path.name)
            try:
                await rag.process_document_complete(
                    file_path=str(path), output_dir=str(args.output_dir.resolve()),
                    parse_method="auto", lang="ch",
                    backend=os.getenv("MINERU_BACKEND", "pipeline"),
                )
                results.append({"file": str(path), "success": True})
                LOG.info("完成：%s", path.name)
            except Exception as exc:
                LOG.exception("入库失败：%s", path.name)
                results.append({"file": str(path), "success": False, "error": str(exc)})
            (args.output_dir / "ingest_report.json").write_text(
                json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8",
            )
    finally:
        await rag.finalize_storages()
    failed = sum(not row["success"] for row in results)
    LOG.info("入库结束：成功 %s，失败 %s；存储目录：%s", len(results) - failed, failed, args.working_dir)
    return 1 if failed else 0


def main():
    args = arguments()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if not args.input_dir.is_dir():
        LOG.error("输入目录不存在：%s", args.input_dir)
        return 1
    files = sorted(p.resolve() for p in args.input_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in {".pdf", ".docx"})
    if not files:
        LOG.error("输入目录中没有 PDF 或 DOCX：%s", args.input_dir)
        return 1
    if args.dry_run:
        for path in files:
            print(path)
        print(f"共 {len(files)} 份文档；向量存储：NanoVectorDBStorage；目录：{args.working_dir}")
        return 0
    try:
        return asyncio.run(ingest(args, files))
    except Exception as exc:
        LOG.error("入库未完成：%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
