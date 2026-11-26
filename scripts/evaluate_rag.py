"""Run document-grounded RAG examples; heuristic checks are not accuracy scores."""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import json
import logging
from pathlib import Path
import re
import time

from ingest_files import ROOT, create_rag

SYSTEM_PROMPT = (
    "请用中文回答，只依据检索到的文档内容，不使用外部知识补全事实。"
    "证据不足时明确说明无法确定。区分不同文档和项目，不混淆它们的结果。"
    "给出简洁回答，并列出支持回答的来源文档或检索引用编号。"
)


def normalized(text):
    return re.sub(r"\s+", "", text.casefold()).replace("\\_", "_").replace("–", "-").replace("—", "-")


def assess(case, answer, context):
    matched = [any(normalized(alias) in normalized(answer) for alias in group)
               for group in case["checks"]]
    missing = [group for group, hit in zip(case["checks"], matched) if not hit]
    forbidden = bool(re.search(case.get("forbidden_regex", r"(?!)"), answer, re.I))
    source_hits = {source: source in context for source in case["sources"]}
    return {"expected_point_hits": sum(matched), "expected_point_total": len(matched),
            "missing_points": missing, "source_name_in_context": source_hits,
            "forbidden_answer_pattern": forbidden,
            "heuristic_pass": all(matched) and not forbidden}


def save_report(report, output):
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# RAG 问答测试结果", "", "关键词命中仅供筛查，不代表回答正确、忠实或引用有效。请结合保存的上下文人工复核。",
             "", "耗时包含检索和回答；重复运行可能命中模型/查询缓存，不能视为首次查询的性能基准。", ""]
    for row in report["results"]:
        lines.extend([f"## {row['id']} · {row['mode']}", "", row["question"], "",
                      f"预期：{row['reference']}", "", "### 实际回答", "", row.get("answer", row.get("error", "")), ""])
        if "assessment" in row:
            a = row["assessment"]
            lines.extend([f"要点命中：{a['expected_point_hits']}/{a['expected_point_total']}；启发式检查：{a['heuristic_pass']}；耗时：{row['seconds']} 秒", "",
                          "上下文来源名检查：" + json.dumps(a["source_name_in_context"], ensure_ascii=False), ""])
        if "baseline" in row:
            lines.extend(["### 不使用 RAG 的回答", "", row["baseline"], ""])
    (output / "results.md").write_text("\n".join(lines), encoding="utf-8")


async def evaluate(args):
    # Refuse an empty/wrong storage directory before constructing a RAG instance.
    store = args.working_dir / "vdb_chunks.json"
    if not store.is_file() or not json.loads(store.read_text(encoding="utf-8")).get("data"):
        raise ValueError("没有找到已入库的文档向量，请检查 --working-dir")
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    if args.case:
        cases = [case for case in cases if case["id"] in args.case]
    if not cases:
        raise ValueError("没有匹配的测试样例")
    rag = await create_rag(args)
    report = {"created_at": datetime.now().astimezone().isoformat(),
              "storage": str(args.working_dir.resolve()), "vlm_enhanced": args.vlm,
              "note": "预期来自本地解析文档；关键词检查不是准确率评估。上下文包含来源名不代表该来源支持结论。",
              "results": []}
    try:
        # Query-only initialization; skip the parser check, as no files are parsed.
        rag._parser_installation_checked = True
        initialized = await rag._ensure_lightrag_initialized()
        if not initialized or not initialized.get("success"):
            raise RuntimeError(f"知识库初始化失败：{initialized}")
        for mode in args.modes:
            for case in cases:
                row = {"id": case["id"], "mode": mode, "category": case["category"],
                       "question": case["question"], "reference": case["reference"]}
                start = time.perf_counter()
                try:
                    options = {"mode": mode, "top_k": 20, "chunk_top_k": 12,
                               "enable_rerank": False, "user_prompt": SYSTEM_PROMPT}
                    context = await rag.aquery(case["question"], only_need_context=True,
                                               vlm_enhanced=False, **options)
                    answer = await rag.aquery(case["question"],
                                              vlm_enhanced=args.vlm, **options)
                    if not isinstance(answer, str) or not isinstance(context, str):
                        raise TypeError("非字符串的回答或上下文")
                    row.update(answer=answer, context=context,
                               assessment=assess(case, answer, context))
                    print(f"\n【{case['id']} / {mode}】\n问题：{case['question']}\n\n回答：\n{answer}\n", flush=True)
                    if args.with_baseline:
                        row["baseline"] = await rag.llm_model_func(case["question"], system_prompt=SYSTEM_PROMPT)
                        print(f"不使用 RAG 的回答：\n{row['baseline']}\n", flush=True)
                    logging.info("%s/%s：要点 %s/%s", case["id"], mode,
                                 row["assessment"]["expected_point_hits"], row["assessment"]["expected_point_total"])
                except Exception as exc:
                    row["error"] = str(exc)
                    logging.exception("测试失败：%s", case["id"])
                row["seconds"] = round(time.perf_counter() - start, 2)
                report["results"].append(row)
                save_report(report, args.output_dir)
    finally:
        await rag.finalize_storages()
    return int(any("error" in row for row in report["results"]))


def main():
    parser = argparse.ArgumentParser(description="测试现有知识库的 RAG 问答效果（不重新入库）")
    parser.add_argument("--working-dir", type=Path, default=ROOT / "rag_storage")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output" / "rag_eval")
    parser.add_argument("--cases", type=Path, default=ROOT / "tests" / "rag_eval_cases.json")
    parser.add_argument("--case", action="append", help="仅运行指定 ID，可重复传入")
    parser.add_argument("--modes", nargs="+", choices=["mix", "hybrid", "local", "global", "naive"], default=["mix"])
    parser.add_argument("--vlm", action="store_true", help="让视觉模型读取检索到的原图")
    parser.add_argument("--with-baseline", action="store_true", help="额外调用一次不使用检索的模型作比较")
    args = parser.parse_args()
    args.parser = "mineru"
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        return asyncio.run(evaluate(args))
    except Exception as exc:
        logging.error("测试未完成：%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
