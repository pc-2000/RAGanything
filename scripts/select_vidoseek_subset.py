"""Select a reproducible, budget-limited diagnostic subset; never call an LLM.

Run with a Python environment containing pypdf. Gold QA stays outside documents/.
Selection uses document size and annotation categories, never system predictions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from pypdf import PdfReader

SEED = 20261020
TARGET_SOURCE = {"text": .15, "table": .25, "chart": .20, "2d_layout": .40}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def summarize(rows):
    sources, hops = Counter(), Counter()
    for row in rows:
        sources.update(row["sources"])
        hops.update(row["hops"])
    return {"documents": len(rows), "pages": sum(r["pages"] for r in rows),
            "questions": sum(r["questions"] for r in rows),
            "source_types": dict(sources), "query_types": dict(hops)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inventory", type=Path,
                        help="Optional previously scanned inventory; PDF counts are rechecked.")
    parser.add_argument("--draws", type=int, default=50000)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing subset: {output}")
    annotation_data = json.loads(args.annotations.read_text(encoding="utf-8"))
    examples = annotation_data["examples"]
    by_doc = defaultdict(list)
    for question in examples:
        by_doc[question["meta_info"]["file_name"]].append(question)
    files = sorted(source.glob("*.pdf"))
    if args.inventory:
        inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
        if {r["file"] for r in inventory} != {p.name for p in files}:
            raise ValueError("Inventory does not match current source files")
    else:
        inventory = []
        for path in files:
            try:
                pdf = PdfReader(path)
                text = " ".join(pdf.pages[i].extract_text() or ""
                                for i in range(min(2, len(pdf.pages))))
                questions = by_doc[path.name]
                inventory.append({"file": path.name, "pages": len(pdf.pages),
                    "bytes": path.stat().st_size, "title": text[:700],
                    "native_text_first2_chars": len(text.strip()),
                    "questions": len(questions),
                    "sources": dict(Counter(q["meta_info"]["source_type"] for q in questions)),
                    "hops": dict(Counter(q["meta_info"]["query_type"] for q in questions))})
            except Exception as exc:
                inventory.append({"file": path.name, "error": str(exc)})
    eligible = []
    for row in inventory:
        if row.get("error") or not 12 <= row["pages"] <= 24 or row["questions"] < 3:
            continue
        # A range check is not proof of the dataset's physical/printed page convention.
        refs = [p for q in by_doc[row["file"]] for p in q["meta_info"]["reference_page"]]
        if refs and all(isinstance(p, int) and 1 <= p <= row["pages"] for p in refs):
            eligible.append(row)
    eligible.sort(key=lambda row: row["file"])
    rng = random.Random(SEED)
    best = None
    for _ in range(args.draws):
        sample = rng.sample(eligible, 15)
        summary = summarize(sample)
        n, pages = summary["questions"], summary["pages"]
        if not 240 <= pages <= 300 or n < 60:
            continue
        counts = summary["source_types"]
        if any(counts.get(k, 0) < v for k, v in
               {"text": 6, "table": 10, "chart": 8, "2d_layout": 20}.items()):
            continue
        multi = summary["query_types"].get("multi_hop", 0) / n
        if not .35 <= multi <= .60:
            continue
        # Deliberately balanced diagnostic set, not a representative official score.
        score = sum((counts.get(k, 0) / n - target) ** 2
                    for k, target in TARGET_SOURCE.items())
        score += .5 * (multi - .45) ** 2
        score += .01 * ((pages - 270) / 30) ** 2
        names = tuple(sorted(r["file"] for r in sample))
        key = (score, names)
        if best is None or key < best[0]:
            best = (key, sample, summary)
    if best is None:
        raise SystemExit("No subset satisfies the predeclared constraints")
    _, selected, summary = best
    selected = sorted(selected, key=lambda r: r["file"])
    selected_names = {r["file"] for r in selected}
    qa = [q for q in examples if q["meta_info"]["file_name"] in selected_names]
    assert len(qa) == summary["questions"]
    for row in selected:
        path = source / row["file"]
        if len(PdfReader(path).pages) != row["pages"]:
            raise ValueError(f"Stale page count for {path}")
        row["sha256"] = digest(path)
        row["source_path"] = str(path)
        row["title_excerpt"] = " ".join(row["title"].split())[:240]
    if len({r["sha256"] for r in selected}) != 15:
        raise ValueError("Duplicate PDF content selected")
    documents = output / "documents"
    evaluation = output / "evaluation"
    documents.mkdir(parents=True)
    evaluation.mkdir()
    for row in selected:
        target = documents / row["file"]
        shutil.copy2(source / row["file"], target)
        if digest(target) != row["sha256"]:
            raise IOError(f"Copy verification failed: {target}")
    def save(path, value):
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save(evaluation / "questions.json", {"examples": qa})
    save(output / "inventory.json", inventory)
    save(output / "selection.json", {
        "status": "selected_only_not_ingested_or_evaluated", "seed": SEED,
        "draws": args.draws, "source_directory": str(source),
        "annotation_path": str(args.annotations.resolve()),
        "annotation_sha256": digest(args.annotations),
        "source_summary": summarize([r for r in inventory if "error" not in r]),
        "eligible_documents": len(eligible), "summary": summary,
        "policy": {"documents": 15, "document_pages": [12, 24],
            "total_pages": [240, 300], "minimum_questions": 60,
            "target_source_proportions": TARGET_SOURCE, "target_multi_hop_proportion": .45,
            "uses_reference_answers_or_predictions_for_selection": False,
            "note": "Category-balanced diagnostic subset, not an official/full benchmark score. "
                    "Reference pages are preserved without conversion; physical page alignment "
                    "must be verified before scoring. No dev/test QA split assigned yet."},
        "documents": selected})
    with (output / "documents.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "title_excerpt", "pages", "questions", "text", "table",
                         "chart", "2d_layout", "single_hop", "multi_hop", "sha256"])
        for r in selected:
            writer.writerow([r["file"], r["title_excerpt"], r["pages"], r["questions"],
                *[r["sources"].get(k, 0) for k in ["text", "table", "chart", "2d_layout"]],
                *[r["hops"].get(k, 0) for k in ["single_hop", "multi_hop"]], r["sha256"]])
    lines = ["# ViDoSeek 15份PDF诊断子集", "",
        f"共{summary['documents']}份PDF、{summary['pages']}页、{summary['questions']}道原始标注题。",
        "", "当前仅完成筛选和复制，未入库、未执行模型推理、没有API费用。原始文件未修改。",
        "", "## 筛选原则", "",
        "固定随机种子20261020，在满足页数、题量和类型覆盖约束的候选组合中，选择最接近目标比例的组合。",
        "每份12—24页，总计240—300页；至少60道题，包含文字、表格、图表、布局及单跳/多跳。",
        "目标证据比例：文字15%、表格25%、图表20%、布局40%；多跳目标45%。",
        "这是为诊断不同能力而适当提高非布局题比例的子集，不保持官方题型分布。",
        "选择依据仅为页数和标注类别，不依据标准答案内容或系统成绩，也不保证涵盖全部主题。",
        "没有按答案筛掉任何已选文档的问题；所选文档的全部标注均保留。",
        "", "## 文件用途", "",
        "- documents/：仅放待入库PDF，保持原始文件名，便于与标注关联。",
        "- evaluation/questions.json：保留原始examples结构的标准问答，禁止作为知识内容入库。",
        "- documents.csv：可用Excel查看的文件名、主题摘录、页数、题型清单。",
        "- selection.json：筛选规则、随机种子、来源和SHA-256校验值。",
        "- inventory.json：全部本地PDF的初步元数据清单。",
        "", "## 后续评测边界", "",
        "用户问题直接用于全库检索，不把标注中的file_name/reference_page/答案提供给系统。",
        "保留15份文档的全部页面，非证据页面自然构成干扰项。",
        "标准证据页码当前只检查数值范围，尚需核实与PDF物理页的对应，禁止未经核对直接评分。",
        "尚未划分开发/测试问题；后续需在调参前冻结，按文档内容分组并防止重复文档泄漏。",
        "", "## 类型统计", "", "```json", json.dumps(summary, ensure_ascii=False, indent=2), "```", ""]
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"output": str(output), **summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
