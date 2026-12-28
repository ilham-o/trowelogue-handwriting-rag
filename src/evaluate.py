"""Evaluation — kept strictly outside the pipeline.

The brief mentions ``data/ground_truth`` and ``data/questions.json``. They
were NOT included in the zip we received, so this script:
  * uses them if they are present (CER/WER for extraction; keyword and
    refusal checks for answers), and
  * otherwise falls back to ``data/sample_questions.json`` — sample
    questions written by us, clearly labelled as ours — and reports that
    the official files were absent instead of pretending to measure them.

Nothing in src/extract.py, src/chunk.py, src/index.py or src/rag.py reads
any evaluation file.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .rag import RagBot, REFUSAL


def levenshtein(a: list, b: list) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def cer_wer(reference: str, hypothesis: str) -> dict:
    ref = re.sub(r"\s+", " ", reference.lower()).strip()
    hyp = re.sub(r"\s+", " ", hypothesis.lower()).strip()
    cer = levenshtein(list(ref), list(hyp)) / max(len(ref), 1)
    wer = levenshtein(ref.split(), hyp.split()) / max(len(ref.split()), 1)
    return {"cer": round(cer, 4), "wer": round(wer, 4)}


def evaluate_extraction(ground_truth_dir: Path, extracted_dir: Path) -> dict:
    """CER/WER per document, matching ground-truth files by stem."""
    results = {}
    for gt_file in sorted(ground_truth_dir.glob("*.txt")) + \
            sorted(ground_truth_dir.glob("*.md")):
        extracted = extracted_dir / f"{gt_file.stem}.md"
        if extracted.exists():
            results[gt_file.stem] = cer_wer(
                gt_file.read_text(encoding="utf-8"),
                extracted.read_text(encoding="utf-8"))
    return results


def evaluate_questions(bot: RagBot, questions: list[dict]) -> dict:
    """Each question: {question, expected_keywords?, expect_refusal?}."""
    rows = []
    for q in questions:
        answer = bot.ask(q["question"])
        if q.get("expect_refusal"):
            ok = answer.refused
        else:
            keywords = [k.lower() for k in q.get("expected_keywords", [])]
            ok = (not answer.refused) and all(
                k in answer.text.lower() for k in keywords)
        rows.append({
            "question": q["question"],
            "answer": answer.text,
            "sources": [list(s) for s in answer.sources],
            "refused": answer.refused,
            "best_score": round(answer.best_score, 4),
            "generator": answer.generator,
            "ok": ok,
        })
    passed = sum(r["ok"] for r in rows)
    return {"passed": passed, "total": len(rows), "rows": rows}


def run_evaluation(bot: RagBot, root: Path) -> dict:
    report: dict = {"official_files_present": {}}
    gt_dir = root / "data" / "ground_truth"
    questions_file = root / "data" / "questions.json"
    report["official_files_present"]["data/ground_truth"] = gt_dir.is_dir()
    report["official_files_present"]["data/questions.json"] = \
        questions_file.is_file()

    if gt_dir.is_dir():
        report["extraction_cer_wer"] = evaluate_extraction(
            gt_dir, root / "outputs" / "extracted")
    else:
        report["extraction_cer_wer"] = None
        report["extraction_note"] = (
            "data/ground_truth was not in the received zip; extraction "
            "quality is reported qualitatively in the README instead.")

    if questions_file.is_file():
        data = json.loads(questions_file.read_text(encoding="utf-8"))
        questions = data["questions"] if isinstance(data, dict) else data
        report["questions_source"] = "data/questions.json (official)"
    else:
        sample = root / "data" / "sample_questions.json"
        data = json.loads(sample.read_text(encoding="utf-8"))
        questions = data["questions"]
        report["questions_source"] = (
            "data/sample_questions.json (written by us — the official "
            "data/questions.json was not in the received zip)")
    report["answers"] = evaluate_questions(bot, questions)
    return report
