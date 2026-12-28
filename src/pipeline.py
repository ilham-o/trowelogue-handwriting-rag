"""End-to-end pipeline: extract -> chunk -> index -> ask / evaluate.

Usage:
    python -m src.pipeline extract     # OCR PDFs, build chunks + index
    python -m src.pipeline ask "What was decided about the water tank?"
    python -m src.pipeline evaluate    # writes outputs/evaluation.json
    python -m src.pipeline demo        # sample Q&A -> outputs/sample_qa.md

Set NOETIC_USE_LLM=1 to generate answers with local google/flan-t5-small
(needs transformers+torch); otherwise answers are extractive quotes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .chunk import chunk_documents
from .extract import extract_all
from .index import Index
from .rag import RagBot

ROOT = Path(__file__).resolve().parent.parent


def build_bot(force_extract: bool = False) -> tuple[RagBot, list]:
    """Build the bot, reusing outputs/chunks.json when it already exists.

    OCR is the slow step (minutes on CPU), so ask/evaluate/demo/app load the
    cached chunks; only `extract` (force_extract=True) re-runs OCR.
    """
    chunks_file = ROOT / "outputs" / "chunks.json"
    if chunks_file.is_file() and not force_extract:
        from .chunk import Chunk
        chunks = [Chunk(**c) for c in
                  json.loads(chunks_file.read_text(encoding="utf-8"))]
        return RagBot(Index.build(chunks)), []
    extracted = sorted((ROOT / "outputs" / "extracted").glob("*.md"))
    extracted = [p for p in extracted if "_p" not in p.stem]
    if extracted and not force_extract:
        # re-chunk from cached extraction (no OCR) — e.g. after tuning
        # chunk size; `extract` still forces a fresh OCR pass.
        import re
        from .extract import DocumentResult, PageResult
        docs = []
        for path in extracted:
            doc = DocumentResult(document=path.stem + ".pdf")
            parts = re.split(r"\n## Page (\d+)\n", path.read_text("utf-8"))
            for page_no, text in zip(parts[1::2], parts[2::2]):
                doc.pages.append(PageResult(doc.document, int(page_no),
                                            text.strip(), "cached", 0.0, 0))
            docs.append(doc)
        chunks = chunk_documents(docs)
        index = Index.build(chunks)
        index.save(ROOT / "outputs")
        return RagBot(index), docs
    docs = extract_all(ROOT / "data" / "pdfs", ROOT / "outputs" / "extracted")
    chunks = chunk_documents(docs)
    index = Index.build(chunks)
    index.save(ROOT / "outputs")
    return RagBot(index), docs


def cmd_extract() -> None:
    bot, docs = build_bot(force_extract=True)
    for doc in docs:
        for page in doc.pages:
            print(f"{doc.document} p{page.page}: variant={page.variant} "
                  f"words={page.n_words} mean_conf={page.mean_confidence}")
    print(f"chunks={len(bot.index.chunks)} "
          f"embedder={bot.index.embedder.name}")


def cmd_ask(question: str) -> None:
    bot, _ = build_bot()
    print(bot.ask(question).format())


def cmd_evaluate() -> None:
    from .evaluate import run_evaluation
    bot, _ = build_bot()
    report = run_evaluation(bot, ROOT)
    out = ROOT / "outputs" / "evaluation.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"questions source: {report['questions_source']}")
    print(f"passed {report['answers']['passed']}/{report['answers']['total']}")
    for row in report["answers"]["rows"]:
        mark = "OK " if row["ok"] else "FAIL"
        print(f"[{mark}] {row['question']}\n       -> {row['answer'][:160]}")
    print(f"full report: {out}")


def cmd_demo() -> None:
    bot, _ = build_bot()
    data = json.loads((ROOT / "data" / "sample_questions.json")
                      .read_text(encoding="utf-8"))
    lines = ["# Sample Q&A (questions written by us — see README)\n"]
    for q in data["questions"]:
        answer = bot.ask(q["question"])
        lines.append(f"**Q: {q['question']}**\n")
        lines.append(answer.format() + "\n")
        print(f"Q: {q['question']}\n{answer.format()}\n")
    (ROOT / "outputs" / "sample_qa.md").write_text(
        "\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "extract"
    if cmd == "extract":
        cmd_extract()
    elif cmd == "ask":
        cmd_ask(" ".join(sys.argv[2:]))
    elif cmd == "evaluate":
        cmd_evaluate()
    elif cmd == "demo":
        cmd_demo()
    else:
        raise SystemExit(f"unknown command: {cmd}")
