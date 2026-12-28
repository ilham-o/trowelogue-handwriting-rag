"""Grounded question answering over the retrieved chunks.

Honesty rules (the "nothing invented" criterion):
  * If the best retrieval score is below the embedder's threshold, or the
    question's content words barely appear in the retrieved text, the bot
    refuses: "I could not find this in the documents."
  * Generation uses the open-source ``google/flan-t5-small`` model locally
    when transformers+torch are available; its output is accepted only if
    its content words are supported by the retrieved context. Otherwise an
    extractive answer (the best-matching lines, quoted from the documents)
    is returned. Either way the answer is traceable to cited sources.
  * Every answer carries its sources as (document, page).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from .chunk import Chunk
from .index import Index, tokenize

REFUSAL = "I could not find this in the documents."
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "what", "which", "who",
    "when", "where", "how", "many", "much", "did", "does", "do", "in", "on",
    "of", "to", "for", "and", "or", "at", "by", "with", "from", "it", "this",
    "that", "there", "any", "about", "tell", "me", "please", "give",
}


@dataclass
class Answer:
    text: str
    sources: list[tuple[str, int]] = field(default_factory=list)
    refused: bool = False
    best_score: float = 0.0
    generator: str = "extractive"

    def format(self) -> str:
        if self.refused:
            return self.text
        cites = "; ".join(f"{doc}, page {page}" for doc, page in self.sources)
        return f"{self.text}\n\nSources: {cites}"


_SYNONYMS = {"kilograms": "kg", "kilogram": "kg", "kilos": "kg",
             "costs": "cost", "price": "cost"}


def _stem(word: str) -> str:
    word = _SYNONYMS.get(word, word)
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def content_words(text: str) -> set[str]:
    return {_stem(t) for t in tokenize(text)
            if t not in STOPWORDS and len(t) > 2}


def _stemmed_tokens(text: str) -> set[str]:
    return {_stem(t) for t in tokenize(text)}


def _supported(answer: str, context: str) -> bool:
    """True if most content words of the answer occur in the context."""
    words = content_words(answer)
    if not words:
        return False
    ctx = _stemmed_tokens(context)
    return len(words & ctx) / len(words) >= 0.7


class FlanT5Generator:
    """Local open-source LLM generation (google/flan-t5-small, CPU)."""

    name = "google/flan-t5-small (local)"

    def __init__(self, model_name: str = "google/flan-t5-small") -> None:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    def generate(self, question: str, context: str) -> str:
        prompt = (
            "Answer the question using only the context. "
            "If the answer is not in the context, say: "
            f"{REFUSAL}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
        )
        inputs = self.tokenizer(prompt, return_tensors="pt",
                                truncation=True, max_length=1024)
        output = self.model.generate(**inputs, max_new_tokens=120,
                                     num_beams=4)
        return self.tokenizer.decode(output[0], skip_special_tokens=True).strip()


def _extractive_answer(question: str,
                       hits: list[tuple[Chunk, float]]
                       ) -> tuple[str, list[tuple[str, int]]]:
    """Quote the lines from the top chunks that best match the question.

    Table rows are scored together with their header (a row alone rarely
    contains the question's words), and the line following the best match
    is included because handwritten sentences wrap across lines.
    """
    q_words = content_words(question)
    # also match single letters/digits from the question (bed C, bed B…)
    q_short = {t for t in tokenize(question) if len(t) <= 2 and t not in STOPWORDS}
    scored = []  # (score, order, text, next_line, chunk)
    order = 0
    for chunk, score in hits:
        lines = [ln.strip() for ln in chunk.text.splitlines() if ln.strip()]
        header = None
        for i, line in enumerate(lines):
            if set(line) <= set("|- "):
                continue
            is_row = line.startswith("|")
            if is_row and header is None:
                header = line
                continue
            scoring_text = f"{header} {line}" if is_row and header else line
            if not is_row:
                header = None
            overlap = len(q_words & _stemmed_tokens(scoring_text))
            overlap += 0.5 * len(q_short & set(tokenize(line)))
            if overlap:
                nxt = lines[i + 1].strip(" |") if i + 1 < len(lines) else ""
                scored.append((overlap + score, order,
                               line.strip(" |"), nxt, chunk))
            order += 1
    if not scored:
        c = hits[0][0]
        return c.text.splitlines()[0].strip(" |"), [(c.document, c.page)]
    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen: list[str] = []
    used: list[tuple[str, int]] = []
    for _, _, line, nxt, chunk in scored:
        if line not in chosen:
            chosen.append(line)
            cite = (chunk.document, chunk.page)
            if cite not in used:
                used.append(cite)
        if len(chosen) == 1 and nxt and nxt not in chosen \
                and not nxt.startswith("|"):
            chosen.append(nxt)  # wrapped-sentence continuation
        if len(chosen) >= 3:
            break
    return " ".join(chosen[:3]), used


class RagBot:
    def __init__(self, index: Index, generator=None, top_k: int = 4):
        self.index = index
        self.top_k = top_k
        self.generator = generator  # None -> extractive only
        if generator is None and os.environ.get("NOETIC_USE_LLM") == "1":
            try:
                self.generator = FlanT5Generator()
            except Exception:
                self.generator = None

    def _weighted_coverage(self, question: str, context: str) -> float:
        """IDF-weighted share of question content words present in context.

        A missing rare word ("tractor", "wifi") weighs more than a missing
        common one, so questions about things the documents never mention
        are refused even when generic words match.
        """
        q_words = content_words(question)
        if not q_words:
            return 0.0
        present = _stemmed_tokens(context)
        lexical = self.index.lexical
        max_idf = float(lexical.idf.max()) if lexical.idf is not None else 1.0

        def weight(word: str) -> float:
            idx = lexical.vocab.get(word)
            return float(lexical.idf[idx]) if idx is not None else max_idf

        total = sum(weight(w) for w in q_words)
        covered = sum(weight(w) for w in q_words if w in present)
        return covered / total if total else 0.0

    def ask(self, question: str) -> Answer:
        hits = self.index.search(question, top_k=self.top_k)
        if not hits:
            return Answer(REFUSAL, refused=True)
        best_chunk, best_score = hits[0]
        threshold = self.index.embedder.refusal_threshold
        context = "\n\n".join(c.text for c, _ in hits)
        coverage = self._weighted_coverage(question, context)
        if best_score < threshold or coverage < 0.34:
            return Answer(REFUSAL, refused=True, best_score=best_score)

        # candidate pool: hits reasonably close to the best one. Citations
        # are narrowed below to the chunks the answer actually came from.
        kept = [(c, s) for c, s in hits if s >= best_score - 0.15]
        sources: list[tuple[str, int]] = []
        for chunk, _ in kept:
            cite = (chunk.document, chunk.page)
            if cite not in sources:
                sources.append(cite)

        if self.generator is not None:
            kept_context = "\n\n".join(c.text for c, _ in kept)
            try:
                generated = self.generator.generate(question, kept_context)
            except Exception:
                generated = ""
            if generated and REFUSAL.lower() not in generated.lower() \
                    and _supported(generated, kept_context):
                return Answer(generated, sources=sources,
                              best_score=best_score,
                              generator=self.generator.name)
        text, used = _extractive_answer(question, kept)
        return Answer(text, sources=used or sources,
                      best_score=best_score, generator="extractive")
