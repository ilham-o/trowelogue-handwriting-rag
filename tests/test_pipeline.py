"""Automated tests (stdlib unittest — no extra test dependency).

Run:  python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunk import chunk_page
from src.evaluate import cer_wer, levenshtein
from src.extract import apply_corrections, lines_to_markdown, words_to_lines
from src.index import Index, TfidfEmbedder
from src.rag import RagBot, REFUSAL


def make_bot() -> RagBot:
    chunks = []
    chunks += chunk_page("01_meeting_minutes.pdf", 1,
                         "We agreed to buy a new solar pump for $480.\n"
                         "Tom will order it before 28 March.")
    chunks += chunk_page("02_soil_lab_notes.pdf", 1,
                         "Bed B is too acidic. Add 2 kg of garden lime.")
    chunks += chunk_page("05_harvest_report.pdf", 1,
                         "Total harvest: 180 kg. We gave 65 kg to the "
                         "Oak Street food bank.")
    return RagBot(Index.build(chunks, embedder=TfidfEmbedder()))


class TestExtractionHelpers(unittest.TestCase):
    def test_corrections_whole_word_only(self):
        self.assertEqual(apply_corrections("teh commitee"), "the committee")
        self.assertEqual(apply_corrections("teapot"), "teapot")

    def test_numeric_confusions(self):
        self.assertEqual(apply_corrections("A 6.S and B S.2"),
                         "A 6.5 and B 5.2")
        self.assertEqual(apply_corrections("depth of IS cm"),
                         "depth of 15 cm")
        self.assertEqual(apply_corrections("cost $480"), "cost $480")
        self.assertEqual(apply_corrections("Bed B is dry"), "Bed B is dry")

    def test_table_conversion(self):
        md = lines_to_markdown([
            "Bed  pH  Moisture  Nitrogen",
            "A  6.5  31 %  good",
            "B  5.2  44 %  low",
        ])
        self.assertIn("| Bed | pH | Moisture | Nitrogen |", md)
        self.assertIn("| A | 6.5 | 31 % | good |", md)

    def test_words_to_lines_preserves_columns(self):
        words = [
            {"block": 1, "par": 1, "line": 1, "left": 0, "top": 0,
             "width": 50, "conf": 90, "text": "Bed"},
            {"block": 1, "par": 1, "line": 1, "left": 300, "top": 0,
             "width": 40, "conf": 90, "text": "pH"},
        ]
        self.assertEqual(words_to_lines(words), ["Bed  pH"])


class TestChunking(unittest.TestCase):
    def test_metadata_and_table_header_context(self):
        chunks = chunk_page("02_soil_lab_notes.pdf", 1,
                            "| Bed | pH |\n| --- | --- |\n| A | 6.5 |")
        self.assertTrue(all(c.document == "02_soil_lab_notes.pdf"
                            and c.page == 1 for c in chunks))
        self.assertTrue(any("Bed" in c.text and "6.5" in c.text
                            for c in chunks))


class TestRag(unittest.TestCase):
    def test_answer_with_citation(self):
        answer = make_bot().ask("How much will the new solar pump cost?")
        self.assertFalse(answer.refused)
        self.assertIn("480", answer.text)
        self.assertIn(("01_meeting_minutes.pdf", 1), answer.sources)
        self.assertIn("Sources:", answer.format())

    def test_refusal_when_not_in_documents(self):
        answer = make_bot().ask("What is the wifi password of the shed?")
        self.assertTrue(answer.refused)
        self.assertEqual(answer.text, REFUSAL)
        self.assertEqual(answer.sources, [])


class TestEvaluation(unittest.TestCase):
    def test_levenshtein_and_cer_wer(self):
        self.assertEqual(levenshtein(list("abc"), list("abd")), 1)
        scores = cer_wer("the pump costs 480", "the pump costs 480")
        self.assertEqual(scores, {"cer": 0.0, "wer": 0.0})


if __name__ == "__main__":
    unittest.main()
