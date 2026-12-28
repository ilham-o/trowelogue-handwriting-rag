# Technical test: chat with handwritten documents

**Time:** about 4 hours. **Language:** Python. **Models:** open source only, no paid API.

## Context

The Riverbend Community Garden (fictional) keeps its records by hand. You receive 5 scanned PDFs in
`data/pdfs`, 6 pages in total, written in English in five handwriting styles. The pages are images: there
is no text to copy. The committee wants to ask questions and get answers from these documents.

| File | Content |
|---|---|
| `01_meeting_minutes.pdf` | Committee decisions (2 pages) |
| `02_soil_lab_notes.pdf` | Soil test results, with a table |
| `03_tool_maintenance_log.pdf` | Repairs and costs, with a table |
| `04_volunteer_letter.pdf` | Letter in joined handwriting |
| `05_harvest_report.pdf` | Harvest figures, with a table |

## What to build

1. **Extraction.** Turn each page into text. Keep the reading order and make the tables usable.
2. **RAG pipeline.** Split the text, index it, find the right passages, and send them to an open-source LLM.
3. **Interface.** A simple chat page. Each answer shows its sources (document and page).
4. **Evaluation.** Measure the extraction against `data/ground_truth` and the answers against
   `data/questions.json`. Do not use these files inside the pipeline.

The bot must say so when the answer is not in the documents. Two of the 13 questions check this.

## What to deliver

A GitHub repository with the code, a few automated tests, and a README that explains how to run the
project, your choices, your results and the limits you know about.

## Scoring (100 points)

| Criterion | Points |
|---|---|
| Extraction quality, including tables | 25 |
| Retrieval and correct answers | 25 |
| Honest answers: sources shown, nothing invented | 15 |
| Interface | 10 |
| Clean code and tests | 15 |
| README and explanation of choices | 10 |

## Questions for the discussion

- Which OCR errors hurt the answers most, and how would you detect them without a ground truth?
- What would you change for 10,000 documents?
- When would you use a vision model instead of classic OCR?
