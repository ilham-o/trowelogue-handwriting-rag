# Trowelogue

Trowelogue is a chatbot for the notes of Riverbend Community Garden. It reads five scanned, handwritten PDFs (six pages, images only), turns them into searchable text, and answers questions with the document and page as the source. When the documents don't contain the answer, it says so.

It uses open-source models only, needs no paid API, and runs on a CPU.

| Measure | Result |
|---|---|
| Sample questions passed | 11 of 14 |
| Correct refusals, when the answer is not in the documents | 2 of 2 |
| Automated tests | 8 passing |
| Time to read all six pages | About 2 minutes on a CPU |

These questions were written for this project because no official set was supplied. See [Evaluation](#evaluation).

## Contents

- [Quick start](#quick-start)
- [Commands](#commands)
- [Documents](#documents)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Interface](#interface)
- [Results](#results)
- [Known limits](#known-limits)
- [Discussion questions](#discussion-questions)
- [Author](#author)

## Quick start

**1. Install the system tools.** Tesseract does the OCR, and Poppler turns PDF pages into images.

```bash
sudo apt install tesseract-ocr poppler-utils   # Debian/Ubuntu
```

**2. Install the Python packages.** The CPU version of torch is enough.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**3. Read the documents.** This runs the OCR and builds the search index.

```bash
python -m src.pipeline extract
```

**4. Ask a question.**

```bash
python -m src.pipeline ask "How much will the new solar pump cost?"
```

The correct answer is $480, from page 1 of the meeting minutes.

**5. Open the chat.**

```bash
python server.py
```

Then open http://localhost:8000 in your browser.

## Commands

| Command | What it does | Output |
|---|---|---|
| `python -m src.pipeline extract` | Runs OCR, then builds the chunks and index | `outputs/extracted/*.md`, `outputs/chunks.json` |
| `python -m src.pipeline ask "..."` | Answers one question | Terminal |
| `python -m src.pipeline evaluate` | Scores the chatbot on the test questions | `outputs/evaluation.json` |
| `python -m src.pipeline demo` | Saves sample questions and answers | `outputs/sample_qa.md` |
| `python server.py` | Starts the chat interface at http://localhost:8000 | Browser |
| `python -m unittest discover -s tests -v` | Runs the automated tests | Terminal |

### Optional settings

**Write answers with a local language model.** By default, Trowelogue quotes the documents. To use `google/flan-t5-small` instead:

```bash
NOETIC_USE_LLM=1 python -m src.pipeline ask "..."
```

**Run without torch.** If torch or sentence-transformers is missing, search switches to TF-IDF automatically. The active embedder is printed and saved in `outputs/index_meta.json`.

## Documents

| File | Content | You can ask |
|---|---|---|
| `01_meeting_minutes.pdf` | Committee decisions, two pages | What does membership cost? |
| `02_soil_lab_notes.pdf` | Soil tests for beds A to D | Which bed is too acidic? |
| `03_tool_maintenance_log.pdf` | Repairs, dates and costs | When is the next mower service due? |
| `04_volunteer_letter.pdf` | A volunteer's offer to help | When can Emma help? |
| `05_harvest_report.pdf` | Crops, weights and donations | Which crop did best? |

## How it works

```mermaid
flowchart LR
    A[Scanned PDFs] --> B[OCR]
    B --> C[Chunks]
    C --> D[Hybrid index]
    Q[Question] --> E[Retrieval]
    D --> E
    E --> F{Enough evidence?}
    F -->|Yes| G[Answer with document and page]
    F -->|No| H[Not found in the documents]
```

### 1. Extraction: `src/extract.py`

- Each page is rendered at 200 dpi and prepared in three ways: grayscale with autocontrast, Otsu binarisation, and binarisation with the ruled lines removed.
- Tesseract reads all three with `--psm 6`, which keeps the reading order of notebook pages. The version with the best confidence-weighted word count wins, so nothing is tuned by hand for each document.
- If a page's mean confidence is below 75, a `--psm 11` pass is also tried. It is only a fallback because it breaks table layout.
- Wide gaps between words become column breaks, and tables are rebuilt in Markdown.
- A small, generic dictionary fixes obvious OCR mistakes, such as `commitee` to `committee`. It never adds content, and no manual transcripts are used.

### 2. Chunking: `src/chunk.py`

- Pages are split into chunks of up to 350 characters, with one line of overlap.
- Every chunk keeps its document name and page number.
- Table rows stay with their header, so `| C | 6.8 | 28 % | good |` is never separated from `Bed | pH | Moisture | Nitrogen`.

### 3. Retrieval: `src/index.py`

- **Meaning:** cosine similarity on embeddings from `paraphrase-multilingual-MiniLM-L12-v2`.
- **Spelling:** TF-IDF on words and character groups, which still matches misread words such as "Widneeday".
- **Why both:** semantic search alone missed exact names, and the combination fixed this on the sample questions.
- **Storage:** vectors are kept in numpy. Six pages don't justify a vector database.

### 4. Answering: `src/rag.py`

Two checks run before any answer:

1. The best retrieval score must pass the threshold for the active embedder.
2. The important words of the question must appear in the retrieved text.

If either check fails, the reply is *"I could not find this in the documents."*

Otherwise, the answer quotes the best-matching lines and cites the document and page. With the optional language model, its text is accepted only if the retrieved passages support it. If they don't, the chatbot goes back to quoting. This gives less fluent answers, but it avoids invented numbers.

## Project structure

```text
.
├── server.py            Serves the design and answers /api/ask
├── requirements.txt     Python packages
├── src/
│   ├── pipeline.py      Commands: extract, ask, evaluate, demo
│   ├── extract.py       OCR and table rebuilding
│   ├── chunk.py         Splits pages into passages
│   ├── index.py         Embeddings and hybrid search
│   ├── rag.py           Evidence checks and answers
│   └── evaluate.py      Scoring
├── design/              Trowelogue interface: index.html, style.css, script.js, images/
├── assets/              Interface screenshots used in this README
├── data/                Sample questions
├── outputs/             Extracted text, chunks and results
└── tests/               Automated tests
```

## Interface

<p align="center"><img src="assets/interface-first.png" width="80%"><br><sub>First load: example questions, no answer yet</sub></p>

<table>
<tr>
<td width="50%"><img src="assets/interface.png" width="100%"><br><sub>Answered questions with cited sources</sub></td>
<td width="50%"><img src="assets/interface-refusal.png" width="100%"><br><sub>Honest refusal when the answer is not in the documents</sub></td>
</tr>
<tr>
<td width="50%"><img src="assets/interface-source.png" width="100%"><br><sub>See the page: tool maintenance log, highlighted</sub></td>
<td width="50%"><img src="assets/interface-minutes.png" width="100%"><br><sub>See the page: meeting minutes, highlighted</sub></td>
</tr>
</table>

Run it with `python server.py`, then open http://localhost:8000 in your browser.

## Results

All results were measured on a CPU. The full files are in `outputs/`.

### Text extraction

No reference text was supplied, so quality was judged by comparing the output with the page images.

| Document | Variant | Words | Mean confidence | Quality |
|---|---|---|---|---|
| Meeting minutes, p. 1 and 2 | binary | 88 + 75 | 95.0 / 95.7 | Near perfect |
| Soil lab notes | binary | 94 | 91.6 | Good, with one wrong digit |
| Tool maintenance log | gray | 88 | 89.4 | Good, with all costs correct |
| Harvest report | binary | 106 | 83.7 | Fair, with wrong digits |
| Volunteer letter | gray_psm11 | 88 | 63.7 | Poor, because of joined cursive |

<details>
<summary><strong>Known reading errors</strong></summary>

| Document | On the page | Read by OCR |
|---|---|---|
| Meeting minutes | closes at 7 pm | closes qt t pm |
| Soil lab notes | Bed C moisture 28 % | 23 % |
| Tool maintenance log | maintenance, shed | mainfenance, ched |
| Tool maintenance log | Separate Tool and Work cells | Merged in two rows |
| Volunteer letter | Wednesday, volunteer, Emma Wilson | Widneeday, votunterr, Emma Witton |
| Volunteer letter | Complete letter | Some lines missing |
| Harvest report | Total 180 kg | 480 kg |
| Harvest report | Lettuce 17 kg | 43 kg |
| Harvest report | Priya | Priva |

`microsoft/trocr-small-handwritten` was also tested on the volunteer letter. It produced fluent but wrong text, so it was not used.

</details>

### Evaluation

The brief mentions `data/ground_truth` and `data/questions.json`, but neither was in the zip received. The score therefore uses 14 questions written for this project, in `data/sample_questions.json`: 12 with an answer in the documents and 2 without. The pipeline itself never reads the evaluation files.

| Embedder | Passed |
|---|---|
| MiniLM with TF-IDF (default) | **11 of 14** |
| TF-IDF only (fallback) | 10 of 14 |

With the default embedder, 15 chunks are indexed. All three failures come from OCR. The right passage was found and cited each time:

| Question about | Why it failed |
|---|---|
| Opening hours | OCR lost the "7" in "7 pm" |
| Emma's days | The answer says "Widneeday", so the keyword check fails, although a reader would understand it |
| Total harvest | OCR read 480 kg instead of 180 kg |

If the official files are added under `data/`, `evaluate` uses them automatically. It then reports character and word error rates for each document, plus keyword and refusal checks for each question.

## Known limits

- **Wrong digits can look right.** The pipeline can't detect errors such as 180 read as 480. Check important numbers against the original page.
- **Joined cursive is weak.** Answers from the volunteer letter can be garbled even when the right passage is found.
- **The score is not official.** It uses this project's own questions, so it won't match the official 13-question score exactly.
- **Refusal thresholds need more data.** They were set on 14 questions and 15 chunks.
- **Close table cells can merge.** Columns are detected from the gaps between words.
- **OCR is English only,** although the embedding model is multilingual.
- **The local language model is weak.** `flan-t5-small` answered "Tom" to a two-part question, which is why quoting is the default.

## Discussion questions

### Which OCR errors hurt the answers most, and how can they be detected without a ground truth?

Digit errors in tables hurt most. A wrong price or pH still looks confident, and better retrieval can't fix it. Four checks would help:

- **OCR confidence:** flag uncertain words, especially numbers.
- **Checks inside the documents:** compare rows with their total. The four harvest weights add up to 180 kg, so a total of 480 kg would be flagged. Facts that appear in two documents can also be compared.
- **Plausibility:** test words against a dictionary or language model.
- **A second OCR engine:** send any disagreement to a person or a vision model.

### What would change for 10,000 documents?

- Run OCR in parallel with a job queue, and cache the page images.
- Store vectors in FAISS or pgvector, with metadata filters.
- Batch the embeddings, on a GPU if available.
- Index new documents without rebuilding everything.
- Send low-confidence pages to a stronger model or a person.
- Run a fixed set of test questions before every change.

### When is a vision model better than classic OCR?

- When the layout carries meaning, as in complex tables, forms and diagrams.
- When the handwriting is joined and OCR confidence collapses, as in the volunteer letter.
- When a page mixes text with stamps, signatures or annotations.

Vision models are slower, need more hardware, and are more likely to invent fluent text. Classic OCR should stay the first step, with only low-confidence pages sent to a vision model. The same source and evidence checks should apply to its output.

## Author

I created Trowelogue as a technical test on answering questions from handwritten documents.
