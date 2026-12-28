"""Trowelogue server: her exact design, connected to the real RAG bot.

Run:
    python server.py

Then open http://localhost:8000

Standard library only. It serves the static files in ``design/`` exactly as
designed (index.html, style.css, script.js, images/) and answers
``POST /api/ask`` with ``{"question": "..."}`` using the pipeline in
``src/``. The reply keeps the shape the design expects:
``{title, text, sources: [{page, label, marks}]}``.
"""
from __future__ import annotations

import json
import mimetypes
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent
DESIGN = ROOT / "design"

# (document, page) -> page key in design/images/<key>.jpg.
# 04_volunteer_letter.pdf has no page image in the design, so it gets no
# "See the page" button; it is still named in the sources line.
PAGE_KEYS = {
    ("01_meeting_minutes.pdf", 1): "minutes1",
    ("01_meeting_minutes.pdf", 2): "minutes2",
    ("02_soil_lab_notes.pdf", 1): "soil",
    ("03_tool_maintenance_log.pdf", 1): "tools",
    ("05_harvest_report.pdf", 1): "harvest",
}
PAGE_LABELS = {
    "minutes1": "Minutes, page 1",
    "minutes2": "Minutes, page 2",
    "soil": "Soil notebook",
    "tools": "Tool log",
    "harvest": "Harvest report",
}

# Highlight marks from the original design, reused when the question is one
# of its five example questions: {page key: (label, marks)}.
# marks are [top, bottom, width %] on a page 1053 units high.
DESIGN_MARKS = {
    "why did we need a new pump?": {
        "tools": ("Tool log", [[328, 402, 72], [530, 566, 62]]),
        "minutes1": ("Minutes, item 1", [[408, 526, 56]]),
    },
    "when is the garden open?": {
        "minutes1": ("Minutes, item 2", [[612, 690, 59]]),
    },
    "what does membership cost?": {
        "minutes2": ("Minutes, item 4", [[204, 282, 56]]),
        "tools": ("Tool log", [[328, 402, 72]]),
    },
    "which crop did best?": {
        "harvest": ("Harvest report", [[246, 284, 72], [655, 692, 53]]),
    },
    "was bed b tested again?": {
        "soil": ("Soil notebook", [[612, 692, 56]]),
    },
}

NOT_FOUND = {
    "title": "I can’t find that in the notes.",
    "text": ("I only answer from the five documents. Try one of the "
             "questions below, or ask a committee member."),
    "sources": [],
}

_bot = None
_bot_lock = threading.Lock()


def get_bot():
    global _bot
    if _bot is None:
        from src.pipeline import build_bot
        _bot, _ = build_bot()
    return _bot


def answer_payload(question: str) -> dict:
    """Ask the real bot and shape the reply for the design."""
    with _bot_lock:
        answer = get_bot().ask(question)
    if answer.refused:
        return dict(NOT_FOUND)

    text = " ".join(answer.text.split())
    title, rest = text, ""
    remaining = text
    while True:
        match = re.match(r"(.+?[.!?])\s+(.*)$", remaining)
        if not match:
            break
        head, tail = match.group(1), match.group(2)
        title = head if title == text and remaining == text else f"{title} {head}"
        rest = tail
        if len(title.split()) >= 3:
            break
        remaining = tail
    cites = "; ".join(f"{doc}, page {page}" for doc, page in answer.sources)
    body = f"{rest} Sources: {cites}".strip() if cites else rest

    marks_for = DESIGN_MARKS.get(question.strip().lower(), {})
    sources = []
    seen = set()
    for doc, page in answer.sources:
        key = PAGE_KEYS.get((doc, page))
        if key is None or key in seen:
            continue
        seen.add(key)
        label, marks = marks_for.get(key, (PAGE_LABELS[key], []))
        sources.append({"page": key, "label": label, "marks": marks})
    return {"title": title, "text": body, "sources": sources}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = unquote(urlparse(self.path).path)
        if path == "/":
            path = "/index.html"
        target = (DESIGN / path.lstrip("/")).resolve()
        if DESIGN.resolve() not in target.parents and target != DESIGN.resolve():
            self.send_error(404)
            return
        if not target.is_file():
            self.send_error(404)
            return
        data = target.read_bytes()
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/ask":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
            question = str(payload.get("question", "")).strip()
        except (ValueError, json.JSONDecodeError):
            question = ""
        result = answer_payload(question) if question else dict(NOT_FOUND)
        data = json.dumps(result, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args) -> None:
        pass


def main() -> None:
    get_bot()  # build the index before the first question arrives
    server = ThreadingHTTPServer(("localhost", 8000), Handler)
    print("Trowelogue is running at http://localhost:8000")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
