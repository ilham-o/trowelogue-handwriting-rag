"""Trowelogue — Streamlit chat interface.

Design by Ilham Oufdjikh (trowelogue.zip): ink #1B2A5C, green #1F6B45,
yellow #FFDF4D, sky #C9D8E6, Atkinson Hyperlegible + Bricolage Grotesque.
Run:  streamlit run app.py
Every answer cites document + page and can show the handwritten page;
questions whose answer is not in the documents get an honest refusal.
"""
import streamlit as st

from src.pipeline import build_bot

st.set_page_config(page_title="Trowelogue — Riverbend Community Garden")

st.markdown("""
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&family=Bricolage+Grotesque:wght@600;700&display=swap">
<style>
:root { --ink:#1B2A5C; --green:#1F6B45; --yellow:#FFDF4D; --sky:#C9D8E6; --pale:#EAF0F6; --muted:#4A5680; }
.stApp { background: var(--sky); color: var(--ink);
  font-family: "Atkinson Hyperlegible", sans-serif; }
.block-container { max-width: 760px; background: #fff; min-height: 100vh;
  padding: 32px clamp(20px,4vw,56px); }
h1 { font-family: "Bricolage Grotesque", sans-serif; color: var(--ink);
  font-size: 28px; line-height: 1.1; }
.trowelogue-sub { color: var(--muted); font-size: 15px; margin-top: -8px; }
[data-testid="stChatMessage"] { background: transparent; }
.stButton button { background: var(--pale); color: var(--ink);
  border: 2px solid var(--pale); border-radius: 22px; min-height: 44px; }
.stButton button:hover { border-color: var(--ink); color: var(--ink); }
[data-testid="stChatInput"] textarea { border: 2px solid var(--ink);
  border-radius: 10px; color: var(--ink); }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="display:flex;gap:14px;align-items:center">
<svg width="48" height="48" viewBox="0 0 96 96" aria-hidden="true"><rect width="96" height="96" rx="22" fill="#1F6B45"/><path d="M28 16h40a13 13 0 0 1 13 13v26a13 13 0 0 1-13 13H46L30 82V68h-2a13 13 0 0 1-13-13V29a13 13 0 0 1 13-13z" fill="#fff"/><g transform="rotate(45 48 42)"><rect x="44" y="17" width="8" height="15" rx="4" fill="#1B2A5C"/><rect x="46" y="30" width="4" height="8" fill="#1B2A5C"/><path d="M37 37h22v8c0 9-6 14-11 20c-5-6-11-11-11-20z" fill="#1F6B45"/></g></svg>
<div><h1 style="margin:0">Trowelogue</h1><p class="trowelogue-sub" style="margin:0">Riverbend Community Garden</p></div></div>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Reading the documents (OCR + index)…")
def get_bot():
    bot, _ = build_bot()
    return bot


bot = get_bot()

PAGE_IMAGES = {
    ("01_meeting_minutes.pdf", 1): "assets/minutes1.jpg",
    ("01_meeting_minutes.pdf", 2): "assets/minutes2.jpg",
    ("02_soil_lab_notes.pdf", 1): "assets/soil.jpg",
    ("03_tool_maintenance_log.pdf", 1): "assets/tools.jpg",
    ("05_harvest_report.pdf", 1): "assets/harvest.jpg",
}

IDEAS = ["Why did we need a new pump?", "When is the garden open?",
         "What does membership cost?", "Which crop did best?",
         "Was bed B tested again?"]

if "messages" not in st.session_state:
    st.session_state.messages = []


def ask(question):
    st.session_state.messages.append({"role": "user", "content": question})
    answer = bot.ask(question)
    st.session_state.messages.append(
        {"role": "assistant", "content": answer.format(),
         "sources": [] if answer.refused else
         [(c.document, c.page) for c, _ in bot.index.search(question, top_k=2)]})


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        for doc, page in msg.get("sources", []):
            img = PAGE_IMAGES.get((doc, page))
            if img:
                with st.expander(f"See the page: {doc}, page {page}"):
                    st.image(img)

cols = st.columns(len(IDEAS))
for col, idea in zip(cols, IDEAS):
    if col.button(idea):
        ask(idea)
        st.rerun()

question = st.chat_input("Ask about the garden")
if question:
    ask(question)
    st.rerun()
