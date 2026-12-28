/* ---------- A. THE DOCUMENTS ---------- */
const PAGES = {
  minutes1: { title: "Meeting minutes, page 1", by: "Alice Morgan, 14 March" },
  minutes2: { title: "Meeting minutes, page 2", by: "Alice Morgan, 14 March" },
  soil:     { title: "Soil test notebook", by: "Daniel Brooks, 22 March" },
  tools:    { title: "Tool maintenance log", by: "Tom Reed, 2026" },
  harvest:  { title: "Harvest report", by: "Priya Shah, summer" }
};

/* ---------- B. QUESTIONS AND ANSWERS ----------
   words:   typing one of these words finds this answer
   sources: which page to show, and the lines to highlight
            [top, bottom, width %] on a page 1053 units high */
const ANSWERS = [
  {
    question: "Why did we need a new pump?",
    words: /pump|water|solar/i,
    title: "The old one could not be repaired again.",
    text: "Its seal was fixed on 8 February for $65, then the motor failed on 23 February. On 14 March the committee agreed to buy a solar pump for $480.",
    sources: [
      { page: "tools", label: "Tool log", marks: [[328, 402, 72], [530, 566, 62]] },
      { page: "minutes1", label: "Minutes, item 1", marks: [[408, 526, 56]] }
    ]
  },
  {
    question: "When is the garden open?",
    words: /open|hour|close|monday/i,
    title: "8 am to 7 pm, closed on Mondays.",
    text: "These hours started on 1 April.",
    sources: [{ page: "minutes1", label: "Minutes, item 2", marks: [[612, 690, 59]] }]
  },
  {
    question: "What does membership cost?",
    words: /member|fee|cost|price|student|retired/i,
    title: "$35 a year.",
    text: "It went up from $30. Students and retired members pay $20.",
    sources: [{ page: "minutes2", label: "Minutes, item 4", marks: [[204, 282, 56]] }]
  },
  {
    question: "Which crop did best?",
    words: /crop|best|harvest|tomato|carrot|bean|lettuce/i,
    title: "Tomatoes, with 86 kg from bed A.",
    text: "That is almost half of the 180 kg total. 30 kg of the tomatoes were given away.",
    sources: [{ page: "harvest", label: "Harvest report", marks: [[246, 284, 72], [655, 692, 53]] }]
  },
  {
    question: "Was bed B tested again?",
    words: /test|bed b|soil|lime|acid|\bph\b/i,
    title: "The notes don’t say.",
    text: "Daniel asked for a new test six weeks after adding lime, but no result is written in any of the five documents. He ran the first test, so he is the person to ask.",
    sources: [{ page: "soil", label: "Soil notebook", marks: [[612, 692, 56]] }]
  }
];
const NOT_FOUND = {
  title: "I can’t find that in the notes.",
  text: "I only answer from the five documents. Try one of the questions below, or ask a committee member.",
  sources: []
};

/* ---------- C. FIND AN ANSWER ----------
   To make a real AI chatbot, replace the inside of this function
   with a call to your own server. Return the same shape. */
async function findAnswer(question) {
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question })
    });
    if (!response.ok) return NOT_FOUND;
    const answer = await response.json();
    if (!answer.title || !answer.text || !Array.isArray(answer.sources)) return NOT_FOUND;
    return answer;
  } catch {
    return NOT_FOUND;
  }
}

/* ---------- D. SHOW THINGS ON SCREEN ---------- */
const $ = (id) => document.getElementById(id);
function add(parent, tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text) el.textContent = text;
  parent.append(el);
  return el;
}

function closePage() {
  $("source").hidden = true;
  document.querySelectorAll(".page-btn.on").forEach((b) => b.classList.remove("on"));
}

function openPage(source, button) {
  closePage();
  const page = PAGES[source.page];
  $("page-title").textContent = page.title;
  $("page-by").textContent = page.by;
  $("page-img").src = "images/" + source.page + ".jpg";
  $("page-img").alt = "Scan of the handwritten page: " + page.title;
  $("marks").replaceChildren();
  for (const [top, bottom, width] of source.marks) {
    const mark = add($("marks"), "div", "mark");
    mark.style.top = top / 10.53 + "%";
    mark.style.height = (bottom - top) / 10.53 + "%";
    mark.style.width = width + "%";
  }
  button.classList.add("on");
  $("source").hidden = false;
  button.scrollIntoView({ block: "nearest" });
  $("source").scrollIntoView({ block: "nearest" });
}

function showAnswer(question, answer) {
  closePage();
  add($("chat"), "p", "question", question);
  const box = add($("chat"), "div", "answer");
  add(box, "h2", "", answer.title);
  add(box, "p", "", answer.text);
  const row = add(box, "div", "row");
  for (const source of answer.sources) {
    const button = add(row, "button", "page-btn", "See the page: " + source.label);
    button.type = "button";
    button.onclick = () => openPage(source, button);
  }
  $("chat").scrollTop = $("chat").scrollHeight;
}

/* ---------- E. START ---------- */
for (const a of ANSWERS) {
  const button = add($("ideas"), "button", "idea", a.question);
  button.type = "button";
  button.onclick = async () => showAnswer(a.question, await findAnswer(a.question));
}
$("close").onclick = closePage;
$("form").onsubmit = async (event) => {
  event.preventDefault();
  const question = $("ask").value.trim();
  if (!question) return;
  $("ask").value = "";
  showAnswer(question, await findAnswer(question));
};
