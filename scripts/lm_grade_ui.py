"""AJ's reply-grading page for the LAN dashboard (local research, 2026-11-24).

One conversation at a time from grading/grade_set.jsonl (lm_grade_set.py): the chat so far, the marked message, and
up to 6 blind replies. Each reply gets 1-5 stars and optional tags (W wrong/dumb, G generic filler, S specific/smart,
B sounds like a bot, C contradicts itself, added 2026-11-24 before any grading). Grades append to
grading/aj_grades.jsonl (latest line per reply wins), so going back and re-grading is safe. Sources (pick / try / replay / real) never reach the browser.

lan_dashboard.py serves GET /grade (page), GET /grade.js and POST /api/grade.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

TAGS = ("W", "G", "S", "B", "C")


class Grader:
    def __init__(self, folder: Path):
        self.set_path = folder / "grade_set.jsonl"
        self.grades_path = folder / "aj_grades.jsonl"
        self.lock = threading.Lock()

    def _load(self):
        convos = [json.loads(l) for l in self.set_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        grades, skipped = {}, set()
        if self.grades_path.exists():
            for line in self.grades_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("skip"):
                    skipped.add(r["id"])
                elif "rid" in r:
                    grades[r["rid"]] = r
                    skipped.discard(r["id"])
        return convos, grades, skipped

    @staticmethod
    def _done(c, grades):
        return all(r["rid"] in grades for r in c["replies"])

    def _view(self, convos, grades, skipped, index):
        done = sum(self._done(c, grades) for c in convos)
        base = {"total": len(convos), "graded": done, "skipped": len(skipped),
                "replies_graded": len(grades)}
        if index is None or not 0 <= index < len(convos):
            return {**base, "index": None}
        c = convos[index]
        return {**base, "index": index, "id": c["id"],
                "context": c["context"], "parent": c["parent"], "speaker": c["speaker"], "re": c["re"],
                "replies": [{"rid": r["rid"], "text": r["text"]} for r in c["replies"]],
                "grades": {r["rid"]: {"stars": grades[r["rid"]]["stars"], "tags": grades[r["rid"]]["tags"]}
                           for r in c["replies"] if r["rid"] in grades},
                "skipped": c["id"] in skipped}

    def _next(self, convos, grades, skipped, after=-1):
        for k in list(range(after + 1, len(convos))) + list(range(0, after + 1)):
            if not self._done(convos[k], grades) and convos[k]["id"] not in skipped:
                return k
        return None

    def handle(self, payload: dict) -> dict:
        if not self.set_path.exists():
            raise ValueError("No grading set yet.")
        action = payload.get("action")
        with self.lock:
            convos, grades, skipped = self._load()
            if action == "get":
                index = payload.get("index")
                if index is None:
                    index = self._next(convos, grades, skipped)
                if index is not None and not isinstance(index, int):
                    raise ValueError("Bad index.")
                return self._view(convos, grades, skipped, index)
            if action not in ("save", "skip"):
                raise ValueError("Unknown action.")
            index = payload.get("index")
            if not isinstance(index, int) or not 0 <= index < len(convos):
                raise ValueError("Bad index.")
            c = convos[index]
            if payload.get("id") != c["id"]:
                raise ValueError("That conversation changed; reload the page.")
            now = round(time.time())
            lines = []
            if action == "skip":
                lines.append({"id": c["id"], "skip": True, "t": now})
            else:
                rids = {r["rid"] for r in c["replies"]}
                given = payload.get("grades")
                if not isinstance(given, dict) or set(given) != rids:
                    raise ValueError("Grade every reply first.")
                for rid, g in given.items():
                    stars, tags = g.get("stars"), g.get("tags", [])
                    if stars not in (1, 2, 3, 4, 5) or not isinstance(tags, list) or not set(tags) <= set(TAGS):
                        raise ValueError("Bad grade.")
                    lines.append({"rid": rid, "id": c["id"], "stars": stars, "tags": sorted(set(tags)), "t": now})
            with self.grades_path.open("a", encoding="utf-8") as f:
                for line in lines:
                    f.write(json.dumps(line) + "\n")
            convos, grades, skipped = self._load()
            return self._view(convos, grades, skipped, self._next(convos, grades, skipped, index))


PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Grade replies</title>
<style>
:root { --bg:#f6f5f2; --panel:#ffffff; --text:#1d1d1b; --dim:#6b6a66; --border:#dedbd4; --accent:#b4572a;
        --sel:#fbeee6; --on:#b4572a; --onText:#fff; }
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) { --bg:#171716; --panel:#212120; --text:#ecebe7; --dim:#a19f99; --border:#3a3936;
        --accent:#e08a5b; --sel:#3a2a21; --on:#e08a5b; --onText:#171716; }
}
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text); font:15px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width:860px; margin:0 auto; padding:16px; }
a { color:var(--accent); }
h1 { font-size:20px; margin:0 0 4px; }
.top { display:flex; justify-content:space-between; align-items:baseline; gap:12px; flex-wrap:wrap; }
.progress { color:var(--dim); }
details.help { margin:8px 0 12px; color:var(--dim); }
details.help summary { cursor:pointer; }
details.help ul { margin:6px 0; padding-left:20px; }
.panel { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:12px 14px; margin:10px 0; }
.msg { margin:3px 0; overflow-wrap:anywhere; }
.msg .who { color:var(--dim); font-size:13px; margin-right:6px; }
.msg.marked { border-left:3px solid var(--accent); padding-left:8px; background:var(--sel); border-radius:4px; }
.task { color:var(--dim); font-size:13px; margin-top:8px; }
.reply { display:grid; grid-template-columns:26px 1fr; gap:4px 10px; padding:10px; border:1px solid var(--border);
         border-radius:10px; margin:8px 0; background:var(--panel); cursor:pointer; }
.reply.current { outline:2px solid var(--accent); outline-offset:1px; }
.reply .letter { font-weight:600; color:var(--dim); }
.reply .text { overflow-wrap:anywhere; }
.controls { grid-column:2; display:flex; gap:6px; flex-wrap:wrap; align-items:center; }
button { font:inherit; border:1px solid var(--border); background:var(--bg); color:var(--text); border-radius:8px;
         padding:5px 10px; cursor:pointer; min-width:36px; }
button.on { background:var(--on); color:var(--onText); border-color:var(--on); }
button:disabled { opacity:.5; cursor:default; }
.sep { width:10px; }
.actions { display:flex; gap:8px; flex-wrap:wrap; justify-content:space-between; margin-top:12px; }
.status { color:var(--dim); min-height:1.4em; }
.done { text-align:center; padding:30px 10px; }
</style>
<main>
  <div class="top"><h1>Grade replies</h1><span class="progress" id="progress"></span></div>
  <p><a href="/">Back to the dashboard</a></p>
  <details class="help" open>
    <summary>How to grade</summary>
    <ul>
      <li>Stars: does this reply fit as the next message here? <b>5</b> great, what a sharp member might say ·
          <b>4</b> good, natural · <b>3</b> okay, fits but bland or a bit off · <b>2</b> weak, off-topic or confused ·
          <b>1</b> bad, nonsense, broken or inappropriate.</li>
      <li>Optional tags: <b>W</b> wrong or dumb · <b>G</b> generic filler · <b>S</b> specific or smart (knows
          something) · <b>B</b> sounds like a bot · <b>C</b> contradicts itself (says yes but argues no, flips the
          stance it took earlier in the chat).</li>
      <li>Keys: <b>1-5</b> stars the highlighted reply and moves on · <b>W G S B C</b> toggle tags ·
          <b>↑ ↓</b> move · <b>Enter</b> save and next. One of the replies is the member's real reply; grade it like the rest.</li>
    </ul>
  </details>
  <div id="card"></div>
  <p class="status" id="status" role="status"></p>
</main>
<script src="/grade.js"></script>
</html>
"""

SCRIPT = r"""
const card = document.querySelector('#card');
const statusEl = document.querySelector('#status');
const progressEl = document.querySelector('#progress');
const TAGS = ['W', 'G', 'S', 'B', 'C'];
let view = null, marks = {}, current = 0;

async function call(body) {
  const res = await fetch('/api/grade', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                          body: JSON.stringify(body)});
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || 'Request failed.');
  return data;
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function show(data) {
  view = data;
  progressEl.textContent = `${data.graded} of ${data.total} conversations done` +
    (data.skipped ? ` · ${data.skipped} skipped` : '');
  card.replaceChildren();
  if (data.index === null) {
    card.append(el('div', 'panel done', 'All done. Thank you! Skipped ones can be reopened with Back.'));
    return;
  }
  marks = {};
  for (const r of data.replies) {
    const g = data.grades[r.rid];
    marks[r.rid] = g ? {stars: g.stars, tags: [...g.tags]} : {stars: null, tags: []};
  }
  current = 0;
  const chat = el('div', 'panel');
  data.context.forEach((m, k) => {
    const row = el('div', 'msg' + (k === data.parent ? ' marked' : ''));
    row.append(el('span', 'who', m.who), document.createTextNode(m.text + (m.photo ? ' [photo]' : '')));
    chat.append(row);
  });
  chat.append(el('div', 'task', `${data.speaker} replies to ${data.re}'s highlighted message. Conversation ${data.index + 1}.`));
  card.append(chat);
  data.replies.forEach((r, k) => {
    const box = el('div', 'reply');
    box.dataset.k = k;
    box.append(el('span', 'letter', 'ABCDEFGH'[k]), el('span', 'text', r.text));
    const controls = el('div', 'controls');
    for (let s = 1; s <= 5; s++) {
      const b = el('button', 'star', String(s));
      b.type = 'button';
      b.title = `${s} star${s > 1 ? 's' : ''}`;
      b.addEventListener('click', ev => { ev.stopPropagation(); current = k; setStars(s); });
      controls.append(b);
    }
    controls.append(el('span', 'sep'));
    for (const t of TAGS) {
      const b = el('button', 'tag', t);
      b.type = 'button';
      b.title = {W: 'wrong or dumb', G: 'generic filler', S: 'specific or smart', B: 'sounds like a bot', C: 'contradicts itself'}[t];
      b.addEventListener('click', ev => { ev.stopPropagation(); current = k; toggleTag(t); });
      controls.append(b);
    }
    box.append(controls);
    box.addEventListener('click', () => { current = k; paint(); });
    card.append(box);
  });
  const actions = el('div', 'actions');
  const left = el('div');
  const back = el('button', '', '← Back');
  back.type = 'button';
  back.disabled = data.index === 0;
  back.addEventListener('click', () => go(data.index - 1));
  const skip = el('button', '', 'Skip');
  skip.type = 'button';
  skip.title = 'Skip this conversation (unreadable, needs context you do not have, etc.)';
  skip.addEventListener('click', doSkip);
  left.append(back, document.createTextNode(' '), skip);
  const save = el('button', 'on', 'Save and next ⏎');
  save.type = 'button';
  save.id = 'save';
  save.addEventListener('click', doSave);
  actions.append(left, save);
  card.append(actions);
  paint();
  window.scrollTo({top: 0});
}

function paint() {
  card.querySelectorAll('.reply').forEach(box => {
    const k = Number(box.dataset.k), m = marks[view.replies[k].rid];
    box.classList.toggle('current', k === current);
    box.querySelectorAll('.star').forEach((b, i) => b.classList.toggle('on', m.stars === i + 1));
    box.querySelectorAll('.tag').forEach(b => b.classList.toggle('on', m.tags.includes(b.textContent)));
  });
  const left = view.replies.filter(r => marks[r.rid].stars === null).length;
  const save = document.querySelector('#save');
  if (save) save.disabled = left > 0;
  statusEl.textContent = left ? `${left} left to grade in this conversation.` : 'Ready: Enter saves and opens the next one.';
}

function setStars(s) {
  marks[view.replies[current].rid].stars = s;
  const next = view.replies.findIndex((r, k) => k > current && marks[r.rid].stars === null);
  if (next >= 0) current = next;
  else if (current < view.replies.length - 1) current += 1;
  paint();
}

function toggleTag(t) {
  const tags = marks[view.replies[current].rid].tags;
  const i = tags.indexOf(t);
  if (i >= 0) tags.splice(i, 1); else tags.push(t);
  paint();
}

async function go(index) {
  try { show(await call({action: 'get', index})); } catch (e) { statusEl.textContent = e.message; }
}

async function doSave() {
  if (!view || view.index === null) return;
  if (view.replies.some(r => marks[r.rid].stars === null)) return;
  try { show(await call({action: 'save', index: view.index, id: view.id, grades: marks})); }
  catch (e) { statusEl.textContent = e.message; }
}

async function doSkip() {
  try { show(await call({action: 'skip', index: view.index, id: view.id})); }
  catch (e) { statusEl.textContent = e.message; }
}

document.addEventListener('keydown', ev => {
  if (!view || view.index === null || ev.ctrlKey || ev.metaKey || ev.altKey) return;
  if (ev.target.tagName === 'BUTTON' && ev.key === 'Enter') return;
  const n = view.replies.length;
  if (/^[1-5]$/.test(ev.key)) { setStars(Number(ev.key)); ev.preventDefault(); }
  else if (TAGS.includes(ev.key.toUpperCase())) { toggleTag(ev.key.toUpperCase()); ev.preventDefault(); }
  else if (ev.key === 'ArrowDown') { current = Math.min(n - 1, current + 1); paint(); ev.preventDefault(); }
  else if (ev.key === 'ArrowUp') { current = Math.max(0, current - 1); paint(); ev.preventDefault(); }
  else if (ev.key === 'Enter') { doSave(); ev.preventDefault(); }
});

go(null);
"""
