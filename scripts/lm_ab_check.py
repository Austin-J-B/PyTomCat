"""Blind this-or-that check between two models on the gold prompts (AJ's round check).

  prepare --name round1 --a OLD.pt --b NEW.pt   -> cache/tomcat_lm/ab_check/round1.sqlite3
  serve   --name round1                         -> http://192.168.50.52:8768 (LAN only)
  results --name round1                         -> tally by model (printed; the page stays blind)

Each card shows one conversation and one plain sample from each model (no best-of-N), sides
randomised. Choices: left better, right better, both fine, both bad. Prompts: the 30 locked gold
prompts plus 10 others, all from the quiz split no model trained on. CPU only.
"""
import argparse
import hashlib
import html
import json
import os
import sqlite3
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address, ip_network
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j

GOLD = j.PRIVATE / "gold_review" / "labels.sqlite3"
DIR = j.PRIVATE / "ab_check"
CHOICES = ("a", "b", "both_good", "both_bad")


def h(text):
    return int(hashlib.sha256(text.encode()).hexdigest(), 16)


def db(name):
    DIR.mkdir(exist_ok=True)
    c = sqlite3.connect(DIR / f"{name}.sqlite3", check_same_thread=False)
    c.row_factory = sqlite3.Row
    c.executescript("""
      create table if not exists cards (card_id integer primary key, prompt_id text unique, channel text,
        context_json text, parent integer, left_text text, right_text text, left_model text, right_model text);
      create table if not exists votes (vote_id integer primary key, card_id integer, choice text, created_at text);
    """)
    return c


def prepare(args):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    import lm_gold_prepare as gp
    g = sqlite3.connect(GOLD)
    g.row_factory = sqlite3.Row
    prompts = [dict(r) for r in g.execute("select * from prompts order by prompt_id")]
    locked = [p for p in prompts if p["locked_eval"]]
    others = sorted((p for p in prompts if not p["locked_eval"]), key=lambda p: h("ab|" + p["prompt_id"]))
    chosen = locked + others[:args.extra]
    out = db(args.name)
    if out.execute("select count(*) from cards").fetchone()[0]:
        raise SystemExit(f"{args.name} already has cards; pick a new --name")
    samplers = {"a": gp.Sampler(Path(args.a), j.CORPUS / "tokenizer_6000.json", args.threads),
                "b": gp.Sampler(Path(args.b), j.CORPUS / "tokenizer_6000.json", args.threads)}
    rows = []
    for n, p in enumerate(chosen, 1):
        item = {"id": p["prompt_id"], "year": p["year"], "channel": p["channel"],
                "context": json.loads(p["context_json"]), "parent": p["parent"], "speaker": p["speaker"], "re": p["re"]}
        item = samplers["a"].fits(item) or item
        texts = {}
        for side, s in samplers.items():
            got, _ = s.sample(item, seed=h(f"{args.name}|{side}|{p['prompt_id']}") % (1 << 31))
            texts[side] = got[0]["text"] if got else None
        if not texts["a"] or not texts["b"] or texts["a"].strip().lower() == texts["b"].strip().lower():
            print(f"skip {p['prompt_id']}: {'same reply' if texts['a'] and texts['b'] else 'no reply'}", flush=True)
            continue
        flip = h("side|" + p["prompt_id"]) % 2
        left, right = ("b", "a") if flip else ("a", "b")
        rows.append((p["prompt_id"], p["channel"], json.dumps(item["context"], ensure_ascii=False), item["parent"],
                     texts[left], texts[right], left, right))
        print(f"{n}/{len(chosen)}", flush=True)
    order = sorted(rows, key=lambda r: h("order|" + r[0]))
    out.executemany("insert into cards (prompt_id, channel, context_json, parent, left_text, right_text, left_model,"
                    " right_model) values (?,?,?,?,?,?,?,?)", order)
    out.execute("create table if not exists meta (key text primary key, value text)")
    out.execute("insert or replace into meta values ('models', ?)", (json.dumps({"a": args.a, "b": args.b}),))
    out.commit()
    print(f"{len(order)} cards -> {DIR / (args.name + '.sqlite3')}")


def tally(c):
    latest = {}
    for r in c.execute("select card_id, choice from votes order by vote_id"):
        latest[r["card_id"]] = r["choice"]
    t = {"a": 0, "b": 0, "both_good": 0, "both_bad": 0}
    for r in c.execute("select card_id, left_model, right_model from cards"):
        v = latest.get(r["card_id"])
        if v in ("a", "b"):
            t[r["left_model"] if v == "a" else r["right_model"]] += 1
        elif v:
            t[v] += 1
    return t, len(latest)


def results(args):
    c = db(args.name)
    t, voted = tally(c)
    total = c.execute("select count(*) from cards").fetchone()[0]
    models = json.loads(c.execute("select value from meta where key='models'").fetchone()[0])
    print(f"{voted}/{total} cards voted")
    print(f"  A ({models['a']}): {t['a']}\n  B ({models['b']}): {t['b']}\n  both fine: {t['both_good']}"
          f"\n  both bad: {t['both_bad']}")
    if t["a"] + t["b"]:
        print(f"  B wins {t['b'] / (t['a'] + t['b']):.0%} of decided cards")


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><meta name="color-scheme" content="light dark">
<title>This or That</title><style>
:root{--bg:#f6f7f9;--panel:#fff;--text:#16202a;--dim:#5b6874;--border:#d5dbe1;--accent:#2f6fb2;--parent:#fff4d6;--pick:#1f8a4c;--on:#fff}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0f151c;--panel:#18212b;--text:#e6edf3;--dim:#9aa7b4;--border:#2c3845;--accent:#6aa8e8;--parent:#3a3216;--pick:#2fa565;--on:#0f151c}}
:root[data-theme="dark"]{--bg:#0f151c;--panel:#18212b;--text:#e6edf3;--dim:#9aa7b4;--border:#2c3845;--accent:#6aa8e8;--parent:#3a3216;--pick:#2fa565;--on:#0f151c}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:16px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:720px;margin:0 auto;padding:12px 16px 40px}h1{font-size:20px;margin:4px 0}
.help,.where,.status{color:var(--dim);font-size:14px}.convo,.opt{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:8px 10px}
.msg{padding:5px 8px;border-radius:8px;white-space:pre-wrap;overflow-wrap:anywhere}.msg.parent{background:var(--parent)}
.who{font-weight:600;color:var(--accent);margin-right:6px}.ask{font-weight:600;margin:14px 0 6px}
.opts{display:grid;grid-template-columns:1fr 1fr;gap:10px}@media(max-width:520px){.opts{grid-template-columns:1fr}}
.opt{font-size:17px;white-space:pre-wrap;overflow-wrap:anywhere;min-height:64px}.lab{font-size:12px;color:var(--dim);display:block}
.btns{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:10px}
button{font:inherit;color:var(--text);background:var(--panel);border:1px solid var(--border);border-radius:10px;min-height:52px;padding:8px 12px;cursor:pointer;font-weight:600}
button[aria-pressed="true"]{background:var(--pick);border-color:var(--pick);color:var(--on)}button:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
.nav{display:flex;gap:8px;margin-top:14px}.nav button{flex:1;font-weight:400}progress{width:100%;height:8px}
</style></head><body><main><h1>This or that</h1>
<p class="help">Which reply fits the conversation better (the highlighted message is the one being replied to)? Keys: 1 left, 2 right, 3 both fine, 4 both bad.</p>
<div class="status" id="count">Loading…</div><progress id="bar" value="0" max="1"></progress>
<div id="card" hidden><p class="where" id="where"></p><div class="convo" id="convo"></div>
<p class="ask">Reply:</p><div class="opts"><div class="opt"><span class="lab">Left</span><span id="left"></span></div>
<div class="opt"><span class="lab">Right</span><span id="right"></span></div></div>
<div class="btns"><button data-c="a">1 · Left better</button><button data-c="b">2 · Right better</button>
<button data-c="both_good">3 · Both fine</button><button data-c="both_bad">4 · Both bad</button></div>
<div class="nav"><button id="back">&larr; Back</button><button id="next">Next &rarr;</button></div></div>
<p class="status" id="status" role="alert"></p></main><script>
let cards=[],i=0;const $=id=>document.getElementById(id);
function esc(s){const d=document.createElement('div');d.textContent=s;return d.innerHTML}
function show(){const c=cards[i];if(!c){$('card').hidden=true;return}$('card').hidden=false;
const done=cards.filter(x=>x.choice).length;$('count').textContent=`Card ${i+1} of ${cards.length} · ${done} done`;$('bar').max=cards.length;$('bar').value=done;
$('where').textContent='#'+c.channel;$('convo').innerHTML=c.context.map((m,k)=>`<div class="msg${k===c.parent?' parent':''}"><span class="who">Member ${m.s}</span>${m.re?'<span class="who">↪ '+m.re+'</span>':''}${esc(m.text||'')}${m.img||m.photo?' [image]':''}</div>`).join('');
$('left').textContent=c.left;$('right').textContent=c.right;
document.querySelectorAll('[data-c]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.c===c.choice)))}
async function vote(ch){const c=cards[i];$('status').textContent='';try{const r=await fetch('/vote',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({card_id:c.card_id,choice:ch})});
if(!r.ok)throw new Error(await r.text());c.choice=ch;const n=cards.findIndex((x,k)=>k>i&&!x.choice);i=n>=0?n:Math.min(i+1,cards.length-1);show();
if(cards.every(x=>x.choice))$('status').textContent='All done, thank you!'}catch(e){$('status').textContent='Not saved: '+e.message}}
document.querySelectorAll('[data-c]').forEach(b=>b.onclick=()=>vote(b.dataset.c));
$('back').onclick=()=>{i=Math.max(0,i-1);show()};$('next').onclick=()=>{i=Math.min(cards.length-1,i+1);show()};
document.addEventListener('keydown',e=>{const m={'1':'a','2':'b','3':'both_good','4':'both_bad'}[e.key];if(m&&cards[i])vote(m)});
fetch('/cards').then(r=>r.json()).then(d=>{cards=d;const n=cards.findIndex(x=>!x.choice);i=n>=0?n:0;show()}).catch(e=>$('status').textContent='Could not load: '+e.message);
</script></body></html>"""


def serve(args):
    c = db(args.name)
    lan = ip_network(args.lan)
    expected = f"{args.host}:{args.port}"

    class H(BaseHTTPRequestHandler):
        def ok_ip(self):
            return ip_address(self.client_address[0]) in lan or self.client_address[0] == "127.0.0.1"

        def send(self, code, body, kind="application/json"):
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if not self.ok_ip():
                return self.send(403, '"forbidden"')
            if self.path == "/":
                return self.send(200, PAGE, "text/html")
            if self.path == "/cards":
                latest = {}
                for r in c.execute("select card_id, choice from votes order by vote_id"):
                    latest[r["card_id"]] = r["choice"]
                rows = [{"card_id": r["card_id"], "channel": r["channel"], "context": json.loads(r["context_json"]),
                         "parent": r["parent"], "left": r["left_text"], "right": r["right_text"],
                         "choice": latest.get(r["card_id"])}
                        for r in c.execute("select * from cards order by card_id")]
                return self.send(200, json.dumps(rows, ensure_ascii=False))
            self.send(404, '"not found"')

        def do_POST(self):
            origin = self.headers.get("Origin")
            if not self.ok_ip() or self.headers.get("Host") != expected or (origin and origin != f"http://{expected}"):
                return self.send(403, '"forbidden"')
            if self.path != "/vote":
                return self.send(404, '"not found"')
            try:
                body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 4096)))
                card, choice = int(body["card_id"]), body["choice"]
                assert choice in CHOICES and c.execute("select 1 from cards where card_id=?", (card,)).fetchone()
            except Exception:
                return self.send(400, '"bad vote"')
            c.execute("insert into votes (card_id, choice, created_at) values (?,?,?)",
                      (card, choice, time.strftime("%Y-%m-%dT%H:%M:%S%z")))
            c.commit()
            self.send(200, '"ok"')

        def log_message(self, *a):
            pass

    print(f"http://{expected}/", flush=True)
    ThreadingHTTPServer((args.host, args.port), H).serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--name", required=True)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--extra", type=int, default=10)
    p.add_argument("--threads", type=int, default=6)
    s = sub.add_parser("serve")
    s.add_argument("--name", required=True)
    s.add_argument("--host", default="192.168.50.52")
    s.add_argument("--port", type=int, default=8768)
    s.add_argument("--lan", default="192.168.50.0/24")
    r = sub.add_parser("results")
    r.add_argument("--name", required=True)
    args = ap.parse_args()
    {"prepare": prepare, "serve": serve, "results": results}[args.cmd](args)


if __name__ == "__main__":
    main()
