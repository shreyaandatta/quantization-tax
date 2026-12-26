"""Check data/support_parallel.csv one question at a time, at http://127.0.0.1:8765

.venv/bin/python src/review.py [--file COPY.csv]
Every action is saved to the file at once. Only a person's click or keypress sets checked=yes.
"""

import argparse
import csv
import json
import os
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 8765
COLUMNS = ["id", "passage_id", "hinglish", "english", "devanagari", "checked"]
TEXTS = ("hinglish", "english", "devanagari")
lock = threading.Lock()
deleted = []  # (index, row), newest last; Undo works until the server stops


class Refused(Exception):
    pass


def read():
    with FILE.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if reader.fieldnames != COLUMNS or any(None in r or None in r.values() for r in rows):
        raise Refused(f"{FILE.name} does not have the expected columns. Ask Claude to look at it.")
    return rows


def write(rows):
    """Write a temporary file beside the real one, then swap it in, so a crash cannot leave half a file."""
    tmp = FILE.with_name(FILE.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    shutil.copymode(FILE, tmp)
    os.replace(tmp, FILE)


def state():
    path = ROOT / "data/review_notes.json"
    notes = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    rows = [{**r, "note": notes.get(r["id"], "")} for r in read()]
    return {"rows": sorted(rows, key=lambda r: not r["note"]), "undo": len(deleted)}


def act(body):
    """The file is re-read each time, so edits made elsewhere are kept. Returns the row to show, if any."""
    rows = read()
    if body["action"] == "undo":
        if not deleted:
            raise Refused("There is nothing to undo.")
        index, row = deleted[-1]
        rows.insert(index, row)
        write(rows)
        deleted.pop()
        return row["id"]
    index = next((i for i, r in enumerate(rows) if r["id"] == body["id"]), None)
    if index is None or any(rows[index][k] != body["seen"][k] for k in TEXTS):
        raise Refused("This question changed in the file. Nothing was saved. Please read it again.")
    row = rows[index]
    if body["action"] == "delete":
        write(rows[:index] + rows[index + 1:])
        deleted.append((index, row))
        return None
    if body["action"] == "fix":
        for k in ("english", "devanagari"):
            row[k] = " ".join(body[k].split())
            if not row[k]:
                raise Refused("English and Devanagari cannot be empty. Nothing was saved.")
    elif body["action"] != "ok":
        raise Refused("Unknown action.")
    row["checked"] = "yes"
    write(rows)
    return None


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Check the questions</title>
<style>
body{font:20px/1.45 system-ui,sans-serif;max-width:820px;margin:32px auto;padding:0 20px;color:#1b1b1b;background:#fff}
#top{display:flex;justify-content:space-between;color:#555}
#note{background:#fff0c2;border-left:6px solid #c98a00;padding:12px 16px;margin:16px 0}
#error{background:#fde3e0;border-left:6px solid #b3261e;padding:12px 16px;margin:16px 0}
label{display:block;margin-top:22px;color:#555;font-size:17px}
.text{font-size:32px;line-height:1.4;overflow-wrap:anywhere}
textarea{font:28px/1.4 system-ui,sans-serif;width:100%;box-sizing:border-box;padding:8px}
.bar{display:flex;flex-wrap:wrap;gap:12px;margin-top:32px}
button{font:inherit;padding:12px 20px;border:2px solid #666;border-radius:8px;background:#fff;color:inherit;cursor:pointer}
button:disabled{opacity:.4;cursor:default}
.main{background:#146c2e;border-color:#146c2e;color:#fff}
.gap{margin-left:auto}
[hidden]{display:none!important}
</style>
<div id="error" role="alert" hidden></div>
<main id="card" hidden>
 <div id="top"><span id="count"></span><span id="status"></span></div>
 <p>Do all three ask the same thing, in words a real person would type?</p>
 <div id="note" hidden></div>
 <label>Hinglish</label><div class="text" id="hinglish" lang="hi-Latn"></div>
 <label for="e_english">English</label><div class="text" id="english"></div>
 <textarea id="e_english" rows="2" hidden></textarea>
 <label for="e_devanagari">Devanagari</label><div class="text" id="devanagari" lang="hi"></div>
 <textarea id="e_devanagari" rows="2" lang="hi" hidden></textarea>
 <div class="bar" id="view">
  <button class="main" id="ok">Looks right (Enter)</button><button id="fix">Fix (F)</button>
  <button id="delete">Delete row</button><button id="back" class="gap">Back</button>
 </div>
 <div class="bar" id="edit" hidden>
  <button class="main" id="save">Save</button><button id="cancel">Cancel</button>
 </div>
</main>
<main id="done" hidden><h1>All done</h1><p id="total"></p><p>Tell Claude you have finished checking.</p>
 <button id="last">Back</button></main>
<div class="bar"><button id="undo" hidden>Undo delete</button></div>
<script>
const $ = id => document.getElementById(id);
let rows = [], undo = 0, at = -1, editing = false, busy = false, shownAt = 0;
const row = () => rows[at];

function nextUnchecked(from) {
  for (let i = 0; i < rows.length; i++) {
    const j = (from + i) % rows.length;
    if (rows[j].checked !== "yes") return j;
  }
  return -1;
}
function show(index) {
  at = index; editing = false; draw(); shownAt = performance.now();
  if (document.activeElement) document.activeElement.blur();
  scrollTo(0, 0);
}
function draw() {
  const r = row();
  $("card").hidden = !r; $("done").hidden = !!r;
  $("undo").hidden = !undo || editing;
  if (!r) {
    $("total").textContent = rows.length + " questions checked and saved.";
    $("last").hidden = !rows.length;
    return;
  }
  $("count").textContent = (at + 1) + " of " + rows.length;
  $("status").textContent = (r.checked === "yes" ? "Already checked \\u00b7 " : "") + r.id;
  $("note").hidden = !r.note; $("note").textContent = "Note: " + r.note;
  $("hinglish").textContent = r.hinglish;
  for (const k of ["english", "devanagari"]) {
    $(k).textContent = r[k]; $(k).hidden = editing; $("e_" + k).hidden = !editing;
  }
  $("view").hidden = editing; $("edit").hidden = !editing; $("back").disabled = at === 0;
}
function fail(text) { $("error").textContent = text; $("error").hidden = !text; }

async function load(options) {
  const res = await fetch(options ? "/act" : "/state", options);
  const data = await res.json();
  if (data.rows) { rows = data.rows; undo = data.undo; }
  return data;
}
async function act(action, extra) {
  // The pause stops a double click or double Enter from answering a question nobody has read yet.
  if (busy || performance.now() - shownAt < 400) return;
  busy = true;
  const from = at, r = row();
  try {
    const data = await load({method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action, id: r && r.id, seen: r, ...extra})});
    fail(data.error || "");
    if (data.error) {
      if (editing) return;  // keep what was typed
      const same = r ? rows.findIndex(x => x.id === r.id) : -1;
      show(same >= 0 ? same : nextUnchecked(0));
    } else if (data.show) show(rows.findIndex(x => x.id === data.show));
    else show(nextUnchecked(action === "delete" ? from : from + 1));
  } catch (e) {
    fail("Not saved: the review program is not running. Ask Claude to start it, then reload this page.");
  } finally { busy = false; }
}
function edit() {
  if (busy) return;
  editing = true; draw();
  $("e_english").value = row().english; $("e_devanagari").value = row().devanagari;
  $("e_english").focus();
}
$("ok").onclick = () => act("ok");
$("fix").onclick = edit;
$("delete").onclick = () => act("delete");
$("undo").onclick = () => act("undo");
$("save").onclick = () => act("fix", {english: $("e_english").value, devanagari: $("e_devanagari").value});
$("cancel").onclick = () => { fail(""); show(at); };
$("back").onclick = () => { if (!busy) { fail(""); show(at - 1); } };
$("last").onclick = () => { if (!busy) show(rows.length - 1); };

document.addEventListener("keydown", e => {
  const inText = e.target.tagName === "TEXTAREA";
  if (e.key === "Enter" && (e.repeat || (inText && !e.isComposing))) { e.preventDefault(); return; }
  if (editing) { if (e.key === "Escape" && !e.isComposing && !busy) $("cancel").onclick(); return; }
  if (e.repeat || e.metaKey || e.ctrlKey || e.altKey || !row()) return;
  if (e.key === "Enter" && e.target.tagName !== "BUTTON") { e.preventDefault(); act("ok"); }
  if (e.key.toLowerCase() === "f") { e.preventDefault(); edit(); }
});
load().then(d => { fail(d.error || ""); if (!d.error) show(nextUnchecked(0)); })
      .catch(() => fail("Could not load the questions."));
</script></html>"""


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, content, kind="application/json"):
        data = (content if isinstance(content, str) else json.dumps(content)).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        """Refuse other websites: they cannot send this Host, or JSON without a preflight."""
        ok = self.headers.get("Host") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")
        if not ok:
            self.reply(403, {"error": "Local use only."})
        return ok

    def do_GET(self):
        if not self.local():
            return
        if self.path == "/":
            self.reply(200, PAGE, "text/html")
        elif self.path == "/state":
            self.respond(lambda: None)
        else:
            self.reply(404, {"error": "Not found."})

    def do_POST(self):
        if not self.local():
            return
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path != "/act" or self.headers.get("Content-Type") != "application/json":
            self.reply(400, {"error": "Bad request."})
            return
        self.respond(lambda: act(json.loads(body)))

    def respond(self, action):
        with lock:
            error = show = None
            try:
                show = action()
            except Refused as e:
                error = str(e)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
                error = f"Nothing was saved ({type(e).__name__}: {e})."
            try:
                out = state()
            except (Refused, OSError, ValueError) as e:
                out, error = {}, error or str(e)
        self.reply(409 if error else 200, {**out, "error": error, "show": show})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path, default=ROOT / "data/support_parallel.csv")
    FILE = parser.parse_args().file.resolve()
    read()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Checking {FILE.name} at http://127.0.0.1:{PORT} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
