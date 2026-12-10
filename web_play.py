"""Play Connect Four against a strategy in the browser (local server, stdlib only)."""

from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

from connect_four_core import (
    Board,
    Strategy,
    drop_token,
    is_draw,
    legal_moves,
    new_board,
    winner,
)


class _Game:
    """One in-memory game: a human seat versus a strategy."""

    def __init__(
        self,
        strategy_factory: Callable[[int], Strategy],
        label: str,
        human_player: int,
        seed: int,
    ) -> None:
        self.strategy_factory = strategy_factory
        self.label = label
        self.seed = seed
        self.games_started = 0
        self.lock = threading.Lock()
        self.reset(human_player)

    def reset(self, human_player: int) -> None:
        self.human = human_player
        self.ai = 3 - human_player
        self.board: Board = new_board()
        self.turn = 1
        self.last: dict | None = None
        self.moves: list[dict] = []
        self.winner: int | None = None
        self.draw = False
        self.strategy = self.strategy_factory(self.seed + self.games_started)
        self.games_started += 1
        if self.turn == self.ai:
            self._ai_move()

    @property
    def over(self) -> bool:
        return self.winner is not None or self.draw

    def _apply(self, column: int, player: int) -> None:
        updated = drop_token(self.board, column, player)
        row = next(
            r
            for r in range(len(updated))
            if self.board[r][column] != updated[r][column]
        )
        self.board = updated
        self.last = {"row": row, "column": column, "player": player}
        self.moves.append(dict(self.last))
        self.winner = winner(self.board)
        self.draw = self.winner is None and is_draw(self.board)
        self.turn = 3 - player

    def _ai_move(self) -> None:
        column = self.strategy(self.board, self.ai)
        self._apply(column, self.ai)

    def human_move(self, column: int) -> str | None:
        if self.over:
            return "The game is over."
        if self.turn != self.human:
            return "Not your turn."
        if column not in legal_moves(self.board):
            return "That column is full."
        self._apply(column, self.human)
        if not self.over:
            self._ai_move()
        return None

    def snapshot(self, error: str | None = None) -> dict:
        return {
            "board": [list(row) for row in self.board],
            "turn": self.turn,
            "human": self.human,
            "label": self.label,
            "last": self.last,
            "moves": self.moves,
            "winner": self.winner,
            "draw": self.draw,
            "over": self.over,
            "legal": [] if self.over else list(legal_moves(self.board)),
            "error": error,
        }


def serve(
    strategy_factory: Callable[[int], Strategy],
    strategy_label: str,
    human_player: int = 1,
    seed: int = 0,
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    """Start the local server and block until Ctrl+C."""
    game = _Game(strategy_factory, strategy_label, human_player, seed)
    page = _PAGE.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:  # keep the terminal quiet
            pass

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: dict, status: int = 200) -> None:
            self._send(status, json.dumps(payload).encode(), "application/json")

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            elif self.path == "/api/state":
                with game.lock:
                    self._json(game.snapshot())
            else:
                self._send(404, b"Not found", "text/plain")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._json({"error": "Bad JSON"}, 400)
                return
            with game.lock:
                if self.path == "/api/move":
                    column = data.get("column")
                    if type(column) is not int:
                        self._json(game.snapshot("Invalid column."), 400)
                        return
                    self._json(game.snapshot(game.human_move(column)))
                elif self.path == "/api/new":
                    player = data.get("human_player", game.human)
                    game.reset(player if player in (1, 2) else game.human)
                    self._json(game.snapshot())
                else:
                    self._send(404, b"Not found", "text/plain")

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Connect Four is running at {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Connect Four</title>
<style>
:root {
  color-scheme: dark;
  --page: #0a1020; --text: #eef4ff; --muted: #9aabc4;
  --red: #ff626b; --yellow: #ffd166;
  --gap: clamp(5px, 1.2vw, 10px);
  --pad: clamp(8px, 2vw, 16px);
}
* { box-sizing: border-box; }
body {
  margin: 0; min-height: 100vh; color: var(--text);
  background:
    radial-gradient(ellipse at 18% 0%, #193263 0, transparent 38rem),
    radial-gradient(ellipse at 100% 80%, #182a47 0, transparent 34rem),
    var(--page);
  font: 15px/1.5 Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
}
button, select { font: inherit; }
.page { width: min(640px, calc(100% - 24px)); margin: 0 auto; padding: 32px 0 48px; }
.eyebrow { color: #8eb6ff; font-size: 12px; font-weight: 800; letter-spacing: .16em; text-transform: uppercase; }
h1 { margin: 6px 0 20px; font-size: clamp(28px, 6vw, 42px); letter-spacing: -.04em; line-height: 1.05; }
.panel { border: 1px solid #263653; border-radius: 20px; background: linear-gradient(145deg, #142039, #10192b); box-shadow: 0 22px 60px #0005; padding: clamp(14px, 3vw, 24px); }
.status { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 14px; min-height: 28px; }
.status-text { display: flex; gap: 10px; align-items: center; font-weight: 750; font-size: 17px; }
.dot { width: 14px; height: 14px; border-radius: 50%; flex: none; }
.dot.p1 { background: var(--red); } .dot.p2 { background: var(--yellow); }
.dot.thinking { animation: pulse .9s ease-in-out infinite; }
@keyframes pulse { 50% { transform: scale(1.5); opacity: .5; } }
.count { color: var(--muted); font-size: 13px; font-variant-numeric: tabular-nums; }
.banner { margin: 0 0 14px; padding: 12px 14px; border-radius: 12px; border: 1px solid #314561; background: #0e192c; font-weight: 750; font-size: 18px; display: none; }
.banner.show { display: block; }

.board-wrap { padding: 10px 10px 12px; border-radius: 16px; background: #0a1324; border: 1px solid #263653; }
.ghost-row { display: grid; grid-template-columns: repeat(7, minmax(0, 1fr)); gap: var(--gap); padding: 0 var(--pad) 8px; }
.slot { aspect-ratio: 1; display: grid; place-items: center; }
.board { display: grid; grid-template-columns: repeat(7, minmax(0, 1fr)); gap: var(--gap); padding: var(--pad); border-radius: 12px; background: linear-gradient(145deg, #3479ed, #1d51af); box-shadow: inset 0 2px 6px #ffffff20, 0 12px 28px #0004; }
.col { display: grid; gap: var(--gap); grid-template-rows: repeat(6, auto); align-content: start; border-radius: 10px; cursor: default; transition: background .12s, box-shadow .12s; }
.col.playable { cursor: pointer; }
.col.playable:hover { background: #ffffff1c; }
.col.scan { background: #ffffff2e; box-shadow: 0 0 0 2px #ffffff55; }
.cell { aspect-ratio: 1; border-radius: 50%; background: #0b1426; box-shadow: inset 0 5px 9px #0009, 0 1px 0 #ffffff35; display: grid; place-items: center; }
.disc { position: relative; width: 82%; aspect-ratio: 1; border-radius: 50%; }
.disc.p1 { background: radial-gradient(circle at 34% 28%, #ffb1a6, #ff626b 42%, #c93049 100%); box-shadow: inset -4px -6px 9px #740d2780; }
.disc.p2 { background: radial-gradient(circle at 34% 28%, #fff0a8, #ffd166 45%, #e69b32 100%); box-shadow: inset -4px -6px 9px #92521470; }
.disc.falling { z-index: 5; }
.disc.ghost { width: 82%; opacity: .6; animation: bob .45s ease-in-out infinite alternate; }
.disc.ghost.lock { opacity: 1; animation: lock .35s ease-out; }
@keyframes bob { to { transform: translateY(-7%); } }
@keyframes lock { 0% { transform: scale(1); } 45% { transform: scale(1.22); } 100% { transform: scale(1); } }
.disc.win { outline: 3px solid #fff; outline-offset: 2px; animation: glow .8s ease-in-out infinite alternate; }
@keyframes glow { to { filter: brightness(1.4); } }

.toast { min-height: 22px; margin-top: 10px; color: #ffb4b9; font-size: 13px; }
.controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 8px; }
.controls button, .controls select { min-height: 40px; padding: 0 14px; color: var(--text); border: 1px solid #344763; border-radius: 10px; background: #1a2942; cursor: pointer; }
.controls button:hover:not(:disabled) { background: #263b5d; }
.controls button:disabled, .controls select:disabled { opacity: .45; cursor: not-allowed; }
.controls .primary { border-color: #4a8dff; background: #2867d2; font-weight: 750; }
.controls .primary:hover:not(:disabled) { background: #3478ec; }
.controls label { display: flex; gap: 8px; align-items: center; color: var(--muted); font-size: 13px; }
button:focus-visible, select:focus-visible, .col:focus-visible { outline: 3px solid #8eb6ff; outline-offset: 2px; }
</style>
</head>
<body>
<main class="page">
  <div class="eyebrow">Connect Four</div>
  <h1 id="title">You vs strategy</h1>
  <section class="panel">
    <div id="banner" class="banner" role="status"></div>
    <div class="status">
      <div class="status-text"><span id="dot" class="dot p1"></span><span id="statusText">Loading…</span></div>
      <div id="count" class="count"></div>
    </div>
    <div class="board-wrap">
      <div id="ghostRow" class="ghost-row" aria-hidden="true"></div>
      <div id="board" class="board" aria-label="Connect Four board"></div>
    </div>
    <div id="toast" class="toast" aria-live="polite"></div>
    <div class="controls">
      <button id="newButton" class="primary" type="button">New game</button>
      <label>You play
        <select id="seat">
          <option value="1">first (red)</option>
          <option value="2">second (yellow)</option>
        </select>
      </label>
      <label><input id="anim" type="checkbox" checked> Animations</label>
    </div>
  </section>
</main>
<script>
const ROWS = 6, COLS = 7, STEP_MS = 115;
const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const animating = () => $("anim").checked;
const emptyBoard = () => Array.from({length: ROWS}, () => Array(COLS).fill(0));

let state = null;        // last state confirmed by the server
let local = emptyBoard(); // what is currently drawn on screen
let busy = false;        // true while animations / requests are running
let shown = 0;           // number of moves already drawn
const cells = Array.from({length: ROWS}, () => []);
const slots = [], cols = [];
const ghost = document.createElement("span");

const THINK_MS = 250;
const thinkMs = () => THINK_MS;
const myTurn = () => !busy && state && !state.over && state.turn === state.human;
const landingRow = (c) => { for (let r = ROWS - 1; r >= 0; r--) if (!local[r][c]) return r; return -1; };
const legalCols = () => [...Array(COLS).keys()].filter((c) => !local[0][c]);

async function api(path, body) {
  try {
    const res = await fetch(path, body === undefined ? {} : {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)
    });
    return await res.json();
  } catch (err) {
    return {error: "Cannot reach the game server."};
  }
}

function build() {
  for (let c = 0; c < COLS; c++) {
    const slot = document.createElement("div");
    slot.className = "slot";
    $("ghostRow").append(slot);
    slots.push(slot);

    const col = document.createElement("div");
    col.className = "col";
    col.tabIndex = 0;
    col.setAttribute("role", "button");
    col.setAttribute("aria-label", "Drop in column " + (c + 1));
    col.addEventListener("click", () => play(c));
    col.addEventListener("mouseenter", () => hover(c));
    col.addEventListener("mouseleave", unhover);
    col.addEventListener("focus", () => hover(c));
    col.addEventListener("blur", unhover);
    col.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); play(c); }
    });
    for (let r = 0; r < ROWS; r++) {
      const cell = document.createElement("div");
      cell.className = "cell";
      col.append(cell);
      cells[r][c] = cell;
    }
    $("board").append(col);
    cols.push(col);
  }
}

function makeDisc(p) {
  const d = document.createElement("span");
  d.className = "disc p" + p;
  return d;
}

function drawBoard(board) {
  local = board.map((row) => row.slice());
  for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
    cells[r][c].replaceChildren(...(local[r][c] ? [makeDisc(local[r][c])] : []));
  }
}

function winningCells(board) {
  const dirs = [[0, 1], [1, 0], [1, 1], [1, -1]];
  for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
    const p = board[r][c];
    if (!p) continue;
    for (const [dr, dc] of dirs) {
      const line = [[r, c]];
      for (let k = 1; k < 4; k++) {
        const rr = r + dr * k, cc = c + dc * k;
        if (rr < 0 || rr >= ROWS || cc < 0 || cc >= COLS || board[rr][cc] !== p) break;
        line.push([rr, cc]);
      }
      if (line.length === 4) return line;
    }
  }
  return [];
}

/* ---- ghost disc above the board ---- */
function showGhost(c, p, locked) {
  slots[c].append(ghost);
  ghost.className = "disc ghost p" + p + (locked ? " lock" : "");
}
function hideGhost() {
  ghost.remove();
  cols.forEach((el) => el.classList.remove("scan"));
}
function scan(c, p, locked) {
  showGhost(c, p, locked);
  cols.forEach((el, i) => el.classList.toggle("scan", i === c));
}
function hover(c) {
  if (myTurn() && !local[0][c]) showGhost(c, state.human, false);
}
function unhover() {
  if (!busy) hideGhost();
}

/* ---- falling disc ---- */
async function dropDisc(r, c, p) {
  hideGhost();
  const disc = makeDisc(p);
  local[r][c] = p;
  cells[r][c].replaceChildren(disc);
  if (!animating()) return;
  const dist = cells[r][c].getBoundingClientRect().top - slots[c].getBoundingClientRect().top;
  const h = cells[r][c].getBoundingClientRect().height;
  const duration = 380 + Math.sqrt(r + 1) * 130;
  disc.classList.add("falling");
  const anim = disc.animate([
    {transform: "translateY(" + (-dist) + "px)", easing: "cubic-bezier(.55, 0, .9, .55)"},
    {transform: "translateY(0)", offset: 0.68, easing: "ease-out"},
    {transform: "translateY(" + (-h * 0.14) + "px)", offset: 0.82, easing: "ease-in"},
    {transform: "translateY(0)"}
  ], {duration});
  try { await anim.finished; } catch (err) { /* animation cancelled */ }
  disc.classList.remove("falling");
}

/* ---- the "algorithm is thinking" sweep ---- */
async function think(p, legal, ready, minMs) {
  let chosen = null, done = false;
  ready.then((v) => { chosen = v; done = true; }, () => { chosen = null; done = true; });
  const t0 = performance.now();
  let order = [], last = -1;
  while (!(done && (chosen === null || performance.now() - t0 >= minMs))) {
    if (!order.length) {
      order = legal.slice().sort(() => Math.random() - 0.5);
      if (order.length > 1 && order[0] === last) order.push(order.shift());
    }
    last = order.shift();
    scan(last, p, false);
    await sleep(STEP_MS);
  }
  if (chosen !== null) {
    scan(chosen, p, true);       // lock in the decision
    await sleep(animating() ? 380 : 0);
  }
  return chosen;
}

/* ---- status ---- */
function setStatus(text, player, thinking) {
  $("statusText").textContent = text;
  $("dot").className = "dot p" + player + (thinking ? " thinking" : "");
}
function setToast(text) { $("toast").textContent = text || ""; }

function refresh() {
  const s = state;
  $("title").textContent = "You vs " + s.label;
  $("seat").value = String(s.human);
  $("banner").classList.toggle("show", s.over);
  if (s.over) {
    const line = winningCells(local);
    line.forEach(([r, c]) => cells[r][c].firstChild && cells[r][c].firstChild.classList.add("win"));
    $("banner").textContent = s.draw ? "It is a draw." : (s.winner === s.human ? "🎉 You win!" : s.label + " wins.");
    setStatus("Game over", s.winner || s.human, false);
  } else if (s.turn === s.human) {
    setStatus("Your turn — click a column", s.human, false);
  } else {
    setStatus(s.label + " is thinking…", s.turn, true);
  }
  $("count").textContent = shown + " move" + (shown === 1 ? "" : "s");
  const can = myTurn();
  cols.forEach((el, c) => el.classList.toggle("playable", can && !local[0][c]));
  $("newButton").disabled = busy;
  $("seat").disabled = busy;
}

function lockUI() {
  cols.forEach((el) => el.classList.remove("playable"));
  $("newButton").disabled = true;
  $("seat").disabled = true;
}

/* ---- one human move + the strategy's reply ---- */
async function play(c) {
  if (!myTurn()) return;
  const r = landingRow(c);
  if (r < 0) return;
  busy = true; lockUI(); setToast("");
  const human = state.human, ai = 3 - human;
  const req = api("/api/move", {column: c});   // server computes while the disc falls
  await dropDisc(r, c, human);
  shown++;
  $("count").textContent = shown + " moves";
  setStatus(state.label + " is thinking…", ai, true);

  // resolves to the strategy's column, or null if the game ended / move rejected
  const reply = req.then((n) => (!n.error && n.moves.length > shown ? n.moves[shown].column : null));
  const column = await think(ai, legalCols(), reply, thinkMs());
  const next = await req;

  if (next.error) {
    drawBoard(state.board);
    shown--;
    busy = false;
    setToast(next.error);
    refresh();
    return;
  }
  if (column !== null) {
    await dropDisc(landingRow(column), column, ai);
    shown++;
  }
  state = next;
  busy = false;
  refresh();
}

/* ---- starting a game (the strategy may move first) ---- */
async function startFresh(s) {
  busy = true; lockUI(); hideGhost();
  drawBoard(emptyBoard());
  shown = 0;
  state = s;
  $("banner").classList.remove("show");
  const ai = 3 - s.human;
  for (const m of s.moves) {
    setStatus(s.label + " is thinking…", ai, true);
    await think(ai, legalCols(), Promise.resolve(m.column), thinkMs());
    await dropDisc(landingRow(m.column), m.column, ai);
    shown++;
  }
  busy = false;
  refresh();
}

async function newGame() {
  if (busy) return;
  busy = true; lockUI(); setToast("");
  const s = await api("/api/new", {human_player: Number($("seat").value)});
  if (s.error) { busy = false; setToast(s.error); refresh(); return; }
  await startFresh(s);
}

build();
$("newButton").addEventListener("click", newGame);
$("seat").addEventListener("change", newGame);
api("/api/state").then((s) => {
  if (s.error) { setStatus(s.error, 1, false); return; }
  const fresh = s.moves.length <= 1 && s.moves.every((m) => m.player !== s.human);
  if (fresh) { startFresh(s); return; }
  state = s;
  drawBoard(s.board);
  shown = s.moves.length;
  refresh();
});
</script>
</body>
</html>
"""
