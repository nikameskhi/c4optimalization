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
.status { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 16px; min-height: 28px; }
.status-text { display: flex; gap: 10px; align-items: center; font-weight: 750; font-size: 17px; }
.dot { width: 14px; height: 14px; border-radius: 50%; flex: none; }
.dot.p1 { background: var(--red); } .dot.p2 { background: var(--yellow); }
.dot.thinking { animation: pulse 0.9s ease-in-out infinite; }
@keyframes pulse { 50% { transform: scale(1.5); opacity: .5; } }
.count { color: var(--muted); font-size: 13px; font-variant-numeric: tabular-nums; }
.board-wrap { padding: 10px; border-radius: 16px; background: #0a1324; border: 1px solid #263653; }
.board { display: grid; grid-template-columns: repeat(7, minmax(0, 1fr)); gap: clamp(5px, 1.2vw, 10px); padding: clamp(8px, 2vw, 16px); border-radius: 12px; background: linear-gradient(145deg, #3479ed, #1d51af); box-shadow: inset 0 2px 6px #ffffff20, 0 12px 28px #0004; }
.col { display: grid; gap: inherit; grid-template-rows: repeat(6, auto); border-radius: 10px; cursor: pointer; transition: background .12s; }
.col.playable:hover { background: #ffffff1c; }
.col.disabled { cursor: default; }
.cell { aspect-ratio: 1; border-radius: 50%; background: #0b1426; box-shadow: inset 0 5px 9px #0009, 0 1px 0 #ffffff35; display: grid; place-items: center; position: relative; }
.disc { width: 82%; aspect-ratio: 1; border-radius: 50%; }
.disc.p1 { background: radial-gradient(circle at 34% 28%, #ffb1a6, #ff626b 42%, #c93049 100%); box-shadow: inset -4px -6px 9px #740d2780; }
.disc.p2 { background: radial-gradient(circle at 34% 28%, #fff0a8, #ffd166 45%, #e69b32 100%); box-shadow: inset -4px -6px 9px #92521470; }
.disc.drop { animation: drop calc(.18s + var(--row) * .07s) cubic-bezier(.5, 0, .9, .6) both, bounce .25s .3s ease-out; }
@keyframes drop { from { transform: translateY(calc((var(--row) + 1.4) * -112%)); } to { transform: none; } }
@keyframes bounce { 0%, 100% { transform: none; } 40% { transform: translateY(-6%); } }
.disc.win { outline: 3px solid #fff; outline-offset: 2px; animation: glow 1s ease-in-out infinite alternate; }
@keyframes glow { to { filter: brightness(1.35); } }
.controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 18px; }
.controls button, .controls select { min-height: 40px; padding: 0 14px; color: var(--text); border: 1px solid #344763; border-radius: 10px; background: #1a2942; cursor: pointer; }
.controls button:hover { background: #263b5d; }
.controls .primary { border-color: #4a8dff; background: #2867d2; font-weight: 750; }
.controls .primary:hover { background: #3478ec; }
.controls label { display: flex; gap: 8px; align-items: center; color: var(--muted); font-size: 13px; margin-left: auto; }
.toast { min-height: 22px; margin-top: 10px; color: #ffb4b9; font-size: 13px; }
.banner { margin: 0 0 16px; padding: 12px 14px; border-radius: 12px; border: 1px solid #314561; background: #0e192c; font-weight: 750; font-size: 18px; display: none; }
.banner.show { display: block; }
button:focus-visible, select:focus-visible, .col:focus-visible { outline: 3px solid #8eb6ff; outline-offset: 2px; }
@media (prefers-reduced-motion: reduce) { .disc.drop, .disc.win, .dot.thinking { animation: none !important; } }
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
    <div class="board-wrap"><div id="board" class="board" aria-label="Connect Four board"></div></div>
    <div id="toast" class="toast" aria-live="polite"></div>
    <div class="controls">
      <button id="newButton" class="primary" type="button">New game</button>
      <label>You play
        <select id="seat">
          <option value="1">first (red)</option>
          <option value="2">second (yellow)</option>
        </select>
      </label>
    </div>
  </section>
</main>
<script>
const ROWS = 6, COLS = 7;
const $ = (id) => document.getElementById(id);
let state = null, busy = false, prevMoveCount = 0;

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)
  });
  return res.json();
}

function winningCells(board) {
  const dirs = [[0,1],[1,0],[1,1],[1,-1]];
  for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
    const p = board[r][c];
    if (!p) continue;
    for (const [dr, dc] of dirs) {
      const cells = [[r, c]];
      for (let k = 1; k < 4; k++) {
        const rr = r + dr * k, cc = c + dc * k;
        if (rr < 0 || rr >= ROWS || cc < 0 || cc >= COLS || board[rr][cc] !== p) break;
        cells.push([rr, cc]);
      }
      if (cells.length === 4) return new Set(cells.map(([a, b]) => a * COLS + b));
    }
  }
  return new Set();
}

function render() {
  const s = state;
  $("title").textContent = `You vs ${s.label}`;
  $("seat").value = String(s.human);
  const humanTurn = !s.over && s.turn === s.human;
  const wins = s.over && s.winner ? winningCells(s.board) : new Set();
  const newMoveIndex = s.moves.length > prevMoveCount ? prevMoveCount : -1;
  const newMoves = s.moves.slice(prevMoveCount);

  const board = $("board");
  board.replaceChildren();
  for (let c = 0; c < COLS; c++) {
    const col = document.createElement("div");
    const playable = humanTurn && s.legal.includes(c) && !busy;
    col.className = "col " + (playable ? "playable" : "disabled");
    col.setAttribute("role", "button");
    col.setAttribute("aria-label", `Drop in column ${c + 1}`);
    col.tabIndex = playable ? 0 : -1;
    col.addEventListener("click", () => play(c));
    col.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); play(c); } });
    for (let r = 0; r < ROWS; r++) {
      const cell = document.createElement("div");
      cell.className = "cell";
      const p = s.board[r][c];
      if (p) {
        const disc = document.createElement("span");
        disc.className = `disc p${p}`;
        if (newMoves.some((m) => m.row === r && m.column === c)) {
          disc.classList.add("drop");
          disc.style.setProperty("--row", r);
        }
        if (wins.has(r * COLS + c)) disc.classList.add("win");
        cell.append(disc);
      }
      col.append(cell);
    }
    board.append(col);
  }
  prevMoveCount = s.moves.length;

  const dot = $("dot");
  dot.className = "dot p" + (s.over ? (s.winner || 1) : s.turn);
  const banner = $("banner");
  banner.classList.toggle("show", s.over);
  if (s.over) {
    $("statusText").textContent = "Game over";
    banner.textContent = s.draw ? "It's a draw." : (s.winner === s.human ? "🎉 You win!" : `${s.label} wins.`);
  } else if (busy || s.turn !== s.human) {
    $("statusText").textContent = `${s.label} is thinking…`;
    dot.classList.add("thinking");
  } else {
    $("statusText").textContent = "Your turn — click a column";
  }
  $("count").textContent = `${s.moves.length} move${s.moves.length === 1 ? "" : "s"}`;
  $("toast").textContent = s.error || "";
}

async function play(column) {
  if (busy || !state || state.over || state.turn !== state.human) return;
  // Optimistic: show the human disc immediately, then wait for the AI reply.
  busy = true;
  const opt = JSON.parse(JSON.stringify(state));
  for (let r = ROWS - 1; r >= 0; r--) if (!opt.board[r][column]) { opt.board[r][column] = opt.human; opt.moves.push({row: r, column, player: opt.human}); break; }
  opt.turn = 3 - opt.human;
  const real = state;
  state = opt; render();
  const next = await api("/api/move", {column});
  busy = false;
  if (next.error) { prevMoveCount = real.moves.length; }
  state = next;
  // Re-render so only the AI's reply animates (human disc was already shown).
  prevMoveCount = Math.min(prevMoveCount, state.moves.length - (state.moves.length > real.moves.length + 1 ? 1 : 0));
  render();
}

async function newGame() {
  busy = false;
  prevMoveCount = 0;
  state = await api("/api/new", {human_player: Number($("seat").value)});
  render();
}

$("newButton").addEventListener("click", newGame);
$("seat").addEventListener("change", newGame);
api("/api/state").then((s) => { state = s; prevMoveCount = s.moves.length - (s.moves.length ? 1 : 0); render(); });
</script>
</body>
</html>
"""
