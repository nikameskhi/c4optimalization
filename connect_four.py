"""Play Connect Four games and evaluate strategies."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from connect_four_core import (
    Board,
    COLUMNS,
    GameResult,
    RandomLegalStrategy,
    ROWS,
    Strategy,
    _validate_board,
    drop_token,
    is_draw,
    legal_moves,
    new_board,
    play_game,
    winner,
)
from heuristic_strategy import HeuristicWeights, choose_move
from mcts_strategy import MCTSStrategy
from minimax_strategy import MinimaxStrategy
from monte_carlo_strategy import MonteCarloStrategy


@dataclass(frozen=True)
class EvaluationResult:
    wins: int
    draws: int
    losses: int
    games: int
    score: float
    first_player_games: int
    second_player_games: int
    started_first_games: int
    started_second_games: int
    seat_1_wins: int
    seat_1_draws: int
    seat_1_losses: int
    seat_2_wins: int
    seat_2_draws: int
    seat_2_losses: int
    started_first_wins: int
    started_first_draws: int
    started_first_losses: int
    started_second_wins: int
    started_second_draws: int
    started_second_losses: int
    decision_seconds: float
    decisions: int
    max_decision_seconds: float
    over_budget_decisions: int


@dataclass
class _StrategyTiming:
    decision_seconds: float = 0.0
    decisions: int = 0
    max_decision_seconds: float = 0.0
    over_budget_decisions: int = 0


@dataclass(frozen=True)
class ReplayMove:
    player: int
    label: str
    column: int
    row: int
    board: tuple[tuple[int, ...], ...]


def _timed_strategy(
    strategy: Strategy,
    timing: _StrategyTiming,
    time_budget_seconds: float,
) -> Strategy:
    def choose_move(board: Board, player: int) -> int:
        started = time.perf_counter()
        try:
            return strategy(board, player)
        finally:
            elapsed = time.perf_counter() - started
            timing.decision_seconds += elapsed
            timing.decisions += 1
            timing.max_decision_seconds = max(timing.max_decision_seconds, elapsed)
            if elapsed > time_budget_seconds:
                timing.over_budget_decisions += 1

    return choose_move


def _make_evaluation_result(
    counts: dict[str, int],
    timing: _StrategyTiming,
    games_per_side: int,
) -> EvaluationResult:
    games = counts["wins"] + counts["draws"] + counts["losses"]
    score = (counts["wins"] + 0.5 * counts["draws"]) / games
    return EvaluationResult(
        wins=counts["wins"],
        draws=counts["draws"],
        losses=counts["losses"],
        games=games,
        score=score,
        first_player_games=games_per_side,
        second_player_games=games_per_side,
        started_first_games=counts["started_first_wins"]
        + counts["started_first_draws"]
        + counts["started_first_losses"],
        started_second_games=counts["started_second_wins"]
        + counts["started_second_draws"]
        + counts["started_second_losses"],
        seat_1_wins=counts["seat_1_wins"],
        seat_1_draws=counts["seat_1_draws"],
        seat_1_losses=counts["seat_1_losses"],
        seat_2_wins=counts["seat_2_wins"],
        seat_2_draws=counts["seat_2_draws"],
        seat_2_losses=counts["seat_2_losses"],
        started_first_wins=counts["started_first_wins"],
        started_first_draws=counts["started_first_draws"],
        started_first_losses=counts["started_first_losses"],
        started_second_wins=counts["started_second_wins"],
        started_second_draws=counts["started_second_draws"],
        started_second_losses=counts["started_second_losses"],
        decision_seconds=timing.decision_seconds,
        decisions=timing.decisions,
        max_decision_seconds=timing.max_decision_seconds,
        over_budget_decisions=timing.over_budget_decisions,
    )


def evaluate_match(
    left_factory: Callable[[int], Strategy],
    right_factory: Callable[[int], Strategy],
    games_per_side: int = 10,
    seed: int = 0,
    time_budget_seconds: float = 0.1,
    game_observer: Callable[
        [int, int, int, GameResult, tuple[ReplayMove, ...], tuple[str, str]], None
    ] | None = None,
    strategy_labels: tuple[str, str] = ("left", "right"),
) -> tuple[EvaluationResult, EvaluationResult]:
    if type(games_per_side) is not int or games_per_side <= 0:
        raise ValueError("games_per_side must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")

    if (
        isinstance(time_budget_seconds, bool)
        or not isinstance(time_budget_seconds, (int, float))
        or not math.isfinite(time_budget_seconds)
        or time_budget_seconds <= 0
    ):
        raise ValueError("time_budget_seconds must be a finite positive number")

    counts = [
        {
            key: 0
            for key in (
                "wins", "draws", "losses",
                "seat_1_wins", "seat_1_draws", "seat_1_losses",
                "seat_2_wins", "seat_2_draws", "seat_2_losses",
                "started_first_wins", "started_first_draws", "started_first_losses",
                "started_second_wins", "started_second_draws", "started_second_losses",
            )
        }
        for _ in range(2)
    ]
    timings = [_StrategyTiming(), _StrategyTiming()]
    for left_seat in (1, 2):
        for game_number in range(games_per_side):
            game_seed = seed + game_number
            # Alternate turn order while testing the candidate in both board seats.
            starting_player = 1 if game_number % 2 == 0 else 2
            left_strategy = _timed_strategy(
                left_factory(game_seed + 1_000_003),
                timings[0],
                time_budget_seconds,
            )
            right_strategy = _timed_strategy(
                right_factory(game_seed + 2_000_003),
                timings[1],
                time_budget_seconds,
            )
            strategies = (
                (left_strategy, right_strategy)
                if left_seat == 1
                else (right_strategy, left_strategy)
            )
            player_labels = (
                strategy_labels
                if left_seat == 1
                else (strategy_labels[1], strategy_labels[0])
            )
            if game_observer is None:
                result = play_game(*strategies, starting_player=starting_player)
            else:
                result, moves = _record_game(
                    *strategies,
                    player_labels,
                    starting_player=starting_player,
                )
                game_observer(
                    left_seat,
                    game_number + 1,
                    starting_player,
                    result,
                    moves,
                    player_labels,
                )
            for side_index, seat in enumerate((left_seat, 3 - left_seat)):
                outcome = (
                    "draws"
                    if result.winner is None
                    else "wins"
                    if result.winner == seat
                    else "losses"
                )
                counts[side_index][outcome] += 1
                counts[side_index][f"seat_{seat}_{outcome}"] += 1
                start_group = (
                    "started_first" if starting_player == seat else "started_second"
                )
                counts[side_index][f"{start_group}_{outcome}"] += 1

    return (
        _make_evaluation_result(counts[0], timings[0], games_per_side),
        _make_evaluation_result(counts[1], timings[1], games_per_side),
    )


def evaluate_strategy(
    strategy_factory: Callable[[int], Strategy],
    games_per_side: int = 10,
    seed: int = 0,
) -> EvaluationResult:
    result, _ = evaluate_match(
        strategy_factory,
        lambda game_seed: RandomLegalStrategy(game_seed),
        games_per_side=games_per_side,
        seed=seed,
    )
    return result


def evaluate_candidate(
    weights: HeuristicWeights, games_per_side: int = 10, seed: int = 0
) -> EvaluationResult:
    return evaluate_strategy(
        lambda _seed: lambda board, player: choose_move(board, player, weights),
        games_per_side,
        seed,
    )


def render_board(board: Board) -> str:
    """Return a readable ASCII representation of a Connect Four board."""
    _validate_board(board)
    symbols = {0: ".", 1: "X", 2: "O"}
    lines = ["  1 2 3 4 5 6 7", "+---------------+"]
    lines.extend(
        "| " + " ".join(symbols[cell] for cell in row) + " |" for row in board
    )
    lines.append("+---------------+")
    return "\n".join(lines)


def _play_recorded_game(
    strategy_factory: Callable[[int], Strategy], seed: int
) -> tuple[GameResult, tuple[ReplayMove, ...]]:
    if type(seed) is not int:
        raise ValueError("seed must be an integer")

    return _record_game(
        strategy_factory(seed),
        RandomLegalStrategy(seed + 1),
        ("strategy", "random-legal"),
    )


def _record_game(
    player_one: Strategy,
    player_two: Strategy,
    player_labels: tuple[str, str],
    starting_player: int = 1,
) -> tuple[GameResult, tuple[ReplayMove, ...]]:
    moves: list[ReplayMove] = []

    def show_moves(strategy: Strategy, label: str) -> Strategy:
        def choose_move(board: Board, player: int) -> int:
            column = strategy(board, player)
            updated_board = drop_token(board, column, player)
            row = next(
                row_index
                for row_index in range(ROWS)
                if board[row_index][column] != updated_board[row_index][column]
            )
            moves.append(
                ReplayMove(
                    player=player,
                    label=label,
                    column=column,
                    row=row,
                    board=tuple(tuple(row) for row in updated_board),
                )
            )
            return column

        return choose_move

    result = play_game(
        show_moves(player_one, player_labels[0]),
        show_moves(player_two, player_labels[1]),
        starting_player=starting_player,
    )
    return result, tuple(moves)


def _validate_replay_delay(delay_seconds: float) -> None:
    if (
        isinstance(delay_seconds, bool)
        or not isinstance(delay_seconds, (int, float))
        or not math.isfinite(delay_seconds)
        or delay_seconds < 0
    ):
        raise ValueError("delay_seconds must be a finite non-negative number")


def _result_description(
    result: GameResult,
    player_labels: tuple[str, str] = ("strategy", "random-legal"),
) -> str:
    if result.winner is None:
        return f"Draw after {result.moves} moves."
    winner_label = player_labels[result.winner - 1]
    return (
        f"Player {result.winner} ({winner_label}) "
        f"wins after {result.moves} moves."
    )


def _clear_terminal() -> None:
    if sys.stdout.isatty():
        sys.stdout.write("\x1b[2J\x1b[H")
        sys.stdout.flush()


def play_replay(
    strategy_factory: Callable[[int], Strategy],
    seed: int = 0,
    delay_seconds: float = 0.0,
) -> GameResult:
    """Play one game against the random-legal strategy and print every board."""
    _validate_replay_delay(delay_seconds)
    result, moves = _play_recorded_game(strategy_factory, seed)

    print("Initial board")
    print(render_board(new_board()))
    print()
    for move in moves:
        print(f"Player {move.player} ({move.label}) chooses column {move.column + 1}")
        print(render_board(move.board))
        print()
        if delay_seconds:
            time.sleep(delay_seconds)
    print(f"Final result: {_result_description(result)}")
    return result


def write_html_replay(
    strategy_factory: Callable[[int], Strategy],
    output_path: Path,
    seed: int = 0,
) -> GameResult:
    """Write a self-contained HTML replay against the random-legal strategy."""
    result, moves = _play_recorded_game(strategy_factory, seed)
    _write_html_replay(
        result,
        moves,
        output_path,
        ("strategy", "random-legal"),
    )
    return result


def write_recorded_html_replay(
    result: GameResult,
    moves: tuple[ReplayMove, ...],
    output_path: Path,
    player_labels: tuple[str, str],
) -> None:
    """Write an HTML replay from a previously recorded game."""
    _write_html_replay(result, moves, output_path, player_labels)


def _next_human_replay_path(
    strategy: str, results_dir: Path = Path("results")
) -> Path:
    strategy_dir = results_dir / strategy
    replay_number = 1
    while True:
        output_path = strategy_dir / (
            f"human_vs_{strategy}_replay_{replay_number}.html"
        )
        if not output_path.exists():
            return output_path
        replay_number += 1


def play_human_game(
    strategy_factory: Callable[[int], Strategy],
    output_path: Path,
    strategy_label: str,
    human_player: int = 1,
    seed: int = 0,
    input_fn: Callable[[str], str] | None = None,
) -> GameResult:
    """Play a human and strategy match, then save an interactive HTML replay."""
    if type(human_player) is not int or human_player not in (1, 2):
        raise ValueError("human_player must be 1 or 2")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    read_input = input if input_fn is None else input_fn

    def human_strategy(board: Board, player: int) -> int:
        _clear_terminal()
        print(f"Player {player} (human), choose a column:")
        print(render_board(board))
        while True:
            choice = read_input("Column (1-7): ")
            try:
                column = int(choice) - 1
            except ValueError:
                print("Enter a whole number from 1 to 7.")
                continue
            if column not in legal_moves(board):
                print("That column is full or outside the board. Choose another.")
                continue
            _clear_terminal()
            return column

    opponent = strategy_factory(seed)

    def strategy_with_pause(board: Board, player: int) -> int:
        column = opponent(board, player)
        updated_board = drop_token(board, column, player)
        print(f"Player {player} ({strategy_label}) chooses column {column + 1}")
        print(render_board(updated_board), flush=True)
        if sys.stdout.isatty():
            time.sleep(1.5)
            _clear_terminal()
        return column

    human = human_strategy
    labels = ("human", strategy_label) if human_player == 1 else (strategy_label, "human")
    player_one, player_two = (
        (human, strategy_with_pause)
        if human_player == 1
        else (strategy_with_pause, human)
    )
    result, moves = _record_game(player_one, player_two, labels)
    write_recorded_html_replay(result, moves, output_path, labels)
    final_board = moves[-1].board if moves else new_board()
    print("Final board:")
    print(render_board(final_board))
    print(f"Final result: {_result_description(result, labels)}")
    print(f"HTML replay written to {output_path.resolve()}")
    return result


def _write_html_replay(
    result: GameResult,
    moves: tuple[ReplayMove, ...],
    output_path: Path,
    player_labels: tuple[str, str],
) -> None:
    frames = [new_board(), *(move.board for move in moves)]
    replay_data = {
        "frames": frames,
        "players": {"1": player_labels[0], "2": player_labels[1]},
        "moves": [
            {
                "player": move.player,
                "label": move.label,
                "column": move.column,
                "row": move.row,
            }
            for move in moves
        ],
        "winner": result.winner,
        "result": _result_description(result, player_labels),
    }
    replay_json = json.dumps(replay_data).replace("<", "\\u003c")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        _HTML_REPLAY_TEMPLATE.replace("__REPLAY_DATA__", replay_json),
        encoding="utf-8",
    )


_HTML_REPLAY_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Connect Four — Strategy Replay</title>
<style>
:root {
  color-scheme: dark;
  --page: #0a1020;
  --panel: #111b30;
  --panel-light: #17243b;
  --text: #eef4ff;
  --muted: #9aabc4;
  --blue: #3878ee;
  --red: #ff626b;
  --yellow: #ffd166;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  min-height: 100vh;
  color: var(--text);
  background:
    radial-gradient(ellipse at 18% 0%, #193263 0, transparent 38rem),
    radial-gradient(ellipse at 100% 80%, #182a47 0, transparent 34rem),
    var(--page);
  font: 15px/1.5 Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
}
button, select, input { font: inherit; }
.page { width: min(1120px, calc(100% - 32px)); margin: 0 auto; padding: 38px 0 52px; }
.eyebrow { color: #8eb6ff; font-size: 12px; font-weight: 800; letter-spacing: .16em; text-transform: uppercase; }
h1 { margin: 8px 0 8px; font-size: clamp(30px, 5vw, 48px); line-height: 1.05; letter-spacing: -.04em; }
.intro { max-width: 650px; margin: 0; color: var(--muted); }
.layout { display: grid; grid-template-columns: minmax(0, 1fr) 310px; gap: 20px; margin-top: 30px; align-items: start; }
.panel { border: 1px solid #263653; border-radius: 20px; background: linear-gradient(145deg, #142039, #10192b); box-shadow: 0 22px 60px #0005; }
.board-panel { padding: clamp(16px, 3vw, 28px); }
.board-heading { display: flex; justify-content: space-between; gap: 16px; align-items: center; margin-bottom: 18px; }
.turn { display: flex; gap: 10px; align-items: center; font-weight: 750; }
.turn-dot, .legend-dot, .history-dot { width: 12px; height: 12px; flex: none; border-radius: 50%; }
.turn-dot.player-1, .legend-dot.player-1, .history-dot.player-1 { background: var(--red); }
.turn-dot.player-2, .legend-dot.player-2, .history-dot.player-2 { background: var(--yellow); }
.counter { color: var(--muted); font-variant-numeric: tabular-nums; }
.board-wrap { padding: 12px; border-radius: 16px; background: #0a1324; border: 1px solid #263653; }
.columns { display: grid; grid-template-columns: repeat(7, 1fr); gap: clamp(6px, 1vw, 12px); padding: 0 clamp(10px, 2vw, 20px) 9px; color: #95a9c8; text-align: center; font-size: 12px; font-weight: 750; }
.board { display: grid; grid-template-columns: repeat(7, minmax(0, 1fr)); gap: clamp(6px, 1vw, 12px); padding: clamp(10px, 2vw, 20px); border-radius: 12px; background: linear-gradient(145deg, #3479ed, #1d51af); box-shadow: inset 0 2px 6px #ffffff20, 0 12px 28px #0004; }
.cell { display: grid; aspect-ratio: 1; place-items: center; min-width: 0; border-radius: 50%; background: #0b1426; box-shadow: inset 0 5px 9px #0009, 0 1px 0 #ffffff35; }
.disc { width: 78%; aspect-ratio: 1; border-radius: 50%; }
.disc.player-1 { background: radial-gradient(circle at 34% 28%, #ffb1a6, #ff626b 42%, #c93049 100%); box-shadow: inset -4px -6px 9px #740d2780, 0 4px 12px #080d1a70; }
.disc.player-2 { background: radial-gradient(circle at 34% 28%, #fff0a8, #ffd166 45%, #e69b32 100%); box-shadow: inset -4px -6px 9px #92521470, 0 4px 12px #080d1a70; }
.disc.latest { outline: 3px solid #fff; outline-offset: 3px; }
.legend { display: flex; flex-wrap: wrap; gap: 18px; margin-top: 16px; color: var(--muted); font-size: 13px; }
.legend-item { display: inline-flex; gap: 8px; align-items: center; }
.controls { display: flex; flex-wrap: wrap; gap: 9px; align-items: center; margin-top: 20px; }
.controls button { min-height: 40px; padding: 0 13px; color: var(--text); border: 1px solid #344763; border-radius: 10px; background: #1a2942; cursor: pointer; transition: background .15s, transform .15s; }
.controls button:hover:not(:disabled) { background: #263b5d; transform: translateY(-1px); }
.controls button:disabled { opacity: .4; cursor: not-allowed; }
.controls .play { min-width: 90px; border-color: #4a8dff; background: #2867d2; font-weight: 750; }
.controls .play:hover:not(:disabled) { background: #3478ec; }
.speed { margin-left: auto; display: flex; gap: 8px; align-items: center; color: var(--muted); font-size: 13px; }
.speed select { padding: 8px 28px 8px 10px; color: var(--text); border: 1px solid #344763; border-radius: 9px; background: #1a2942; }
.scrubber { width: 100%; margin-top: 14px; accent-color: #69a0ff; cursor: pointer; }
.side { padding: 19px; }
.side h2 { margin: 0 0 12px; font-size: 15px; }
.result { padding: 14px; margin-bottom: 18px; border: 1px solid #314561; border-radius: 13px; background: #0e192c; }
.result-label { color: var(--muted); font-size: 11px; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; }
.result-text { margin-top: 5px; font-size: 16px; font-weight: 750; }
.history { display: grid; gap: 5px; max-height: 370px; overflow: auto; padding-right: 4px; }
.history button { display: flex; width: 100%; gap: 10px; align-items: center; padding: 9px 10px; text-align: left; color: var(--muted); border: 1px solid transparent; border-radius: 9px; background: transparent; cursor: pointer; }
.history button:hover { color: var(--text); background: #1a2942; }
.history button.active { color: var(--text); border-color: #3a5a88; background: #1a2c49; }
.history-num { width: 28px; color: #8295b0; font-size: 12px; font-variant-numeric: tabular-nums; }
.history-move { flex: 1; }
.empty-history { padding: 8px 0; color: var(--muted); font-size: 13px; }
button:focus-visible, select:focus-visible, input:focus-visible { outline: 3px solid #8eb6ff; outline-offset: 2px; }
@media (max-width: 820px) { .layout { grid-template-columns: 1fr; } .history { max-height: 250px; } }
@media (max-width: 480px) { .page { width: min(100% - 20px, 1120px); padding-top: 26px; } .board-wrap { padding: 7px; } .board-heading { align-items: flex-start; flex-direction: column; } .speed { margin-left: 0; } .controls button { padding: 0 10px; } }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { scroll-behavior: auto !important; transition-duration: .01ms !important; } }
</style>
</head>
<body>
<main class="page">
  <div class="eyebrow">Connect Four · strategy lab</div>
  <h1>Match replay</h1>
  <p class="intro">Follow the game one move at a time. Use the controls, scrub the timeline, or select any move from the history.</p>
  <div class="layout">
    <section class="panel board-panel" aria-label="Game board and playback controls">
      <div class="board-heading">
        <div class="turn" aria-live="polite"><span id="turnDot" class="turn-dot player-1"></span><span id="turnText">Starting position</span></div>
        <div id="counter" class="counter">0 / 0 moves</div>
      </div>
      <div class="board-wrap">
        <div class="columns" aria-hidden="true"><span>1</span><span>2</span><span>3</span><span>4</span><span>5</span><span>6</span><span>7</span></div>
        <div id="board" class="board" role="img" aria-label="Connect Four board"></div>
      </div>
      <div class="legend">
        <span class="legend-item"><span class="legend-dot player-1"></span><span id="playerOneLabel">Player 1</span></span>
        <span class="legend-item"><span class="legend-dot player-2"></span><span id="playerTwoLabel">Player 2</span></span>
      </div>
      <div class="controls" aria-label="Replay controls">
        <button id="firstButton" type="button" aria-label="Go to start">|◀</button>
        <button id="previousButton" type="button" aria-label="Previous move">◀</button>
        <button id="playButton" class="play" type="button">▶ Play</button>
        <button id="nextButton" type="button" aria-label="Next move">▶</button>
        <button id="lastButton" type="button" aria-label="Go to end">▶|</button>
        <label class="speed">Speed
          <select id="speedSelect" aria-label="Playback speed">
            <option value="1200">0.5×</option>
            <option value="650" selected>1×</option>
            <option value="300">2×</option>
          </select>
        </label>
      </div>
      <input id="scrubber" class="scrubber" type="range" min="0" max="0" value="0" aria-label="Move timeline">
    </section>
    <aside class="panel side">
      <div class="result">
        <div class="result-label">Game result</div>
        <div id="resultText" class="result-text">In progress</div>
      </div>
      <h2>Move history</h2>
      <div id="history" class="history"></div>
    </aside>
  </div>
</main>
<script>
const replay = __REPLAY_DATA__;
document.getElementById("playerOneLabel").textContent = `Player 1 · ${replay.players[1]}`;
document.getElementById("playerTwoLabel").textContent = `Player 2 · ${replay.players[2]}`;
const boardElement = document.getElementById("board");
const historyElement = document.getElementById("history");
const turnText = document.getElementById("turnText");
const turnDot = document.getElementById("turnDot");
const counter = document.getElementById("counter");
const resultText = document.getElementById("resultText");
const scrubber = document.getElementById("scrubber");
const playButton = document.getElementById("playButton");
const speedSelect = document.getElementById("speedSelect");
let step = 0;
let timer = null;

function pause() {
  if (timer !== null) {
    clearInterval(timer);
    timer = null;
  }
  playButton.textContent = "▶ Play";
}

function renderHistory() {
  historyElement.replaceChildren();
  if (replay.moves.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-history";
    empty.textContent = "No moves were played.";
    historyElement.append(empty);
    return;
  }
  replay.moves.forEach((move, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = index + 1 === step ? "active" : "";
    button.setAttribute("aria-label", `Move ${index + 1}: ${move.label}, column ${move.column + 1}`);
    button.addEventListener("click", () => {
      pause();
      setStep(index + 1);
    });
    const number = document.createElement("span");
    number.className = "history-num";
    number.textContent = String(index + 1).padStart(2, "0");
    const dot = document.createElement("span");
    dot.className = `history-dot player-${move.player}`;
    const description = document.createElement("span");
    description.className = "history-move";
    description.textContent = `${move.label} · column ${move.column + 1}`;
    button.append(number, dot, description);
    historyElement.append(button);
  });
}

function renderBoard() {
  boardElement.replaceChildren();
  const frame = replay.frames[step];
  frame.forEach((row, rowIndex) => row.forEach((player, columnIndex) => {
    const cell = document.createElement("div");
    cell.className = "cell";
    const disc = document.createElement("span");
    if (player !== 0) {
      disc.className = `disc player-${player}`;
      const lastMove = replay.moves[step - 1];
      if (step > 0 && lastMove.row === rowIndex && lastMove.column === columnIndex) {
        disc.classList.add("latest");
      }
    } else {
      disc.className = "disc";
    }
    cell.append(disc);
    boardElement.append(cell);
  }));
}

function setStep(nextStep) {
  step = Math.max(0, Math.min(replay.moves.length, nextStep));
  renderBoard();
  renderHistory();
  scrubber.value = String(step);
  counter.textContent = `${step} / ${replay.moves.length} moves`;
  const move = step > 0 ? replay.moves[step - 1] : null;
  if (move === null) {
    turnText.textContent = "Starting position";
    turnDot.className = "turn-dot player-1";
  } else {
    turnText.textContent = `Move ${step} · Player ${move.player} (${move.label}) · column ${move.column + 1}`;
    turnDot.className = `turn-dot player-${move.player}`;
  }
  resultText.textContent = step === replay.moves.length ? replay.result : "In progress";
  document.getElementById("firstButton").disabled = step === 0;
  document.getElementById("previousButton").disabled = step === 0;
  document.getElementById("nextButton").disabled = step === replay.moves.length;
  document.getElementById("lastButton").disabled = step === replay.moves.length;
  playButton.disabled = replay.moves.length === 0;
}

document.getElementById("firstButton").addEventListener("click", () => { pause(); setStep(0); });
document.getElementById("previousButton").addEventListener("click", () => { pause(); setStep(step - 1); });
document.getElementById("nextButton").addEventListener("click", () => { pause(); setStep(step + 1); });
document.getElementById("lastButton").addEventListener("click", () => { pause(); setStep(replay.moves.length); });
scrubber.max = String(replay.moves.length);
scrubber.addEventListener("input", () => { pause(); setStep(Number(scrubber.value)); });
playButton.addEventListener("click", () => {
  if (timer !== null) {
    pause();
    return;
  }
  if (step >= replay.moves.length) setStep(0);
  playButton.textContent = "❚❚ Pause";
  timer = setInterval(() => {
    if (step >= replay.moves.length) {
      pause();
      return;
    }
    setStep(step + 1);
    if (step >= replay.moves.length) pause();
  }, Number(speedSelect.value));
});
speedSelect.addEventListener("change", () => {
  if (timer !== null) {
    pause();
    playButton.click();
  }
});
setStep(0);
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strategy",
        choices=("heuristic", "minimax", "monte-carlo", "mcts"),
        default="heuristic",
    )
    parser.add_argument("--center-weight", type=float, default=0.5)
    parser.add_argument("--open-windows-weight", type=float, default=0.5)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--simulations", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--exploration", type=float, default=math.sqrt(2))
    parser.add_argument("--games-per-side", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--human",
        action="store_true",
        help="play one interactive game against the selected strategy and save an HTML replay",
    )
    parser.add_argument(
        "--human-player",
        type=int,
        choices=(1, 2),
        default=1,
        help="player number for the human in --human mode",
    )
    replay_options = parser.add_mutually_exclusive_group()
    replay_options.add_argument(
        "--replay",
        action="store_true",
        help="print every board in one game against the random-legal strategy",
    )
    replay_options.add_argument(
        "--html-replay",
        type=Path,
        metavar="PATH",
        help="write a self-contained HTML replay to PATH",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=0.0,
        help="pause after each move in replay mode",
    )
    args = parser.parse_args()
    if args.human and args.replay:
        parser.error("--human cannot be used with --replay")

    weights = HeuristicWeights(args.center_weight, args.open_windows_weight)
    if args.strategy == "heuristic":
        strategy_factory = lambda _seed: (
            lambda board, player: choose_move(board, player, weights)
        )
        parameters = {"weights": asdict(weights)}
    elif args.strategy == "minimax":
        strategy_factory = lambda _seed: MinimaxStrategy(args.depth, weights)
        parameters = {"depth": args.depth, "weights": asdict(weights)}
    elif args.strategy == "monte-carlo":
        strategy_factory = lambda game_seed: MonteCarloStrategy(args.simulations, game_seed)
        parameters = {"simulations_per_move": args.simulations}
    else:
        strategy_factory = lambda game_seed: MCTSStrategy(
            args.iterations, args.exploration, game_seed
        )
        parameters = {
            "iterations_per_move": args.iterations,
            "exploration": args.exploration,
        }

    if args.human:
        strategy_labels = {
            "heuristic": "heuristic",
            "minimax": "minimax",
            "monte-carlo": "monte-carlo",
            "mcts": "mcts",
        }
        output_path = args.html_replay or _next_human_replay_path(args.strategy)
        play_human_game(
            strategy_factory,
            output_path,
            strategy_labels[args.strategy],
            human_player=args.human_player,
            seed=args.seed,
        )
        return

    if args.html_replay is not None:
        result = write_html_replay(strategy_factory, args.html_replay, args.seed)
        print(f"HTML replay written to {args.html_replay.resolve()}")
        print(f"Final result: {_result_description(result)}")
        return
    if args.replay:
        play_replay(strategy_factory, args.seed, args.delay_seconds)
        return

    results = evaluate_strategy(strategy_factory, args.games_per_side, args.seed)
    print(json.dumps({
        "strategy": args.strategy,
        "parameters": parameters,
        "baseline": "random_legal",
        "seed": args.seed,
        "results": asdict(results),
    }, indent=2))


if __name__ == "__main__":
    main()
