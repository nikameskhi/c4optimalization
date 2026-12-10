# Connect Four Strategy Optimization

A Python implementation of several complete playing strategies for a two-player,
standard 6-row by 7-column game of Connect Four. The project formulates move
selection as an optimization problem, compares a random-search baseline and
three search-based strategies, and provides tools for match evaluation,
automated round-robin experiments, tests, and game replay.

## Project overview

The system uses the same board model and game loop for every strategy. Each
strategy receives a 6-by-7 board and the player to move, and must return a legal
column index from `0` to `6`. The board is represented as a list of 6 lists:

- `0`: empty cell
- `1`: Player 1 token
- `2`: Player 2 token

Tokens fall into the lowest empty cell in the selected column. A game ends when
a player connects four tokens horizontally, vertically, or diagonally, or when
the board is full and no winner exists.

## Problem formulation

### Candidate solution

A candidate is a complete set of rules used to select moves throughout a game.
The main parameterized candidate is `HeuristicWeights`:

```python
HeuristicWeights(center=0.5, open_windows=0.5)
```

- `center` controls how strongly a move is rewarded for placing a token in or
  near the center column.
- `open_windows` controls how strongly the strategy rewards four-cell windows
  containing its own tokens and no opponent tokens.
- Both weights must be finite values in `[0, 1]`.

### Objective

Candidate quality is measured by complete games rather than isolated positions.
The score for a strategy is:

\[
F = \frac{W + 0.5D}{W+D+L}
\]

where `W`, `D`, and `L` are wins, draws, and losses. This gives a win a value
of 1, a draw a value of 0.5, and a loss a value of 0. The goal is to maximize
this score while keeping decisions within the configured computational budget.

### Constraints

- A move must be an integer column in the range `0` through `6`.
- The selected column must not be full.
- A strategy cannot move after a terminal state.
- Search and simulation parameters must be positive; heuristic weights must be
  in `[0, 1]`.
- Stochastic strategies should be repeatable when initialized with the same
  random seed.

### Classification

This is a static, single-objective, mixed-variable optimization problem with
constraints and candidate evaluation through game simulation:

- The candidate represents a complete playing strategy.
- Heuristic weights are continuous variables.
- Search depth, rollout count, and iteration count are integer variables.
- Minimax on fixed inputs is deterministic; Monte Carlo and MCTS are stochastic
  because of seeded random choices.
- The game model is available, but strategy quality is evaluated through
  black-box match outcomes.

## Implemented methods

### Random-legal baseline

`RandomLegalStrategy` uniformly chooses a legal column. It provides a weak,
simple reference opponent and makes no tactical assumptions.

### Random-search baseline

`random_search_baseline.py` samples valid `HeuristicWeights` candidates using
uniform random values in `[0, 1]`. It evaluates each candidate against the
random-legal opponent and retains the candidate with the highest match score.
This baseline supplies a suitable starting point for the heuristic candidate
without using a problem-specific search rule.

### Heuristic strategy

`heuristic_strategy.py` implements:

1. Immediate win detection.
2. Blocking of a single immediate opponent win.
3. Center-column preference.
4. Open four-cell window scoring.

For multiple opponent threats, the heuristic may consider all legal moves rather
than attempting a deeper tactical analysis.

### Minimax with alpha-beta pruning

`minimax_strategy.py` performs depth-limited minimax search. It uses:

- Alpha-beta pruning.
- Center and line-pattern static evaluation.
- Center-ordered move exploration.
- Tactical win/block detection.
- Iterative deepening when a time budget is supplied.
- Terminal values much larger than heuristic leaf values.

The configured depth is a maximum or an iterative-deepening limit. The search
stops when it reaches the deadline or completes a permitted depth.

### Monte Carlo rollout strategy

`monte_carlo_strategy.py` estimates the value of each tactical move by completing
random games. It:

- Takes immediate wins.
- Blocks a single immediate opponent win.
- Evaluates each legal tactical move with the configured number of rollouts.
- Returns the move with the highest mean terminal reward.
- Uses a seeded random generator for reproducibility.

The rollout policy is uniformly random; it does not use a tactical rollout
policy.

### Monte Carlo Tree Search

`mcts_strategy.py` performs an upper-confidence-bound (UCT) tree search. Each
iteration includes:

1. Selection using UCT.
2. Expansion of one unvisited move.
3. A random terminal rollout.
4. Backpropagation of the result from the root player's perspective.

The root move is selected primarily by visit count, with mean value used as a
tie-breaker. The implementation also applies the shared immediate win/block
preference.

## Repository structure

| Path | Purpose |
| --- | --- |
| [`connect_four_core.py`](./connect_four_core.py) | Board validation, legal moves, token placement, win/draw detection, and random opponent |
| [`heuristic_strategy.py`](./heuristic_strategy.py) | Parameterized heuristic weights and move selection |
| [`random_search_baseline.py`](./random_search_baseline.py) | Uniform random search over heuristic candidates |
| [`minimax_strategy.py`](./minimax_strategy.py) | Alpha-beta minimax implementation |
| [`monte_carlo_strategy.py`](./monte_carlo_strategy.py) | Random-rollout Monte Carlo strategy |
| [`mcts_strategy.py`](./mcts_strategy.py) | UCT Monte Carlo Tree Search strategy |
| [`connect_four.py`](./connect_four.py) | Match evaluation, replay generation, and command-line interface |
| [`web_play.py`](./web_play.py) | Local browser-based game server using only the Python standard library |
| [`run_experiments.py`](./run_experiments.py) | Repeated round-robin experiments and chart/CSV/JSON output |
| [`test_connect_four.py`](./test_connect_four.py) | Board, move, strategy, replay, and evaluation tests |
| [`test_random_search_baseline.py`](./test_random_search_baseline.py) | Random-search baseline tests |
| [`test_experiments.py`](./test_experiments.py) | Experiment output and report tests |
| [`results/`](./results/) | Generated replays and saved experiment reports |

## Requirements

- Python 3.10 or later is recommended.
- No third-party runtime packages are required.
- PowerShell or another terminal can run the project.

No dependency file or package installation is required for the implementation
or test suite.

## Quick start

From the project root:

```powershell
python connect_four.py --strategy heuristic --games-per-side 10 --seed 7
```

Available strategies are:

- `heuristic`
- `minimax`
- `monte-carlo`
- `mcts`

Useful parameters include `--center-weight`, `--open-windows-weight`, `--depth`,
`--simulations`, `--iterations`, `--exploration`, `--games-per-side`, and
`--seed`.

Example:

```powershell
python connect_four.py --strategy minimax --depth 6 --games-per-side 20 --seed 7
```

### Text replay

Print the initial board and every move in one match against the random-legal
strategy:

```powershell
python connect_four.py --strategy mcts --seed 7 --replay --delay-seconds 0.3
```

The replay always places the selected strategy in Player 1's seat and the
random-legal opponent in Player 2's seat.

### Interactive HTML replay

Generate a self-contained replay with autoplay, stepping, scrubbing, and a
clickable move history:

```powershell
python connect_four.py --strategy mcts --seed 7 --html-replay results\mcts_replay.html
```

Open `results\mcts_replay.html` in a browser. The page uses embedded data and
requires no external libraries.

### Play against a strategy

Start an interactive game against any implemented strategy. The human is Player
1 by default, and the completed game is saved as an interactive HTML replay:

```powershell
python connect_four.py --human --strategy mcts
```

The default replay path is
`results\mcts\human_vs_mcts_replay_1.html`; the number increments to avoid
overwriting earlier games. Human-game replays are stored in the selected
strategy's folder. Choose the
human's seat with `--human-player 1` or `--human-player 2`, select another
strategy with `--strategy heuristic|minimax|monte-carlo|mcts`, or provide a
different replay path with `--html-replay PATH`. Enter a column number from 1
to 7 when prompted; full columns are rejected and prompt again.

### Play in a browser

Start a local browser game against the selected strategy:

```powershell
python connect_four.py --web --strategy mcts
```

The command starts a server at `http://127.0.0.1:8765/` and opens it in the
default browser. The browser interface supports selecting a column, starting a
new game, and choosing whether the human plays first or second. Use
`--human-player 1` or `--human-player 2` to choose the initial seat and
`--port PORT` to use a different local port.

The browser server uses only Python's standard library and does not require any
additional packages. Stop it with `Ctrl+C`.

## Running experiments

Run the complete round-robin experiment:

```powershell
python run_experiments.py --runs 5 --games-per-side 10 --time-budget-ms 100 --output-dir results\week13_full
```

The runner can limit the focal strategies:

```powershell
python run_experiments.py --strategies minimax mcts --runs 5 --games-per-side 10 --time-budget-ms 100 --output-dir results\search_comparison
```

Each selected strategy is matched against the fixed heuristic, the random-legal
baseline, and the other selected strategies. Every matchup is tested in both
board seats. Where supported, a turn-order alternation is also used.

The output directory contains:

- `strategy_results.csv`: one row per strategy/opponent/run.
- `strategy_results.json`: machine-readable run and summary data.
- `strategy_summary.csv`: aggregate statistics by matchup.
- `strategy_scores.svg`: mean score and population standard deviation.
- `strategy_runtime.svg`: mean decision time.
- `strategy_outcomes.svg`: wins, draws, and losses.
- `game_processes\<strategy>\`: an HTML replay of every game, organized by
  participating strategy. Each game is saved in both players' folders, with
  filenames identifying the opponent, run, board seat, and game number.

Each saved game replay is self-contained and can be opened directly in a
browser.

In the saved pilot, `strategy_results.json` reports 5 runs and 1 game per board
seat per run, for 2 games per matchup per run.

## Random-search baseline

Run the random-search candidate generator:

```powershell
python random_search_baseline.py --candidates 20 --games-per-side 10 --seed 0
```

The command prints JSON containing every candidate, its match result, the
evaluation time, and the best candidate found.

## Testing

Run the complete test suite from the project root:

```powershell
python -m unittest discover -v
```

The tests verify:

- Board dimensions and legal token placement.
- Full columns and invalid board states.
- Horizontal, vertical, and diagonal winners.
- Heuristic wins and blocks.
- Immediate tactical decisions for all search methods.
- Reproducibility of seeded Monte Carlo and MCTS strategies.
- Parameter and time-budget validation.
- Match scores and both board-seat measurements.
- Text and self-contained HTML replay output.
- Round-robin result files and SVG structure.

## Evaluation and saved pilot results

The saved pilot at
[`results/round_robin_100ms_pilot/`](./results/round_robin_100ms_pilot/)
used:

- 5 independent runs.
- 1 game in each board seat per matchup per run.
- Alternating starting player.
- A 100 ms per-decision time budget for the search methods.
- Depth 42 for Minimax.
- 100 rollouts per move for Monte Carlo.
- 500 iterations per move for MCTS.
- UCT exploration equal to `sqrt(2)`.

The first strategy in each matchup is the measured perspective:

| Matchup | Win/draw/loss | Mean score |
| --- | ---: | ---: |
| Heuristic vs random-legal | 10-0-0 | 1.00 |
| Minimax vs random-legal | 10-0-0 | 1.00 |
| Monte Carlo vs random-legal | 10-0-0 | 1.00 |
| MCTS vs random-legal | 10-0-0 | 1.00 |
| Minimax vs heuristic | 10-0-0 | 1.00 |
| Monte Carlo vs heuristic | 5-0-5 | 0.50 |
| MCTS vs heuristic | 10-0-0 | 1.00 |
| Minimax vs Monte Carlo | 9-0-1 | 0.90 |
| Minimax vs MCTS | 10-0-0 | 1.00 |
| MCTS vs Monte Carlo | 8-0-2 | 0.80 |

In this pilot, Minimax and MCTS beat the fixed heuristic and Monte Carlo. Monte
Carlo has the largest measured variation against the fixed heuristic and is less
stable than the two stronger search methods.

The implementation can slightly exceed a wall-clock budget at an internal node
or rollout boundary. It records over-budget decisions, so the reported result
can be checked rather than silently hidden.

### Figures

![Strategy score comparison](./results/round_robin_100ms_pilot/strategy_scores.svg)

![Strategy runtime comparison](./results/round_robin_100ms_pilot/strategy_runtime.svg)

![Strategy outcome comparison](./results/round_robin_100ms_pilot/strategy_outcomes.svg)

## Interpretation and limitations

The random-legal opponent is useful as a baseline but is too weak to rank strong
search methods reliably. The direct heuristic and direct search matchups are more
informative, but the pilot is still small: it has only 10 games per matchup,
uses 5 runs, and one game per board seat per run. In the saved pilot, board seat
and starting player are paired, so the results do not fully separate a seat
effect from a starting-player effect.

Consequently, the pilot demonstrates implementation and provides preliminary
evidence, but it does not establish that a method is universally stronger.
Conclusions should be checked with more games, more independent seeds, stronger
opponents, and several time budgets.
