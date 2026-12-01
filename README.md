# Connect Four

This project studies how to design and optimize complete playing strategies for Connect Four. A candidate solution is a set of rules or parameters used to choose moves throughout a game, rather than a single move. Strategies will be evaluated against multiple opponents and from both starting positions.

## Problem analysis

Connect Four is a two-player, turn-based, perfect-information game played on a 6-row by 7-column board. On each turn, a player drops a token into a non-full column, where it occupies the lowest available cell. A player wins by connecting four tokens horizontally, vertically, or diagonally; a full board without a winner is a draw.

At a decision point, a strategy receives the board state and the player to move; it derives the legal columns from the board. Whole-strategy evaluation also depends on the selected opponents, match rules, and experiment configuration. The main objective is to maximize average match score:

$$
F(\theta) = \frac{1}{N}\sum_{i=1}^{N} r_i
$$

where each game result $r_i$ is 1 for a win, 0.5 for a draw, and 0 for a loss. Candidate evaluation uses a fixed opponent set and conditions; parameters should be tuned on training games and final results measured on a separate test set.

## Problem classification

- **Numerical, mixed-variable optimization:** heuristic weights are real-valued, while search depth and simulation budgets are integer-valued.
- **Combined and constrained:** the goal is to maximize strategy performance while respecting parameter domains, legal-move rules, and computational limits.
- **Single-objective:** average game score is the objective; computational cost is treated as a constraint in the primary formulation.
- **Deterministic or stochastic evaluation:** game rules and deterministic strategies such as Minimax are deterministic under fixed tie-breaking; Monte Carlo methods introduce randomness through simulations.
- **Static optimization:** the opponent set and evaluation conditions are fixed while optimizing a candidate, even though game states change during play.
- **Black-box with some grey-box information:** candidate quality is observed by playing games, while the game rules and heuristic features are known.

## Candidate strategy representations

The analysis considers several complete strategy designs:

- **Parameterized heuristic:** score legal moves with a weighted function, for example using immediate wins, blocking, center control, threats, and mobility; choose the highest-scoring move.
- **Minimax with alpha-beta pruning:** search to a configured depth and evaluate non-terminal leaf states with a heuristic.
- **Monte Carlo simulations:** estimate each move's value from simulated game continuations.
- **Monte Carlo Tree Search (MCTS):** allocate simulations selectively across a search tree, for example using UCB1.

The board can be represented as a 6×7 matrix containing empty cells and the two players' tokens; a bitboard is an alternative for more efficient operations. All strategies should share the same legal-move generation, move application, and game-end checks.

## Constraints and evaluation

Strategies must select a legal move whenever the game is ongoing, never play in a full column, and stop after a win or draw. Candidate parameters and each method's search or simulation budget must remain within defined bounds. Invalid moves should be recorded as errors or handled using a documented penalty or recovery rule, not silently accepted.

Experiments should use the same opponents, rules, and comparable computational budgets across methods. Each strategy should play as both the first and second player; stochastic methods should be tested with multiple random seeds. Report wins, draws, losses, average score, and relevant costs such as decision time, searched nodes, or simulations.

## Alternative formulations

Possible variants include discrete rather than continuous weights, rule-based strategies, multi-objective optimization of score and decision cost, strategies that adapt during play, and combinations of heuristic evaluation with search. These alternatives change the candidate representation, optimization space, or constraints and should be justified before implementation.

## Project contents

- [assignment2.md](./assignment2.md) – assignment milestones and requirements.
- [analysis.pdf](./analysis.pdf) – problem analysis and initial experiment plan.
- [connect_four.py](./connect_four.py) – command-line game runner and match evaluation.
- [connect_four_core.py](./connect_four_core.py) – board rules, legal moves, baseline opponent, and game loop.
- [heuristic_strategy.py](./heuristic_strategy.py) – parameterized heuristic strategy.
- [minimax_strategy.py](./minimax_strategy.py) – alpha-beta Minimax strategy.
- [monte_carlo_strategy.py](./monte_carlo_strategy.py) – random-rollout Monte Carlo strategy.
- [mcts_strategy.py](./mcts_strategy.py) – Monte Carlo Tree Search strategy.
- [random_search_baseline.py](./random_search_baseline.py) – random search over heuristic weights.
- [run_experiments.py](./run_experiments.py) – repeated, budgeted round-robin experiments.
- [results/round_robin_100ms_pilot/](./results/round_robin_100ms_pilot/) – pilot CSV, JSON, and SVG results.
- [test_connect_four.py](./test_connect_four.py), [test_experiments.py](./test_experiments.py), and [test_random_search_baseline.py](./test_random_search_baseline.py) – model, strategy, and experiment tests.

## Model Implementation and Verification with a Baseline

### Problem model

The model represents a complete playing strategy, rather than a single move. The heuristic
candidate is `x = (center, open_windows)`, with both weights constrained to `[0,1]`. Given a
board and player, it chooses an immediate win first, blocks a single immediate opponent win
when possible, and otherwise maximizes a weighted score based on center control and open
four-cell windows. The 6-by-7 board uses `0` for an empty cell and `1` or `2` for a token.

Candidate quality is measured by playing complete games against a fixed opponent set. A game
score is 1 for a win, 0.5 for a draw, and 0 for a loss. For `W` wins, `D` draws, and `L` losses,
the average score is:

$$
F(x)=\frac{W+0.5D}{W+D+L}
$$

The heuristic selects only from legal columns, while `HeuristicWeights` validates the weight
bounds. The shared game model rejects illegal moves.

### Baseline and method choice

Two simple baselines are used for their respective roles. `random_search_baseline.py` samples
complete heuristic candidates by drawing both weights uniformly from `[0,1]`, evaluates them
under common game conditions, and retains the highest-scoring candidate. In the strategy
experiments, `RandomLegalStrategy` is the game-playing baseline opponent. The search methods
are compared against that opponent, the fixed heuristic, and one another.

The tests verify model behavior such as legal move selection, immediate wins and blocks,
rejection of full columns, parameter validation, and repeatable match evaluation.

## First Results with the Proposed Methods

For this milestone, Minimax with alpha-beta pruning, Monte Carlo rollouts, and MCTS
were implemented and compared with the heuristic and random-legal strategies. The
benchmark runs each method against the random-legal baseline, the fixed heuristic,
and the other selected methods in a round robin. Each match tests both board seats
and balances whether the strategy starts first or second. Stochastic methods use
different seeds across repeated runs.

### Experimental setup

The saved pilot uses five runs, one game per board seat per matchup in each run
(10 games per matchup total), and a 100 ms per-move time budget for the search
methods. Minimax iteratively deepens up to 42 plies; Monte Carlo and MCTS use their
configured rollout/iteration limits but stop when the shared time budget expires.
Decision time and any time-budget overruns are recorded. Results are saved as
CSV, JSON, and SVG files in
[`results/round_robin_100ms_pilot/`](./results/round_robin_100ms_pilot/).

The detailed CSV records wins, draws, and losses by board seat and by starting
order. In this small pilot, each strategy played once from each seat per run, so
seat and starting order are paired; the pilot is not enough to isolate their
individual effects.

### First results

Mean score is calculated as win = 1, draw = 0.5, loss = 0. The table reports
the first strategy's perspective, with pooled win-draw-loss counts over the
10 games and mean score +/- population standard deviation across the five runs.
Decision time is the mean time per move for that first strategy.

| Matchup | W-D-L | Mean score +/- SD | Mean ms/decision |
| --- | ---: | ---: | ---: |
| Heuristic vs random-legal | 10-0-0 | 1.00 +/- 0.00 | 0.8 |
| Minimax vs random-legal | 10-0-0 | 1.00 +/- 0.00 | 79.6 |
| Monte Carlo vs random-legal | 10-0-0 | 1.00 +/- 0.00 | 82.6 |
| MCTS vs random-legal | 10-0-0 | 1.00 +/- 0.00 | 77.8 |
| Minimax vs heuristic | 10-0-0 | 1.00 +/- 0.00 | 88.3 |
| Monte Carlo vs heuristic | 5-0-5 | 0.50 +/- 0.32 | 87.4 |
| MCTS vs heuristic | 10-0-0 | 1.00 +/- 0.00 | 81.4 |
| Minimax vs Monte Carlo | 9-0-1 | 0.90 +/- 0.20 | 80.4 |
| Minimax vs MCTS | 10-0-0 | 1.00 +/- 0.00 | 82.7 |
| MCTS vs Monte Carlo | 8-0-2 | 0.80 +/- 0.24 | 81.4 |

Across the search matchups shown, mean decision times range from 77.8 to 88.3 ms.
Some decisions slightly exceeded 100 ms because the search stops at internal node
or rollout boundaries; the largest recorded decision in the pilot was about
101.2 ms.

Seat and starting-order scores against the heuristic are shown separately below.
Each value is the mean score for that subset across five games (one per run).

| Method vs heuristic | Seat 1 | Seat 2 | Started first | Started second |
| --- | ---: | ---: | ---: | ---: |
| Minimax | 1.00 | 1.00 | 1.00 | 1.00 |
| Monte Carlo | 0.60 | 0.40 | 0.60 | 0.40 |
| MCTS | 1.00 | 1.00 | 1.00 | 1.00 |

In this pilot, seat and starting order are paired: the single game from seat 1
also starts first, and the single game from seat 2 starts second. Thus the split
table reports the observed subsets but does not isolate a seat effect from a
starting-player effect.

#### Figures

![Mean score by strategy matchup; error bars show one standard deviation.](./results/round_robin_100ms_pilot/strategy_scores.svg)

*Figure 1. Strategy scores by opponent across the five pilot runs.*

![Mean decision time per move by strategy matchup.](./results/round_robin_100ms_pilot/strategy_runtime.svg)

*Figure 2. Mean decision time per move; the search methods share a 100 ms budget.*

![Mean wins, draws, and losses by strategy matchup.](./results/round_robin_100ms_pilot/strategy_outcomes.svg)

*Figure 3. Mean game outcomes per run.*

See the [summary table](./results/round_robin_100ms_pilot/strategy_summary.csv)
and [per-run results](./results/round_robin_100ms_pilot/strategy_results.csv) for
all recorded metrics.

### Assessment and next steps

All three search methods beat the random-legal baseline in this pilot, but that
opponent is too weak to distinguish their quality. The stronger comparisons are
more informative: Minimax and MCTS each scored 1.00 against the fixed heuristic,
while Monte Carlo scored 0.50 and had the greatest run-to-run variation in that
matchup. In direct comparisons, Minimax scored 0.90 against Monte Carlo and 1.00
against MCTS; MCTS scored 0.80 against Monte Carlo. This is preliminary evidence
that Minimax and MCTS are promising under the tested budget, while Monte Carlo's
performance appears less reliable. The results are still preliminary: only 10
games were played per matchup, and the seat/start split is confounded in this
pilot.

For the final evaluation, we will run more games per matchup so that each seat is tested
with both starting orders, repeat across more seeds, and vary the common time
budget. We will recheck whether the methods' ranking persists against stronger opponents.
Monte Carlo's variable result against the heuristic also motivates testing a
rollout policy that uses tactical moves rather than uniformly random moves.

Run the larger experiment from the project root:

```powershell
python run_experiments.py --runs 5 --games-per-side 10 --time-budget-ms 100 --output-dir results\week11_full
```

Use `--strategies` to select the methods evaluated as focal strategies. They are
matched against the heuristic, random-legal baseline, and the other selected
strategies. The output directory contains per-run and summary CSV/JSON data plus
score, runtime, and outcome charts.
