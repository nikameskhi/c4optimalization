# Connect Four

This project studies how to design and optimize complete playing strategies for Connect Four. A candidate solution is a set of rules or parameters used to choose moves throughout a game, rather than a single move. Strategies will be evaluated against multiple opponents and from both starting positions.

## Problem analysis

Connect Four is a two-player, turn-based, perfect-information game played on a 6-row by 7-column board. On each turn, a player drops a token into a non-full column, where it occupies the lowest available cell. A player wins by connecting four tokens horizontally, vertically, or diagonally; a full board without a winner is a draw.

At a decision point, the strategy receives the board state, the player to move, and the legal moves. Whole-strategy evaluation also depends on the selected opponents, match rules, and experiment configuration. The main formulation is to find strategy parameters $\theta$ that maximize average match score:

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

- `analysis.pdf` – detailed analysis of the problem and proposed experiment plan.
- `connect_four.py` – command-line runner and match evaluation.
- `connect_four_core.py` – board rules, legal moves, random baseline, and game loop.
- `heuristic_strategy.py` – weighted heuristic strategy.
- `random_search_baseline.py` – random generation and evaluation of heuristic candidates.
- `test_connect_four.py` – rule, constraint, strategy, and evaluation checks.
- `test_random_search_baseline.py` – candidate generation and baseline checks.
- `part_2/` – self-contained Week 9 model, baseline, comparison runner, and instructions.

## Model Implementation and Verification with a Baseline

### Problem model

The implemented representation is a complete **parameterized heuristic strategy**. A candidate is
`x = (center, open_windows)`, where both weights belong to `[0,1]`. The strategy takes a legal
move by choosing an immediate win first, an immediate block second, and otherwise maximizing
the weighted sum of center control and open four-cell windows. The 6-by-7 board uses `0` for an
empty cell and `1` or `2` for a player's token.

For candidate `x`, evaluation plays a fixed number of games against `RandomLegalStrategy`:

$$
F(x)=\frac{W+0.5D}{W+D+L}
$$

where `W`, `D`, and `L` are wins, draws, and losses. Each candidate is tested in both board seats
and with alternating starting players. Thus the score is win = 1, draw = 0.5, and loss = 0.
Every move is legal by construction, while weight bounds are enforced by
`HeuristicWeights.__post_init__`. Illegal moves raise `ValueError` in the shared game model.

### Baseline and method choice

The Week 9 baseline is **uniform random search** implemented in `random_search_baseline.py`.
It generates complete candidates by sampling both weights independently and uniformly from
`[0,1]`, evaluates a fixed set of candidates under the same seed and game conditions, and selects
the highest-scoring candidate. Sampling inside the feasible domain avoids repairs and constraint
penalties. The random-legal opponent is used for evaluation, not as the candidate generator.

Uniform random search is a suitable first comparison method because it directly exercises the
candidate representation and evaluation procedure while requiring no problem-specific search
assumptions. It also provides a low-complexity reference for later optimization methods.

### Concrete verification and comparison

The baseline runner in `part_2/run_part2.py` performs the model check and a concrete comparison:

```powershell
cd part_2
python run_part2.py --candidates 20 --games-per-side 10 --seed 41
python -m unittest -v
```

The runner evaluates both the random-search winner and a default heuristic candidate
`(center = 0.5, open_windows = 0.5)` under identical seeds, opponent, game counts, and board seats.
It writes the candidate scores, wins/draws/losses, evaluation times, and comparison summary to
`part_2/results/part2_comparison.json`.

Representative model tests verify that all seven columns are legal on an empty board, winning and
blocking moves are chosen correctly, full columns are rejected, and candidate weights outside
`[0,1]` are rejected. For a small run with 10 candidates and 4 games per side, seed 41, the first
sampled candidate had weights `(0.3810, 0.2307)` and won 7 of 8 games against the random opponent,
for a score of 0.875. In the same run, the random-search winner and the default `(0.5, 0.5)`
candidate both scored 0.875 (7 wins, 1 loss). Thus random search tied the default candidate
in this small smoke test. This run verifies that candidate evaluation
follows the specified objective and provides a comparison under equal game conditions, but its
small size and weak opponent mean it is not evidence of generally better or worse weights.

### Further methods proposed for later milestones

1. **Minimax with alpha-beta pruning.** Search a fixed number of future moves, handle immediate
   wins and blocks, and evaluate leaf states with a weighted heuristic. It is suitable because
   Connect Four is a deterministic perfect-information game. Adaptations include a configurable
   depth, terminal-state scoring, and equal opponent and seed settings for fair comparison.

2. **Monte Carlo.** Estimate each legal move from a fixed number of randomly completed games.
   It is suitable for evaluating uncertain future outcomes without traversing the whole game
   tree. The adaptation will use a fixed simulation budget, seeded random rollouts, and immediate
   tactical handling.

3. **Monte Carlo Tree Search (MCTS).** Build a search tree using UCT selection and random
   rollouts. It is suitable because it allocates simulations selectively to promising positions
   while retaining exploration. The adaptation will use a fixed iteration budget, a configurable
   exploration constant, and seeded rollouts for reproducibility.

All three search methods are implemented in `minimax_strategy.py`,
`monte_carlo_strategy.py`, and `mcts_strategy.py`.

## First Results with the Proposed Methods

For this milestone, Minimax with alpha-beta pruning, Monte Carlo rollouts, and MCTS
were implemented and compared with the heuristic and random-legal strategies. The
benchmark runs each method against the random-legal baseline, the fixed heuristic,
and the other selected methods in a round robin. Each match evaluates both board
seats and alternates the starting player. Stochastic methods use different seeds
across repeated runs.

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

Mean score is calculated as win = 1, draw = 0.5, loss = 0. The table gives mean
score and population standard deviation across the five pilot runs:

| Matchup (score from the first strategy's perspective) | Mean score |
| --- | ---: |
| Heuristic vs random-legal | 1.00 +/- 0.00 |
| Minimax vs random-legal | 1.00 +/- 0.00 |
| Monte Carlo vs random-legal | 1.00 +/- 0.00 |
| MCTS vs random-legal | 1.00 +/- 0.00 |
| Minimax vs heuristic | 1.00 +/- 0.00 |
| Monte Carlo vs heuristic | 0.50 +/- 0.32 |
| MCTS vs heuristic | 1.00 +/- 0.00 |
| Minimax vs Monte Carlo | 0.90 +/- 0.20 |
| Minimax vs MCTS | 1.00 +/- 0.00 |
| MCTS vs Monte Carlo | 0.80 +/- 0.24 |

Against the fixed heuristic, mean decision times were 88.3 ms for Minimax,
87.4 ms for Monte Carlo, and 81.4 ms for MCTS. The common budget makes their
computational allowances comparable, while the measured times show how much of
that allowance each method used. Some decisions slightly exceeded 100 ms because
the search stops at internal node or rollout boundaries; the largest recorded
decision in the pilot was about 101.2 ms.

### Assessment and next steps

All three search methods beat the random-legal baseline in this pilot, but that
opponent is too weak to distinguish their quality. The stronger comparisons are
more informative: Minimax and MCTS each scored 1.00 against the fixed heuristic,
while Monte Carlo scored 0.50 and had the greatest run-to-run variation in that
matchup. In direct comparisons, Minimax scored 0.90 against Monte Carlo and 1.00
against MCTS; MCTS scored 0.80 against Monte Carlo. This is preliminary evidence
that Minimax and MCTS are promising under the tested budget, while Monte Carlo's
performance appears less reliable.

Run the larger experiment from the project root:

```powershell
python run_experiments.py --runs 5 --games-per-side 10 --time-budget-ms 100 --output-dir results\week11_full
```

Use `--strategies` to select the methods included in the round robin. The output
directory contains per-run and summary CSV/JSON data plus score, runtime, and
outcome charts.
