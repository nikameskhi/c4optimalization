"""Evaluate Connect Four strategies against the random-legal-move baseline."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from typing import Callable

from connect_four_core import (
    Board,
    COLUMNS,
    RandomLegalStrategy,
    ROWS,
    Strategy,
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
            result = play_game(*strategies, starting_player=starting_player)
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
    args = parser.parse_args()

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
