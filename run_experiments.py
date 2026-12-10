"""Run repeated strategy evaluations and save CSV, JSON, and SVG reports."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

from connect_four import ReplayMove, evaluate_match, write_recorded_html_replay
from connect_four_core import GameResult, RandomLegalStrategy, Strategy
from heuristic_strategy import HeuristicWeights, choose_move
from mcts_strategy import MCTSStrategy
from minimax_strategy import MinimaxStrategy
from monte_carlo_strategy import MonteCarloStrategy

STRATEGIES = ("heuristic", "minimax", "monte-carlo", "mcts")


@dataclass(frozen=True)
class ExperimentRun:
    strategy: str
    opponent: str
    run: int
    seed: int
    parameters: str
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


def _strategy_factory(
    name: str,
    weights: HeuristicWeights,
    depth: int,
    simulations: int,
    iterations: int,
    exploration: float,
    time_budget_seconds: float,
) -> tuple[Callable[[int], Strategy], dict[str, object]]:
    if name == "heuristic":
        return (
            lambda _seed: lambda board, player: choose_move(board, player, weights),
            {"weights": asdict(weights)},
        )
    if name == "minimax":
        return (
            lambda _seed: MinimaxStrategy(
                depth=depth,
                weights=weights,
                time_budget_seconds=time_budget_seconds,
            ),
            {
                "depth_limit": depth,
                "time_budget_ms": time_budget_seconds * 1000,
                "weights": asdict(weights),
            },
        )
    if name == "monte-carlo":
        return (
            lambda seed: MonteCarloStrategy(
                simulations=simulations,
                seed=seed,
                time_budget_seconds=time_budget_seconds,
            ),
            {
                "simulation_limit_per_move": simulations,
                "time_budget_ms": time_budget_seconds * 1000,
            },
        )
    if name == "mcts":
        return (
            lambda seed: MCTSStrategy(
                iterations=iterations,
                exploration=exploration,
                seed=seed,
                time_budget_seconds=time_budget_seconds,
            ),
            {
                "iteration_limit_per_move": iterations,
                "exploration": exploration,
                "time_budget_ms": time_budget_seconds * 1000,
            },
        )
    if name == "random-legal":
        return (
            lambda seed: RandomLegalStrategy(seed),
            {"strategy": "uniform random legal move"},
        )
    raise ValueError(f"unknown strategy: {name}")


def run_experiments(
    strategies: Sequence[str],
    runs: int,
    games_per_side: int,
    seed: int,
    output_dir: Path,
    depth: int = 42,
    simulations: int = 100,
    iterations: int = 500,
    exploration: float = math.sqrt(2),
    time_budget_ms: float = 100.0,
    center_weight: float = 0.5,
    open_windows_weight: float = 0.5,
) -> tuple[list[ExperimentRun], dict[str, dict[str, float]]]:
    if not strategies:
        raise ValueError("select at least one strategy")
    if any(strategy not in STRATEGIES for strategy in strategies):
        raise ValueError(f"strategies must be selected from: {', '.join(STRATEGIES)}")
    if type(runs) is not int or runs <= 0:
        raise ValueError("runs must be a positive integer")
    if type(games_per_side) is not int or games_per_side <= 0:
        raise ValueError("games_per_side must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if (
        isinstance(time_budget_ms, bool)
        or not isinstance(time_budget_ms, (int, float))
        or not math.isfinite(time_budget_ms)
        or time_budget_ms <= 0
    ):
        raise ValueError("time_budget_ms must be a finite positive number")

    weights = HeuristicWeights(center_weight, open_windows_weight)
    rows = []
    time_budget_seconds = time_budget_ms / 1000
    participants = list(dict.fromkeys([*strategies, "heuristic", "random-legal"]))
    matchups = [
        (left, right)
        for index, left in enumerate(participants)
        for right in participants[index + 1 :]
        if left in strategies or right in strategies
    ]

    def create_factory(name: str) -> tuple[Callable[[int], Strategy], dict[str, object]]:
        return _strategy_factory(
            name,
            weights,
            depth,
            simulations,
            iterations,
            exploration,
            time_budget_seconds,
        )

    for left_name, right_name in matchups:
        left_factory, left_parameters = create_factory(left_name)
        right_factory, right_parameters = create_factory(right_name)
        for run_number in range(runs):
            run_seed = seed + run_number * 10_000
            start = time.perf_counter()

            def save_game_process(
                left_seat: int,
                game_number: int,
                _starting_player: int,
                result: GameResult,
                moves: tuple[ReplayMove, ...],
                player_labels: tuple[str, str],
            ) -> None:
                for strategy_name, opponent_name, seat in (
                    (left_name, right_name, left_seat),
                    (right_name, left_name, 3 - left_seat),
                ):
                    replay_path = (
                        output_dir
                        / "game_processes"
                        / strategy_name
                        / f"run-{run_number + 1:03d}_vs-{opponent_name}"
                        f"_seat-{seat}_game-{game_number:03d}.html"
                    )
                    write_recorded_html_replay(
                        result,
                        moves,
                        replay_path,
                        player_labels,
                    )

            left_result, right_result = evaluate_match(
                left_factory,
                right_factory,
                games_per_side=games_per_side,
                seed=run_seed,
                time_budget_seconds=time_budget_seconds,
                game_observer=save_game_process,
                strategy_labels=(left_name, right_name),
            )
            match_elapsed = time.perf_counter() - start
            print(
                f"{left_name} vs {right_name} run {run_number + 1}/{runs} "
                f"done in {match_elapsed:.1f}s",
                flush=True,
            )
            for strategy_name, opponent_name, parameters, result in (
                (left_name, right_name, left_parameters, left_result),
                (right_name, left_name, right_parameters, right_result),
            ):
                rows.append(
                    ExperimentRun(
                        strategy=strategy_name,
                        opponent=opponent_name,
                        run=run_number + 1,
                        seed=run_seed,
                        parameters=json.dumps(parameters, sort_keys=True),
                        wins=result.wins,
                        draws=result.draws,
                        losses=result.losses,
                        games=result.games,
                        score=result.score,
                        first_player_games=result.first_player_games,
                        second_player_games=result.second_player_games,
                        started_first_games=result.started_first_games,
                        started_second_games=result.started_second_games,
                        seat_1_wins=result.seat_1_wins,
                        seat_1_draws=result.seat_1_draws,
                        seat_1_losses=result.seat_1_losses,
                        seat_2_wins=result.seat_2_wins,
                        seat_2_draws=result.seat_2_draws,
                        seat_2_losses=result.seat_2_losses,
                        started_first_wins=result.started_first_wins,
                        started_first_draws=result.started_first_draws,
                        started_first_losses=result.started_first_losses,
                        started_second_wins=result.started_second_wins,
                        started_second_draws=result.started_second_draws,
                        started_second_losses=result.started_second_losses,
                        decision_seconds=result.decision_seconds,
                        decisions=result.decisions,
                        max_decision_seconds=result.max_decision_seconds,
                        over_budget_decisions=result.over_budget_decisions,
                    )
                )

    summaries = summarize_runs(rows)
    save_results(
        rows,
        summaries,
        output_dir,
        runs,
        games_per_side,
        seed,
        time_budget_ms,
    )
    return rows, summaries


def summarize_runs(rows: Sequence[ExperimentRun]) -> dict[str, dict[str, float]]:
    grouped: dict[tuple[str, str], list[ExperimentRun]] = {}
    for row in rows:
        grouped.setdefault((row.strategy, row.opponent), []).append(row)

    summaries = {}
    for (strategy, opponent), matchup_runs in grouped.items():
        scores = [row.score for row in matchup_runs]
        matchup = f"{strategy} vs {opponent}"
        # Population deviation describes the observed set of independent runs.
        summaries[matchup] = {
            "runs": float(len(matchup_runs)),
            "mean_score": statistics.mean(scores),
            "score_standard_deviation": statistics.pstdev(scores),
            "mean_wins": statistics.mean(row.wins for row in matchup_runs),
            "mean_draws": statistics.mean(row.draws for row in matchup_runs),
            "mean_losses": statistics.mean(row.losses for row in matchup_runs),
            "mean_decision_seconds": statistics.mean(
                row.decision_seconds for row in matchup_runs
            ),
            "decision_seconds_standard_deviation": statistics.pstdev(
                row.decision_seconds for row in matchup_runs
            ),
            "mean_seconds_per_decision": statistics.mean(
                row.decision_seconds / row.decisions for row in matchup_runs
            ),
            "seconds_per_decision_standard_deviation": statistics.pstdev(
                row.decision_seconds / row.decisions for row in matchup_runs
            ),
            "max_observed_decision_seconds": max(
                row.max_decision_seconds for row in matchup_runs
            ),
            "mean_over_budget_decisions": statistics.mean(
                row.over_budget_decisions for row in matchup_runs
            ),
            "mean_seat_1_score": statistics.mean(
                (row.seat_1_wins + 0.5 * row.seat_1_draws)
                / row.first_player_games
                for row in matchup_runs
            ),
            "mean_seat_2_score": statistics.mean(
                (row.seat_2_wins + 0.5 * row.seat_2_draws)
                / row.second_player_games
                for row in matchup_runs
            ),
            "mean_started_first_score": statistics.mean(
                (row.started_first_wins + 0.5 * row.started_first_draws)
                / row.started_first_games
                for row in matchup_runs
            ),
            "mean_started_second_score": statistics.mean(
                (row.started_second_wins + 0.5 * row.started_second_draws)
                / row.started_second_games
                for row in matchup_runs
            ),
        }
    return summaries

def _write_outcomes_svg(
    summaries: dict[str, dict[str, float]],
    path: Path,
    title: str = "Connect Four game outcomes",
) -> None:
    items = list(summaries.items())
    width, height = max(900, 200 * len(items) + 125), 520
    left, right, top, bottom = 90, 35, 75, 110
    plot_width = width - left - right
    plot_height = height - top - bottom
    outcomes = (
        ("mean_wins", "Wins", "#70AD47"),
        ("mean_draws", "Draws", "#A5A5A5"),
        ("mean_losses", "Losses", "#C0504D"),
    )
    band_width = plot_width / max(len(items), 1)
    bar_width = min(90, band_width * 0.55)
    maximum = max(
        (sum(summary[key] for key, _, _ in outcomes) for _, summary in items),
        default=1.0,
    )
    maximum = max(maximum, 1e-9)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">',
        f"<title>{html.escape(title)}</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="32" text-anchor="middle" '
        'font-family="sans-serif" font-size="22" font-weight="bold">'
        f"{html.escape(title)}</text>",
        "<desc>Mean wins, draws and losses per run for each strategy.</desc>",
    ]

    # Legend
    for i, (_, label, color) in enumerate(outcomes):
        x = left + i * 100
        parts.extend((
            f'<rect x="{x}" y="48" width="14" height="14" fill="{color}"/>',
            f'<text x="{x + 20}" y="60" font-family="sans-serif" '
            f'font-size="13">{label}</text>',
        ))

    # Grid and y-axis
    for tick in range(6):
        value = maximum * tick / 5
        y = top + plot_height * (1 - value / maximum)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" '
            f'y2="{y:.1f}" stroke="#d9d9d9"/>'
        )
        parts.append(
            f'<text x="{left - 12}" y="{y + 5:.1f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="13">{value:.1f}</text>'
        )
    parts.extend((
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" '
        'stroke="#333"/>',
        f'<line x1="{left}" y1="{top + plot_height}" '
        f'x2="{left + plot_width}" y2="{top + plot_height}" stroke="#333"/>',
        f'<text x="22" y="{top + plot_height / 2}" transform="rotate(-90 22 '
        f'{top + plot_height / 2})" text-anchor="middle" font-family="sans-serif" '
        'font-size="14">Mean games per run</text>',
    ))

    # Stacked bars (wins at the bottom, then draws, then losses)
    for index, (strategy, summary) in enumerate(items):
        center_x = left + band_width * (index + 0.5)
        bar_x = center_x - bar_width / 2
        y_bottom = top + plot_height
        for key, _, color in outcomes:
            value = summary[key]
            segment_height = value / maximum * plot_height
            y_top = y_bottom - segment_height
            parts.append(
                f'<rect x="{bar_x:.1f}" y="{y_top:.1f}" width="{bar_width:.1f}" '
                f'height="{segment_height:.1f}" fill="{color}"/>'
            )
            if value > 0 and segment_height >= 18:
                parts.append(
                    f'<text x="{center_x:.1f}" y="{y_top + segment_height / 2 + 5:.1f}" '
                    'text-anchor="middle" font-family="sans-serif" font-size="13" '
                    f'fill="white" font-weight="bold">{value:.2f}</text>'
                )
            y_bottom = y_top
        parts.append(
            f'<text x="{center_x:.1f}" y="{top + plot_height + 25}" '
            'text-anchor="middle" font-family="sans-serif" font-size="14">'
            f"{html.escape(strategy)}</text>"
        )

    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")

def _write_svg(
    summaries: dict[str, dict[str, float]],
    path: Path,
    metric: str = "mean_score",
    deviation_metric: str = "score_standard_deviation",
    title: str = "Connect Four strategy comparison",
    axis_label: str = "Mean score (win=1, draw=0.5, loss=0)",
) -> None:
    # Keep chart output dependency-free so reports work in a standard Python install.
    items = list(summaries.items())
    width, height = max(900, 200 * len(items) + 125), 520
    left, right, top, bottom = 90, 35, 75, 110
    plot_width = width - left - right
    plot_height = height - top - bottom
    colors = ("#4472C4", "#70AD47", "#ED7D31", "#8064A2")
    band_width = plot_width / max(len(items), 1)
    bar_width = min(90, band_width * 0.55)
    maximum = 1.0 if metric == "mean_score" else max(
        (summary[metric] + summary[deviation_metric] for _, summary in items),
        default=1.0,
    ) * 1.1
    maximum = max(maximum, 1e-9)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">',
        f"<title>{html.escape(title)}</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="32" text-anchor="middle" '
        'font-family="sans-serif" font-size="22" font-weight="bold">'
        f"{html.escape(title)}</text>",
        f'<desc>{html.escape(axis_label)} averaged over repeated runs with '
        "one-standard-deviation error bars.</desc>",
    ]

    for tick in range(6):
        value = maximum * tick / 5
        y = top + plot_height * (1 - value / maximum)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" '
            f'y2="{y:.1f}" stroke="#d9d9d9"/>'
        )
        parts.append(
            f'<text x="{left - 12}" y="{y + 5:.1f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="13">{value:.2f}</text>'
        )
    parts.extend((
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" '
        'stroke="#333"/>',
        f'<line x1="{left}" y1="{top + plot_height}" '
        f'x2="{left + plot_width}" y2="{top + plot_height}" stroke="#333"/>',
        f'<text x="22" y="{top + plot_height / 2}" transform="rotate(-90 22 '
        f'{top + plot_height / 2})" text-anchor="middle" font-family="sans-serif" '
        f'font-size="14">{html.escape(axis_label)}</text>',
    ))

    for index, (strategy, summary) in enumerate(items):
        center_x = left + band_width * (index + 0.5)
        value = summary[metric]
        deviation = summary[deviation_metric]
        bar_height = value / maximum * plot_height
        bar_x = center_x - bar_width / 2
        bar_y = top + plot_height - bar_height
        color = colors[index % len(colors)]
        lower = max(0.0, value - deviation)
        upper = min(maximum, value + deviation)
        error_top = top + plot_height * (1 - upper / maximum)
        error_bottom = top + plot_height * (1 - lower / maximum)
        label = html.escape(strategy)
        value_label = (
            f"{value:.3f} ± {deviation:.3f}"
            if metric == "mean_score"
            else f"{value:.2f} ± {deviation:.2f} s"
        )
        parts.extend((
            f'<rect x="{bar_x:.1f}" y="{bar_y:.1f}" width="{bar_width:.1f}" '
            f'height="{bar_height:.1f}" fill="{color}"/>',
            f'<line x1="{center_x:.1f}" y1="{error_top:.1f}" '
            f'x2="{center_x:.1f}" y2="{error_bottom:.1f}" stroke="#222" '
            'stroke-width="2"/>',
            f'<line x1="{center_x - 8:.1f}" y1="{error_top:.1f}" '
            f'x2="{center_x + 8:.1f}" y2="{error_top:.1f}" stroke="#222" '
            'stroke-width="2"/>',
            f'<line x1="{center_x - 8:.1f}" y1="{error_bottom:.1f}" '
            f'x2="{center_x + 8:.1f}" y2="{error_bottom:.1f}" stroke="#222" '
            'stroke-width="2"/>',
            f'<text x="{center_x:.1f}" y="{top + plot_height + 25}" '
            f'text-anchor="middle" font-family="sans-serif" font-size="14">{label}</text>',
            f'<text x="{center_x:.1f}" y="{max(top + 16, bar_y - 10):.1f}" '
            f'text-anchor="middle" font-family="sans-serif" font-size="13">'
            f'{value_label}</text>',
        ))

    parts.extend((
        f'<text x="{width / 2}" y="{height - 24}" text-anchor="middle" '
        'font-family="sans-serif" font-size="13">'
        f'{int(next(iter(summaries.values()))["runs"] if summaries else 0)} runs per strategy; '
        "error bars show one standard deviation</text>",
        "</svg>",
    ))
    path.write_text("\n".join(parts), encoding="utf-8")


def save_results(
    rows: Sequence[ExperimentRun],
    summaries: dict[str, dict[str, float]],
    output_dir: Path,
    runs: int,
    games_per_side: int,
    seed: int,
    time_budget_ms: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    # Save detail, aggregate tables, and charts so results are easy to inspect.
    csv_path = output_dir / "strategy_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)

    summary_csv_path = output_dir / "strategy_summary.csv"
    with summary_csv_path.open("w", newline="", encoding="utf-8") as file:
        fieldnames = ["strategy", "opponent", *next(iter(summaries.values())).keys()]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for matchup, summary in summaries.items():
            strategy, opponent = matchup.split(" vs ", 1)
            writer.writerow({"strategy": strategy, "opponent": opponent, **summary})

    report = {
        "baseline": "random_legal",
        "opponents": sorted({row.opponent for row in rows}),
        "runs_per_strategy": runs,
        "games_per_side_per_run": games_per_side,
        "per_decision_time_budget_ms": time_budget_ms,
        "seed": seed,
        "score_definition": "win=1, draw=0.5, loss=0",
        "runs": [asdict(row) for row in rows],
        "summary": summaries,
    }
    (output_dir / "strategy_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    _write_svg(summaries, output_dir / "strategy_scores.svg")
    _write_svg(
        summaries,
        output_dir / "strategy_runtime.svg",
        metric="mean_seconds_per_decision",
        deviation_metric="seconds_per_decision_standard_deviation",
        title="Connect Four mean decision time",
        axis_label="Mean decision time (seconds)",
    )
    _write_outcomes_svg(summaries, output_dir / "strategy_outcomes.svg")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=STRATEGIES,
        default=list(STRATEGIES),
    )
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--games-per-side", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--depth", type=int, default=42)
    parser.add_argument("--simulations", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--exploration", type=float, default=math.sqrt(2))
    parser.add_argument("--time-budget-ms", type=float, default=100.0)
    parser.add_argument("--center-weight", type=float, default=0.5)
    parser.add_argument("--open-windows-weight", type=float, default=0.5)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    rows, summaries = run_experiments(
        strategies=args.strategies,
        runs=args.runs,
        games_per_side=args.games_per_side,
        seed=args.seed,
        output_dir=args.output_dir,
        depth=args.depth,
        simulations=args.simulations,
        iterations=args.iterations,
        exploration=args.exploration,
        time_budget_ms=args.time_budget_ms,
        center_weight=args.center_weight,
        open_windows_weight=args.open_windows_weight,
    )
    print(json.dumps({
        "runs_saved": len(rows),
        "summary": summaries,
        "output_dir": str(args.output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
