"""Tests for repeated experiments and generated result files."""

import csv
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from run_experiments import STRATEGIES, run_experiments


class ExperimentRunnerTests(unittest.TestCase):
    """Check that the runner produces parseable data and charts."""

    def test_runs_all_strategies_and_writes_reports(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            rows, summaries = run_experiments(
                strategies=STRATEGIES,
                runs=1,
                games_per_side=1,
                seed=31,
                output_dir=output_dir,
                depth=1,
                simulations=1,
                iterations=2,
                time_budget_ms=1,
            )

            self.assertEqual(len(rows), 20)
            self.assertIn("minimax vs random-legal", summaries)
            self.assertIn("minimax vs heuristic", summaries)
            self.assertIn("minimax vs mcts", summaries)
            self.assertTrue(all(row.games == 2 for row in rows))
            by_matchup = {
                (row.strategy, row.opponent): row
                for row in rows
            }
            for row in rows:
                reverse = by_matchup[(row.opponent, row.strategy)]
                self.assertEqual(row.wins, reverse.losses)
                self.assertEqual(row.losses, reverse.wins)
                self.assertEqual(row.draws, reverse.draws)
                self.assertEqual(row.score + reverse.score, 1.0)
                self.assertEqual(row.seat_1_wins, reverse.seat_2_losses)
                self.assertEqual(row.started_first_wins, reverse.started_second_losses)
                self.assertEqual(
                    row.seat_1_wins + row.seat_1_draws + row.seat_1_losses,
                    row.first_player_games,
                )
                self.assertEqual(
                    row.seat_2_wins + row.seat_2_draws + row.seat_2_losses,
                    row.second_player_games,
                )
                self.assertEqual(
                    row.started_first_wins
                    + row.started_first_draws
                    + row.started_first_losses,
                    row.started_first_games,
                )
                self.assertEqual(
                    row.started_second_wins
                    + row.started_second_draws
                    + row.started_second_losses,
                    row.started_second_games,
                )

            with (output_dir / "strategy_results.csv").open(
                newline="", encoding="utf-8"
            ) as file:
                csv_rows = list(csv.DictReader(file))
            self.assertEqual(len(csv_rows), 20)
            self.assertIn("seat_1_wins", csv_rows[0])
            self.assertIn("started_first_losses", csv_rows[0])

            report = json.loads(
                (output_dir / "strategy_results.json").read_text(encoding="utf-8")
            )
            self.assertEqual(report["runs_per_strategy"], 1)
            self.assertEqual(report["per_decision_time_budget_ms"], 1)
            self.assertEqual(len(report["runs"]), 20)

            with (output_dir / "strategy_summary.csv").open(
                newline="", encoding="utf-8"
            ) as file:
                summary_rows = list(csv.DictReader(file))
            self.assertEqual(len(summary_rows), 20)
            self.assertIn("opponent", summary_rows[0])

            chart = ET.parse(output_dir / "strategy_scores.svg").getroot()
            self.assertEqual(chart.tag, "{http://www.w3.org/2000/svg}svg")
            runtime_chart = ET.parse(output_dir / "strategy_runtime.svg").getroot()
            self.assertEqual(runtime_chart.tag, "{http://www.w3.org/2000/svg}svg")

            process_root = output_dir / "game_processes"
            process_files = list(process_root.rglob("*.html"))
            self.assertEqual(len(process_files), 40)
            for strategy in (*STRATEGIES, "random-legal"):
                self.assertTrue((process_root / strategy).is_dir())
                self.assertTrue(list((process_root / strategy).glob("*.html")))

            replay_html = process_files[0].read_text(encoding="utf-8")
            replay_json = replay_html.split("const replay = ", 1)[1].split(
                ";\ndocument", 1
            )[0]
            replay = json.loads(replay_json)
            self.assertEqual(len(replay["frames"]), len(replay["moves"]) + 1)
            self.assertEqual(set(replay["players"]), {"1", "2"})


if __name__ == "__main__":
    unittest.main()
