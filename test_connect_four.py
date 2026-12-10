"""Tests for board rules, strategy behavior, and match evaluation."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from connect_four import (
    _clear_terminal,
    _next_human_replay_path,
    evaluate_candidate,
    evaluate_strategy,
    play_human_game,
    play_replay,
    render_board,
    write_html_replay,
)
from connect_four_core import (
    RandomLegalStrategy,
    drop_token,
    legal_moves,
    new_board,
    winner,
)
from heuristic_strategy import HeuristicWeights, choose_move
from mcts_strategy import MCTSStrategy
from minimax_strategy import MinimaxStrategy
from monte_carlo_strategy import MonteCarloStrategy


class ConnectFourTests(unittest.TestCase):
    """Verify legal play and expected strategy decisions on small positions."""

    def test_move_lands_in_lowest_empty_cell(self):
        board = drop_token(new_board(), 3, 1)
        board = drop_token(board, 3, 2)
        self.assertEqual(board[5][3], 1)
        self.assertEqual(board[4][3], 2)
        self.assertEqual(board[3][3], 0)

    def test_full_column_is_not_legal(self):
        board = new_board()
        for player in (1, 2, 1, 2, 1, 2):
            board = drop_token(board, 0, player)
        self.assertNotIn(0, legal_moves(board))
        with self.assertRaisesRegex(ValueError, "is full"):
            drop_token(board, 0, 1)

    def test_detects_horizontal_win(self):
        board = new_board()
        for column in range(4):
            board = drop_token(board, column, 1)
        self.assertEqual(winner(board), 1)

    def test_heuristic_takes_immediate_win(self):
        board = new_board()
        for player, column in ((1, 0), (2, 6), (1, 1), (2, 6), (1, 2), (2, 5)):
            board = drop_token(board, column, player)
        self.assertEqual(choose_move(board, 1, HeuristicWeights(0, 0)), 3)

    def test_heuristic_blocks_immediate_loss(self):
        board = new_board()
        for player, column in ((1, 6), (2, 0), (1, 5), (2, 1), (1, 4), (2, 2)):
            board = drop_token(board, column, player)
        self.assertEqual(choose_move(board, 1, HeuristicWeights(0, 0)), 3)

    def test_search_strategies_take_immediate_win_and_block(self):
        strategies = (
            MinimaxStrategy(depth=2),
            MonteCarloStrategy(simulations=2, seed=3),
            MCTSStrategy(iterations=10, seed=3),
        )
        winning_board = new_board()
        blocking_board = new_board()
        for player, column in ((1, 0), (2, 6), (1, 1), (2, 6), (1, 2), (2, 5)):
            winning_board = drop_token(winning_board, column, player)
        for player, column in ((1, 6), (2, 0), (1, 5), (2, 1), (1, 4), (2, 2)):
            blocking_board = drop_token(blocking_board, column, player)

        for strategy in strategies:
            with self.subTest(strategy=type(strategy).__name__):
                self.assertEqual(strategy(winning_board, 1), 3)
                self.assertEqual(strategy(blocking_board, 1), 3)

    def test_search_strategies_return_legal_moves(self):
        board = new_board()
        strategies = (
            MinimaxStrategy(depth=2),
            MonteCarloStrategy(simulations=2, seed=7),
            MCTSStrategy(iterations=10, seed=7),
        )
        for strategy in strategies:
            with self.subTest(strategy=type(strategy).__name__):
                self.assertIn(strategy(board, 1), legal_moves(board))

    def test_monte_carlo_strategies_are_reproducible_with_same_seed(self):
        board = new_board()
        first = MonteCarloStrategy(simulations=5, seed=19)
        second = MonteCarloStrategy(simulations=5, seed=19)
        self.assertEqual(first(board, 1), second(board, 1))

    def test_mcts_strategies_are_reproducible_with_same_seed(self):
        board = new_board()
        first = MCTSStrategy(iterations=20, seed=19)
        second = MCTSStrategy(iterations=20, seed=19)
        self.assertEqual(first(board, 1), second(board, 1))

    def test_weight_constraints_are_enforced(self):
        for value in (-0.1, 1.1, float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                HeuristicWeights(value, 0.5)

    def test_search_budgets_are_validated(self):
        for create_strategy in (
            lambda: MinimaxStrategy(depth=0),
            lambda: MinimaxStrategy(time_budget_seconds=0),
            lambda: MonteCarloStrategy(simulations=0),
            lambda: MonteCarloStrategy(time_budget_seconds=float("nan")),
            lambda: MCTSStrategy(iterations=0),
            lambda: MCTSStrategy(time_budget_seconds=-1),
            lambda: MCTSStrategy(iterations=1, exploration=float("nan")),
        ):
            with self.subTest(create_strategy=create_strategy), self.assertRaises(ValueError):
                create_strategy()

    def test_random_strategy_returns_legal_move(self):
        board = new_board()
        move = RandomLegalStrategy(seed=7)(board, 1)
        self.assertIn(move, legal_moves(board))

    def test_render_board_shows_column_numbers_and_tokens(self):
        board = drop_token(new_board(), 3, 1)
        board = drop_token(board, 0, 2)

        rendered = render_board(board)

        self.assertIn("1 2 3 4 5 6 7", rendered)
        self.assertIn("| O . . X . . . |", rendered)

    def test_clear_terminal_clears_and_repositions_cursor(self):
        with patch("connect_four.sys.stdout") as terminal:
            terminal.isatty.return_value = True

            _clear_terminal()

        terminal.write.assert_called_once_with("\x1b[2J\x1b[H")
        terminal.flush.assert_called_once_with()
        redirected_output = io.StringIO()
        with redirect_stdout(redirected_output):
            _clear_terminal()
        self.assertEqual(redirected_output.getvalue(), "")

    def test_replay_displays_each_move_and_final_result(self):
        output = io.StringIO()
        with redirect_stdout(output):
            result = play_replay(
                lambda seed: RandomLegalStrategy(seed),
                seed=23,
            )

        replay = output.getvalue()
        self.assertEqual(replay.count(" chooses column "), result.moves)
        self.assertIn("Initial board", replay)
        self.assertIn("Final result:", replay)

    def test_html_replay_writes_self_contained_page(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "nested" / "replay.html"
            result = write_html_replay(
                lambda seed: RandomLegalStrategy(seed),
                output_path,
                seed=23,
            )

            html = output_path.read_text(encoding="utf-8")

        self.assertIn("<!doctype html>", html)
        self.assertIn("const replay = ", html)
        self.assertIn("Move history", html)
        self.assertIn("Previous move", html)
        self.assertIn("replay.moves.forEach", html)
        self.assertIn('"frames":', html)
        self.assertIn('"moves": [', html)
        self.assertIn(f"after {result.moves} moves.", html)

    def test_human_game_retries_invalid_moves_and_saves_labeled_html_replay(self):
        choices = iter(("not a number", "8", "1", "2", "3", "4"))
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "human_match.html"
            output = io.StringIO()
            with redirect_stdout(output):
                result = play_human_game(
                    lambda _seed: lambda _board, _player: 6,
                    output_path,
                    "test-strategy",
                    input_fn=lambda _prompt: next(choices),
                )
            html = output_path.read_text(encoding="utf-8")

        self.assertEqual(result.winner, 1)
        self.assertEqual(result.moves, 7)
        self.assertIn("whole number from 1 to 7", output.getvalue())
        self.assertIn("outside the board", output.getvalue())
        self.assertIn(
            "Player 2 (test-strategy) chooses column 7",
            output.getvalue(),
        )
        board_after_strategy_move = drop_token(
            drop_token(new_board(), 0, 1), 6, 2
        )
        self.assertIn(render_board(board_after_strategy_move), output.getvalue())
        self.assertIn('"players": {"1": "human", "2": "test-strategy"}', html)
        self.assertIn("Player 1 (human) wins after 7 moves.", html)
        self.assertIn("const replay = ", html)
        expected_final_board = new_board()
        for player, column in (
            (1, 0), (2, 6), (1, 1), (2, 6), (1, 2), (2, 6), (1, 3)
        ):
            expected_final_board = drop_token(expected_final_board, column, player)
        self.assertIn(
            f"Final board:\n{render_board(expected_final_board)}",
            output.getvalue(),
        )

    def test_next_human_replay_path_uses_next_unused_number(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            results_dir = Path(temporary_directory) / "results"
            strategy_dir = results_dir / "heuristic"
            strategy_dir.mkdir(parents=True)
            (strategy_dir / "human_vs_heuristic_replay_1.html").touch()
            (strategy_dir / "human_vs_heuristic_replay_3.html").touch()

            output_path = _next_human_replay_path("heuristic", results_dir)

        self.assertEqual(output_path.name, "human_vs_heuristic_replay_2.html")

    def test_human_can_play_as_player_two(self):
        choices = iter(("1", "1", "1"))
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "human_player_two.html"
            with redirect_stdout(io.StringIO()):
                result = play_human_game(
                    lambda _seed: lambda _board, _player: 6,
                    output_path,
                    "test-strategy",
                    human_player=2,
                    input_fn=lambda _prompt: next(choices),
                )
            html = output_path.read_text(encoding="utf-8")

        self.assertEqual(result.winner, 1)
        self.assertIn('"players": {"1": "test-strategy", "2": "human"}', html)
        self.assertIn("Player 1 (test-strategy) wins", html)

    def test_evaluation_uses_both_player_positions(self):
        results = evaluate_candidate(HeuristicWeights(0.5, 0.5), games_per_side=1, seed=11)
        self.assertEqual(results.games, 2)
        self.assertEqual(results.first_player_games, 1)
        self.assertEqual(results.second_player_games, 1)
        self.assertEqual(results.started_first_games, 1)
        self.assertEqual(results.started_second_games, 1)
        self.assertEqual(results.wins + results.draws + results.losses, results.games)
        self.assertEqual(
            results.seat_1_wins + results.seat_1_draws + results.seat_1_losses,
            results.first_player_games,
        )
        self.assertEqual(
            results.seat_2_wins + results.seat_2_draws + results.seat_2_losses,
            results.second_player_games,
        )
        self.assertEqual(
            results.started_first_wins
            + results.started_first_draws
            + results.started_first_losses,
            results.started_first_games,
        )
        self.assertEqual(
            results.started_second_wins
            + results.started_second_draws
            + results.started_second_losses,
            results.started_second_games,
        )
        self.assertGreaterEqual(results.score, 0)
        self.assertLessEqual(results.score, 1)

    def test_evaluation_accepts_other_strategy_factories(self):
        results = evaluate_strategy(
            lambda seed: MCTSStrategy(iterations=5, seed=seed),
            games_per_side=1,
            seed=11,
        )
        self.assertEqual(results.games, 2)
        self.assertEqual(results.first_player_games, 1)
        self.assertEqual(results.second_player_games, 1)
        self.assertEqual(results.started_first_games, 1)
        self.assertEqual(results.started_second_games, 1)

    def test_search_methods_return_legal_moves_with_short_time_budgets(self):
        board = new_board()
        strategies = (
            MinimaxStrategy(depth=42, time_budget_seconds=0.001),
            MonteCarloStrategy(simulations=1000, seed=3, time_budget_seconds=0.001),
            MCTSStrategy(iterations=1000, seed=3, time_budget_seconds=0.001),
        )
        for strategy in strategies:
            with self.subTest(strategy=type(strategy).__name__):
                self.assertIn(strategy(board, 1), legal_moves(board))


if __name__ == "__main__":
    unittest.main()
