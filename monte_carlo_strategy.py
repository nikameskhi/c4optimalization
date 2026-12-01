"""Random-rollout Monte Carlo Connect Four strategy."""

from __future__ import annotations

import random
import time
from typing import Optional

from connect_four_core import (
    COLUMNS,
    Board,
    _SearchBudgetExpired,
    _tactical_moves,
    _validate_search_request,
    _validate_time_budget,
    drop_token,
    legal_moves,
    winner,
)


def _random_rollout(
    board: Board,
    to_move: int,
    root_player: int,
    rng: random.Random,
    deadline: Optional[float] = None,
) -> float:
    # Roll out to a terminal state and score the result from the root's view.
    state = [list(row) for row in board]
    state_winner = winner(state)
    if state_winner is not None:
        return 1.0 if state_winner == root_player else 0.0
    while True:
        if deadline is not None and time.monotonic() >= deadline:
            raise _SearchBudgetExpired
        moves = legal_moves(state)
        if not moves:
            return 0.5
        column = rng.choice(moves)
        state = drop_token(state, column, to_move)
        state_winner = winner(state)
        if state_winner is not None:
            return 1.0 if state_winner == root_player else 0.0
        to_move = 3 - to_move


class MonteCarloStrategy:
    def __init__(
        self,
        simulations: int = 100,
        seed: Optional[int] = None,
        time_budget_seconds: Optional[float] = None,
    ) -> None:
        if type(simulations) is not int or simulations <= 0:
            raise ValueError("simulations must be a positive integer")
        self.simulations = simulations
        self._random = random.Random(seed)
        self.time_budget_seconds = _validate_time_budget(time_budget_seconds)

    def __call__(self, board: Board, player: int) -> int:
        deadline = (
            None
            if self.time_budget_seconds is None
            else time.monotonic() + self.time_budget_seconds
        )
        moves = _validate_search_request(board, player)
        tactical_moves = _tactical_moves(board, player, moves)
        if len(tactical_moves) != len(moves) or len(moves) == 1:
            return tactical_moves[0]

        totals = {column: 0.0 for column in tactical_moves}
        counts = {column: 0 for column in tactical_moves}
        try:
            for _ in range(self.simulations):
                for column in tactical_moves:
                    if deadline is not None and time.monotonic() >= deadline:
                        raise _SearchBudgetExpired
                    next_board = drop_token(board, column, player)
                    totals[column] += _random_rollout(
                        next_board, 3 - player, player, self._random, deadline
                    )
                    counts[column] += 1
        except _SearchBudgetExpired:
            pass

        sampled_moves = [column for column in tactical_moves if counts[column] > 0]
        if not sampled_moves:
            return min(
                tactical_moves,
                key=lambda column: (abs(column - COLUMNS // 2), column),
            )
        return max(
            sampled_moves,
            key=lambda column: (
                totals[column] / counts[column],
                -abs(column - COLUMNS // 2),
                -column,
            ),
        )
