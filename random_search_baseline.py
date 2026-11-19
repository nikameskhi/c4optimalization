"""Random-search baseline for Connect Four heuristic candidates."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass

from connect_four import EvaluationResult, evaluate_candidate
from heuristic_strategy import HeuristicWeights


@dataclass(frozen=True)
class CandidateEvaluation:
    weights: HeuristicWeights
    result: EvaluationResult
    elapsed_seconds: float


@dataclass(frozen=True)
class RandomSearchResult:
    candidates: tuple[CandidateEvaluation, ...]
    best: CandidateEvaluation


def run_random_search(
    candidate_count: int = 20,
    games_per_side: int = 10,
    seed: int = 0,
) -> RandomSearchResult:
    """Sample valid heuristic weights and return their match results and best."""
    if type(candidate_count) is not int or candidate_count <= 0:
        raise ValueError("candidate_count must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")

    generator = random.Random(seed)
    evaluations = []
    for _ in range(candidate_count):
        weights = HeuristicWeights(
            center=generator.uniform(0.0, 1.0),
            open_windows=generator.uniform(0.0, 1.0),
        )
        start = time.perf_counter()
        result = evaluate_candidate(
            weights,
            games_per_side=games_per_side,
            seed=seed + 1_000_003,
        )
        evaluations.append(
            CandidateEvaluation(
                weights=weights,
                result=result,
                elapsed_seconds=time.perf_counter() - start,
            )
        )

    candidate_results = tuple(evaluations)
    best = max(candidate_results, key=lambda item: item.result.score)
    return RandomSearchResult(candidates=candidate_results, best=best)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=int, default=20)
    parser.add_argument("--games-per-side", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    search = run_random_search(
        candidate_count=args.candidates,
        games_per_side=args.games_per_side,
        seed=args.seed,
    )
    print(json.dumps({
        "baseline": "uniform_random_search",
        "candidate_count": len(search.candidates),
        "games_per_side": args.games_per_side,
        "seed": args.seed,
        "candidates": [asdict(candidate) for candidate in search.candidates],
        "best": asdict(search.best),
    }, indent=2))


if __name__ == "__main__":
    main()
