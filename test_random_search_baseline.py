"""Tests for random-search baseline candidate generation and evaluation."""

import unittest

from random_search_baseline import run_random_search


class RandomSearchBaselineTests(unittest.TestCase):
    def test_generates_and_evaluates_valid_candidates_reproducibly(self):
        first = run_random_search(candidate_count=3, games_per_side=1, seed=17)
        second = run_random_search(candidate_count=3, games_per_side=1, seed=17)

        self.assertEqual(len(first.candidates), 3)
        self.assertEqual(
            [candidate.weights for candidate in first.candidates],
            [candidate.weights for candidate in second.candidates],
        )
        for candidate in first.candidates:
            self.assertGreaterEqual(candidate.weights.center, 0)
            self.assertLessEqual(candidate.weights.center, 1)
            self.assertGreaterEqual(candidate.weights.open_windows, 0)
            self.assertLessEqual(candidate.weights.open_windows, 1)
            self.assertEqual(candidate.result.games, 2)
            self.assertEqual(
                candidate.result.score,
                (candidate.result.wins + 0.5 * candidate.result.draws)
                / candidate.result.games,
            )
            self.assertGreaterEqual(candidate.result.score, 0)
            self.assertLessEqual(candidate.result.score, 1)
        self.assertIn(first.best, first.candidates)
        self.assertEqual(
            first.best.result.score,
            max(candidate.result.score for candidate in first.candidates),
        )

    def test_rejects_nonpositive_candidate_count(self):
        for count in (0, -1):
            with self.subTest(count=count), self.assertRaises(ValueError):
                run_random_search(candidate_count=count)


if __name__ == "__main__":
    unittest.main()
