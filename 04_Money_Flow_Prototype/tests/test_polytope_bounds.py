import math
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from polytope_bounds import (  # noqa: E402
    monotone_projection_path, odds_tick, project_simplex_box, simplex_box_intervals,
    stake_box,
)


class PolytopeTests(unittest.TestCase):
    def setUp(self):
        self.odds = [3.0, 4.5, 6.0, 7.5, 9.0, 12.0, 15.0, 22.5, 30.0, 45.0]
        self.total = 1000.0
        self.intervals = simplex_box_intervals(self.odds, self.total)

    def test_odds_tick_and_upper_bound(self):
        self.assertEqual(odds_tick(9.9), 0.1)
        self.assertEqual(odds_tick(10.0), 1.0)
        lower, upper = stake_box(self.odds, self.total)
        for displayed, low, high in zip(self.odds, lower, upper):
            self.assertAlmostEqual(high, 0.825 * self.total / displayed)
            self.assertLess(low, high)

    def test_simplex_intersection_is_nonempty(self):
        self.assertTrue(self.intervals["feasible"])
        self.assertLessEqual(math.fsum(self.intervals["lower"]), self.total)
        self.assertGreaterEqual(math.fsum(self.intervals["upper"]), self.total)
        for low, high in zip(self.intervals["lower"], self.intervals["upper"]):
            self.assertLessEqual(low, high)

    def test_euclidean_and_kl_projections_close_budget(self):
        for method in ["euclidean", "kl"]:
            with self.subTest(method=method):
                projected = project_simplex_box(
                    self.intervals["box_upper"], self.intervals["lower"],
                    self.intervals["upper"], self.total, method=method,
                )
                self.assertAlmostEqual(math.fsum(projected), self.total, places=7)
                for value, low, high in zip(projected, self.intervals["lower"], self.intervals["upper"]):
                    self.assertGreaterEqual(value, low - 1e-8)
                    self.assertLessEqual(value, high + 1e-8)

    def test_projection_rejects_empty_polytope(self):
        empty = simplex_box_intervals([2.5, 5.0, 12.0], self.total)
        self.assertFalse(empty["feasible"])
        with self.assertRaises(ValueError):
            project_simplex_box(empty["box_upper"], empty["lower"], empty["upper"], self.total)

    def test_monotone_projection_path(self):
        snapshots = []
        for total in [1000.0, 1100.0, 1200.0]:
            intervals = simplex_box_intervals(self.odds, total)
            snapshots.append({
                "displayed_odds": self.odds, "pool_total": total,
                "initial_stakes": intervals["box_upper"],
            })
        feasible, rows = monotone_projection_path(snapshots)
        self.assertTrue(feasible)
        previous = [0.0] * len(self.odds)
        for row in rows:
            self.assertAlmostEqual(math.fsum(row["projection"]), row["pool_total"], places=7)
            self.assertTrue(all(new >= old - 1e-8 for new, old in zip(row["projection"], previous)))
            previous = row["projection"]


if __name__ == "__main__":
    unittest.main()
