import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from semester2_upgrade import (  # noqa: E402
    ROLLING_VALIDATION_SEASONS,
    chronological_inner_split,
    fit_shrinkage,
    market_anchored_shrinkage,
    prepare_frame,
    softmax_by_race,
)


def synthetic_panel(seasons=None, races_per_season=4):
    seasons = seasons or ["2021/22"]
    rows = []
    race_order = 0
    for season in seasons:
        for index in range(races_per_season):
            race_id = f"{season}_{index}"
            for horse_no in [1, 2]:
                rows.append({
                    "race_id": race_id,
                    "season": season,
                    "race_order": race_order,
                    "horse_no": horse_no,
                    "won": int((index + horse_no) % 2 == 0),
                    "market_prob": 0.5,
                    "log_market_prob": np.log(0.5),
                })
            race_order += 1
    return prepare_frame(pd.DataFrame(rows))


class ShrinkageTests(unittest.TestCase):
    def setUp(self):
        self.frame = synthetic_panel(races_per_season=3)
        self.frame["won"] = [1, 0, 0, 1, 1, 0]
        self.market = np.repeat(0.5, len(self.frame))
        self.model = np.array([0.9, 0.1, 0.2, 0.8, 0.6, 0.4])

    def test_endpoints_reproduce_market_and_model(self):
        at_market = market_anchored_shrinkage(self.frame, self.model, self.market, 0.0)
        at_model = market_anchored_shrinkage(self.frame, self.model, self.market, 1.0)
        np.testing.assert_allclose(at_market, self.market, atol=1e-12)
        np.testing.assert_allclose(at_model, self.model, atol=1e-12)

    def test_midpoint_uses_log_probability_interpolation(self):
        shrunk = market_anchored_shrinkage(self.frame, self.model, self.market, 0.5)
        expected_first = np.sqrt(0.9 * 0.5) / (
            np.sqrt(0.9 * 0.5) + np.sqrt(0.1 * 0.5)
        )
        self.assertAlmostEqual(shrunk[0], expected_first, places=12)
        for start in [0, 2, 4]:
            self.assertAlmostEqual(shrunk[start:start + 2].sum(), 1.0, places=12)

    def test_fit_prefers_model_when_it_is_better(self):
        gamma = fit_shrinkage(self.frame, self.model, self.market)
        self.assertGreater(gamma, 0.95)

    def test_fit_prefers_market_when_model_is_worse(self):
        worse = 1 - self.model
        gamma = fit_shrinkage(self.frame, worse, self.market)
        self.assertLess(gamma, 0.05)

    def test_softmax_is_stable_for_large_scores(self):
        scores = np.array([1000, 1001, -1000, -1001, 0, 0], dtype=float)
        probs = softmax_by_race(self.frame, scores)
        self.assertTrue(np.isfinite(probs).all())
        for start in [0, 2, 4]:
            self.assertAlmostEqual(probs[start:start + 2].sum(), 1.0, places=12)


class ChronologyTests(unittest.TestCase):
    def test_single_season_inner_split_is_chronological(self):
        frame = synthetic_panel(races_per_season=10)
        train, validation = chronological_inner_split(frame)
        self.assertEqual(train["race_id"].nunique(), 8)
        self.assertEqual(validation["race_id"].nunique(), 2)
        self.assertLess(train["race_order"].max(), validation["race_order"].min())

    def test_multiple_season_inner_split_uses_latest_development_season(self):
        frame = synthetic_panel(["2021/22", "2022/23", "2023/24"])
        train, validation = chronological_inner_split(frame)
        self.assertEqual(set(train["season"]), {"2021/22", "2022/23"})
        self.assertEqual(set(validation["season"]), {"2023/24"})
        self.assertLess(train["race_order"].max(), validation["race_order"].min())

    def test_interim_test_is_not_a_rolling_fitting_fold(self):
        self.assertEqual(ROLLING_VALIDATION_SEASONS, ["2022/23", "2023/24", "2024/25"])
        self.assertNotIn("2025/26", ROLLING_VALIDATION_SEASONS)


if __name__ == "__main__":
    unittest.main()
