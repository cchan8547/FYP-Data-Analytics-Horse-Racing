import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from analyze import ConditionalLogit  # noqa: E402
from causal_upgrade_features import causal_ewma, parse_lbw, parse_running_position  # noqa: E402
from math_upgrade_lib import (  # noqa: E402
    MedianStandardizer, conditional_logit_objective, delta_method_standard_errors,
    fit_fundamental_oof, fit_market_tau, fit_race_logit, fractional_targets,
    grouped_softmax, incremental_information_tests,
    race_layout, race_log_loss, race_log_loss_vector, race_softmax_gradient_hessian,
)


def synthetic_races(race_count=80, field_size=5, seed=17):
    rng = np.random.default_rng(seed)
    rows = []
    for race in range(race_count):
        raw_market = rng.uniform(0.5, 2.0, field_size)
        market = raw_market / raw_market.sum()
        fundamentals = rng.normal(size=(field_size, 3))
        winner = race % field_size
        for runner in range(field_size):
            rows.append({
                "race_id": f"race_{race:03d}", "race_order": race,
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=race // 8),
                "won": int(runner == winner), "market_prob": market[runner],
                "log_market_prob": np.log(market[runner]), "x0": fundamentals[runner, 0],
                "x1": fundamentals[runner, 1], "x2": fundamentals[runner, 2],
            })
    return pd.DataFrame(rows)


class MarketPriorTests(unittest.TestCase):
    def test_large_penalty_converges_to_calibrated_market(self):
        frame = synthetic_races()
        X = np.column_stack([frame["log_market_prob"], frame[["x0", "x1", "x2"]]])
        y = fractional_targets(frame)
        expected_tau = fit_market_tau(frame["race_id"], frame["log_market_prob"], y)
        fitted = fit_race_logit(
            X, frame["race_id"], y, penalty=1e7, unpenalized=(0,),
            initial=np.r_[expected_tau, np.zeros(3)],
        )
        self.assertLess(np.max(np.abs(fitted.coefficients[1:])), 1e-6)
        self.assertAlmostEqual(fitted.coefficients[0], expected_tau, places=5)

    def test_isotropic_penalty_shrinks_market_weight_toward_zero(self):
        frame = synthetic_races()
        X = np.column_stack([frame["log_market_prob"], frame[["x0", "x1", "x2"]]])
        fitted = fit_race_logit(X, frame["race_id"], fractional_targets(frame), penalty=1e7)
        self.assertLess(abs(fitted.coefficients[0]), 1e-6)


class OrthogonalityTests(unittest.TestCase):
    def test_shifted_legendre_terms_are_orthogonal(self):
        u = np.linspace(0, 1, 20001)
        p1 = u - 0.5
        p2 = (u - 0.5) ** 2 - 1 / 12
        self.assertAlmostEqual(np.trapz(p1 * p2, u), 0.0, places=10)
        self.assertAlmostEqual(np.trapz(p1, u), 0.0, places=10)
        self.assertLess(abs(np.trapz(p2, u)), 1e-8)

    def test_training_only_whitening_orthonormalizes_design(self):
        frame = synthetic_races(race_count=40)
        train = frame[frame["race_order"] < 25]
        test = frame[frame["race_order"] >= 25]
        scaler = MedianStandardizer().fit(train, ["x0", "x1", "x2"], whiten=True)
        transformed = scaler.transform(train)
        correlation = np.corrcoef(transformed, rowvar=False) - np.eye(3)
        self.assertLess(np.max(np.abs(correlation)), 1e-10)
        self.assertEqual(scaler.transform(test).shape, (75, 3))


class CausalParsingTests(unittest.TestCase):
    def test_lbw_codes_fractions_and_cap(self):
        cases = {"NOSE": 0.05, "SH": 0.1, "HD": 0.2, "NK": 0.3,
                 "1/2": 0.5, "3-1/4": 3.25, "2 1/2": 2.5, "40": 25.0}
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertAlmostEqual(parse_lbw(raw), expected)
        self.assertEqual(parse_lbw("---", "1"), 0.0)
        self.assertEqual(parse_lbw("PU", "PU"), 25.0)

    def test_pace_uses_normalized_first_and_penultimate_calls(self):
        early, late = parse_running_position("3 2 2 5", 6)
        self.assertAlmostEqual(early, 0.4)
        self.assertAlmostEqual(late, -0.6)
        early, late = parse_running_position("1 1 1 1", 14)
        self.assertEqual(early, 0.0)
        self.assertEqual(late, 0.0)

    def test_ewma_has_no_current_or_future_outcome(self):
        frame = pd.DataFrame({
            "horse_id": ["H"] * 3, "race_order": [0, 1, 2],
            "date": pd.to_datetime(["2024-01-01", "2024-01-11", "2024-01-21"]),
        })
        ratings, counts = causal_ewma(frame, [10.0, 20.0, 30.0], 10, neutral=0.0)
        self.assertEqual(ratings[0], 0.0)
        self.assertEqual(ratings[1], 10.0)
        self.assertEqual(counts.tolist(), [0, 1, 2])
        changed, _ = causal_ewma(frame, [10.0, 999.0, 999.0], 10, neutral=0.0)
        self.assertEqual(changed[1], ratings[1])
        expected_third = (10.0 * 0.5 + 20.0) / 1.5
        self.assertAlmostEqual(ratings[2], expected_third)
        self.assertNotEqual(ratings[2], 30.0)


class FractionalLikelihoodTests(unittest.TestCase):
    def test_dead_heat_gradient_equals_average_of_two_winner_gradients(self):
        frame = synthetic_races(race_count=1, field_size=4).copy()
        X = frame[["x0", "x1", "x2"]].to_numpy()
        coefficients = np.array([0.2, -0.1, 0.3])
        sizes, starts = race_layout(frame["race_id"])
        penalty = np.zeros(3)
        y_first = np.array([1.0, 0, 0, 0])
        y_second = np.array([0, 0, 1.0, 0])
        y_dead_heat = 0.5 * (y_first + y_second)
        loss_1, grad_1 = conditional_logit_objective(coefficients, X, y_first, sizes, starts, penalty)
        loss_2, grad_2 = conditional_logit_objective(coefficients, X, y_second, sizes, starts, penalty)
        loss_dh, grad_dh = conditional_logit_objective(coefficients, X, y_dead_heat, sizes, starts, penalty)
        self.assertAlmostEqual(loss_dh, 0.5 * (loss_1 + loss_2), places=12)
        np.testing.assert_allclose(grad_dh, 0.5 * (grad_1 + grad_2), atol=1e-12)
        self.assertEqual(y_dead_heat.sum(), 1.0)

    def test_original_conditional_logit_accepts_dead_heat_targets(self):
        frame = pd.DataFrame({
            "race_id": ["dh"] * 3, "won": [1, 1, 0],
        })
        X = np.array([[0.2, 0.1], [0.4, -0.2], [-0.3, 0.5]])
        fitted = ConditionalLogit(penalty=0.1).fit(X, frame)
        probabilities = fitted.predict_proba(X, frame)
        self.assertTrue(np.isfinite(fitted.coef_).all())
        self.assertAlmostEqual(probabilities.sum(), 1.0, places=12)

    def test_softmax_offset_gradient_and_diagonal_hessian_match_finite_differences(self):
        frame = synthetic_races(race_count=4, field_size=4)
        sizes, starts = race_layout(frame["race_id"])
        y = fractional_targets(frame)
        rng = np.random.default_rng(93)
        raw = rng.normal(size=len(frame))
        offset = rng.normal(size=len(frame))

        def loss(scores):
            probabilities = grouped_softmax(scores, sizes, starts)
            return race_log_loss(probabilities, y, sizes, starts) * len(sizes)

        gradient, hessian = race_softmax_gradient_hessian(raw, offset, y, sizes, starts)
        numeric_gradient = np.empty(len(raw))
        numeric_hessian = np.empty(len(raw))
        for index in range(len(raw)):
            delta = np.zeros(len(raw))
            delta[index] = 1e-6
            numeric_gradient[index] = (loss(raw + offset + delta) - loss(raw + offset - delta)) / 2e-6
            high = race_softmax_gradient_hessian(raw + delta, offset, y, sizes, starts)[0][index]
            low = race_softmax_gradient_hessian(raw - delta, offset, y, sizes, starts)[0][index]
            numeric_hessian[index] = (high - low) / 2e-6
        np.testing.assert_allclose(gradient, numeric_gradient, atol=2e-8)
        np.testing.assert_allclose(hessian, numeric_hessian, atol=2e-8)


class UncertaintyTests(unittest.TestCase):
    def test_delta_standard_errors_are_positive_and_parameterization_invariant(self):
        frame = synthetic_races(race_count=60)
        X = frame[["x0", "x1", "x2"]].to_numpy()
        y = fractional_targets(frame)
        fitted = fit_race_logit(X, frame["race_id"], y, penalty=0.2)
        standard_errors = delta_method_standard_errors(fitted, X, frame["race_id"])
        self.assertTrue(np.isfinite(standard_errors).all())
        self.assertTrue((standard_errors > 0).all())
        scales = np.array([2.0, 0.5, 3.0])
        transformed_X = X / scales
        transformed = replace(
            fitted, coefficients=fitted.coefficients * scales,
            penalty_vector=fitted.penalty_vector / scales ** 2, X=transformed_X,
        )
        transformed_errors = delta_method_standard_errors(transformed, transformed_X, frame["race_id"])
        np.testing.assert_allclose(transformed_errors, standard_errors, rtol=2e-5, atol=2e-8)

    def test_softmax_is_invariant_to_race_constant_score_shifts(self):
        frame = synthetic_races(race_count=3, field_size=4)
        sizes, starts = race_layout(frame["race_id"])
        scores = np.arange(len(frame), dtype=float) / 10
        shifted = scores + np.repeat([100.0, -50.0, 25.0], sizes)
        np.testing.assert_allclose(grouped_softmax(scores, sizes, starts),
                                   grouped_softmax(shifted, sizes, starts), atol=1e-12)


class InferenceTests(unittest.TestCase):
    def test_oof_blocks_cover_whole_races_without_position_overwrite(self):
        frame = synthetic_races(race_count=20)
        fitted = fit_fundamental_oof(frame, ["x0", "x1", "x2"], penalties=(0.1,), blocks=2)
        coverage = frame.assign(oof=fitted["oof_mask"]).groupby("race_id")["oof"].agg(["min", "max"])
        self.assertTrue((coverage["min"] == coverage["max"]).all())
        self.assertEqual(int(coverage["min"].sum()), 12)
        self.assertEqual(fitted["oof_mask"].sum(), 12 * 5)

    def test_incremental_information_statistics_are_coherent(self):
        frame = synthetic_races(race_count=50)
        log_fundamental = np.log(np.clip(frame["market_prob"].to_numpy(), 1e-12, 1))
        sizes, starts = race_layout(frame["race_id"])
        candidate = np.full(len(frame), 0.2)
        market = frame["market_prob"].to_numpy()
        result = incremental_information_tests(
            frame, frame["log_market_prob"].to_numpy(), log_fundamental, "synthetic",
            oos_candidate_probabilities=candidate, oos_market_probabilities=market,
        )
        expected_difference = np.mean(
            race_log_loss_vector(candidate, fractional_targets(frame), sizes, starts) -
            race_log_loss_vector(market, fractional_targets(frame), sizes, starts)
        )
        self.assertAlmostEqual(result["dm_log_loss_difference"], expected_difference, places=12)
        self.assertEqual(result["dm_prediction_origin"], "development-fitted out-of-sample")
        self.assertGreaterEqual(result["wilks_lrt"], 0.0)
        self.assertGreaterEqual(result["meeting_cluster_rao_score"], 0.0)
        self.assertGreaterEqual(result["lrt_chi1_pvalue"], 0.0)
        self.assertLessEqual(result["lrt_chi1_pvalue"], 1.0)
        self.assertTrue(np.isfinite(result["dm_t_statistic"]))


if __name__ == "__main__":
    unittest.main()
