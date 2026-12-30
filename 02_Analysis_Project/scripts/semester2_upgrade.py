#!/usr/bin/env python3
"""Rolling-origin evaluation and market-anchored shrinkage for Semester 2.

This module deliberately leaves the frozen interim analysis, report, and result
files untouched. New outputs are written to results/semester2_upgrade by default.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from advanced_upgrade import run_advanced_upgrade
from analyze import (
    DATA,
    RESULTS,
    LOGIT_FEATURES,
    ConditionalLogit,
    fit_temperature,
    paired_metric_intervals,
    race_layout,
    race_metrics,
    temperature_transform,
)

SEASONS = ["2021/22", "2022/23", "2023/24", "2024/25", "2025/26"]
ROLLING_VALIDATION_SEASONS = SEASONS[1:4]
DEFAULT_PENALTIES = (0.0001, 0.001, 0.01, 0.1)
MODEL_LABEL = "Combined Logit"
SHRINKAGE_LABEL = "Market-Anchored Shrinkage"
MARKET_LABEL = "Market"
IDENTIFIER_COLUMNS = [
    "race_id", "date", "season", "race_no", "horse_no", "horse_id", "won",
    "win_odds", "win_dividend_hkd10", "race_order",
]


def prepare_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a chronologically ordered, contiguous-race modeling frame."""
    result = frame.sort_values(["race_order", "horse_no"]).reset_index(drop=True).copy()
    sizes, _, winners = race_layout(result)
    if len(sizes) == 0 or len(winners) != len(sizes):
        raise ValueError("Every modeling race must contain exactly one winner.")
    return result


def load_model_data() -> pd.DataFrame:
    """Load the frozen engineered panel without rewriting any baseline file."""
    frame = pd.read_csv(DATA / "model_runners.csv", parse_dates=["date"])
    missing = set(IDENTIFIER_COLUMNS + LOGIT_FEATURES + ["market_prob"]) - set(frame.columns)
    if missing:
        raise ValueError(f"Engineered panel is missing required columns: {sorted(missing)}")
    unexpected = set(frame["season"].unique()) - set(SEASONS)
    if unexpected:
        raise ValueError(f"Unexpected seasons in the frozen panel: {sorted(unexpected)}")
    return prepare_frame(frame)


def softmax_by_race(frame: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
    """Stable within-race softmax for any runner-level score vector."""
    scores = np.asarray(scores, dtype=float)
    sizes, starts, _ = race_layout(frame)
    if len(scores) != len(frame) or not np.isfinite(scores).all():
        raise ValueError("Scores must be finite and aligned with the modeling frame.")
    maxima = np.maximum.reduceat(scores, starts)
    expv = np.exp(np.clip(scores - np.repeat(maxima, sizes), -700, 700))
    return expv / np.repeat(np.add.reduceat(expv, starts), sizes)


def assert_probabilities(frame: pd.DataFrame, probs: np.ndarray) -> None:
    """Require finite probabilities that sum to one within every race."""
    probs = np.asarray(probs, dtype=float)
    if len(probs) != len(frame) or not np.isfinite(probs).all() or (probs <= 0).any():
        raise ValueError("Probabilities must be finite, positive, and aligned with runners.")
    sums = pd.DataFrame({"race_id": frame["race_id"].to_numpy(), "p": probs}).groupby(
        "race_id", sort=False
    )["p"].sum()
    error = float((sums - 1).abs().max())
    if error > 1e-8:
        raise ValueError(f"Within-race probability sum error is {error}.")


def market_anchored_shrinkage(
    frame: pd.DataFrame,
    model_probs: np.ndarray,
    market_probs: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Interpolate from calibrated market (gamma=0) to model (gamma=1)."""
    if not 0 <= gamma <= 1:
        raise ValueError("The prespecified shrinkage weight gamma must lie in [0, 1].")
    model_probs = np.asarray(model_probs, dtype=float)
    market_probs = np.asarray(market_probs, dtype=float)
    assert_probabilities(frame, model_probs)
    assert_probabilities(frame, market_probs)
    log_market = np.log(np.clip(market_probs, 1e-12, 1))
    log_model = np.log(np.clip(model_probs, 1e-12, 1))
    scores = log_market + gamma * (log_model - log_market)
    result = softmax_by_race(frame, scores)
    assert_probabilities(frame, result)
    return result


def fit_shrinkage(
    frame: pd.DataFrame,
    model_probs: np.ndarray,
    market_probs: np.ndarray,
) -> float:
    """Fit gamma by race winner log loss on development/validation data only."""
    _, _, winners = race_layout(frame)

    def objective(gamma: float) -> float:
        probs = market_anchored_shrinkage(frame, model_probs, market_probs, gamma)
        return float(-np.log(np.clip(probs[winners], 1e-12, 1)).mean())

    result = minimize_scalar(objective, bounds=(0.0, 1.0), method="bounded")
    candidates = [(objective(0.0), 0.0), (objective(1.0), 1.0),
                  (objective(float(result.x)), float(result.x))]
    return float(min(candidates, key=lambda item: item[0])[1])


def chronological_inner_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use the last development season, or last 20% of races for one season."""
    season_order = frame.groupby("season", as_index=False)["race_order"].min().sort_values("race_order")
    seasons = season_order["season"].tolist()
    if len(seasons) >= 2:
        inner_validation_season = seasons[-1]
        inner_train = frame[frame["season"] != inner_validation_season]
        inner_validation = frame[frame["season"] == inner_validation_season]
    else:
        races = frame[["race_id", "race_order"]].drop_duplicates().sort_values("race_order")
        if len(races) < 10:
            raise ValueError("At least ten development races are needed for an inner split.")
        cut = int(np.floor(len(races) * 0.8))
        cut = min(max(cut, 1), len(races) - 1)
        validation_ids = set(races.iloc[cut:]["race_id"])
        inner_train = frame[~frame["race_id"].isin(validation_ids)]
        inner_validation = frame[frame["race_id"].isin(validation_ids)]
    inner_train = prepare_frame(inner_train)
    inner_validation = prepare_frame(inner_validation)
    if inner_train["race_order"].max() >= inner_validation["race_order"].min():
        raise ValueError("Inner validation must occur strictly after inner training.")
    return inner_train, inner_validation


def make_logit_preprocessor(train: pd.DataFrame) -> ColumnTransformer:
    features = LOGIT_FEATURES + ["log_market_prob"]
    prep = ColumnTransformer([("num", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), features)], remainder="drop")
    prep.fit(train)
    return prep


def select_penalty(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    penalties: tuple[float, ...],
) -> dict:
    """Select ridge penalty by validation race log loss, matching the baseline."""
    prep = make_logit_preprocessor(train)
    X_train = prep.transform(train)
    X_validation = prep.transform(validation)
    best = None
    trials = []
    for penalty in penalties:
        model = ConditionalLogit(penalty).fit(X_train, train)
        p_validation = model.predict_proba(X_validation, validation)
        score = race_metrics(validation, p_validation)["log_loss"]
        trials.append({"penalty": penalty, "validation_log_loss": score})
        if best is None or score < best["validation_log_loss"]:
            best = {
                "model": model,
                "preprocessor": prep,
                "penalty": float(penalty),
                "validation_log_loss": score,
                "validation_probs": p_validation,
            }
    best["trials"] = trials
    return best


def refit_and_predict(train: pd.DataFrame, evaluation: pd.DataFrame, penalty: float) -> np.ndarray:
    """Refit on the full development window and predict the later outer fold."""
    prep = make_logit_preprocessor(train)
    model = ConditionalLogit(penalty).fit(prep.transform(train), train)
    return model.predict_proba(prep.transform(evaluation), evaluation)


def calibrated_vectors(
    frame: pd.DataFrame,
    raw_model_probs: np.ndarray,
    model_temperature: float,
    market_temperature: float,
) -> tuple[np.ndarray, np.ndarray]:
    model = temperature_transform(frame, raw_model_probs, model_temperature)
    market = temperature_transform(frame, frame["market_prob"].to_numpy(dtype=float), market_temperature)
    assert_probabilities(frame, model)
    assert_probabilities(frame, market)
    return model, market


def metric_rows(
    frame: pd.DataFrame,
    probs_dict: dict[str, np.ndarray],
    **metadata,
) -> list[dict]:
    rows = []
    for name, probs in probs_dict.items():
        assert_probabilities(frame, probs)
        rows.append({
            **metadata,
            "model": name,
            "races": int(frame["race_id"].nunique()),
            "runners": int(len(frame)),
            **race_metrics(frame, probs),
        })
    return rows


def run_rolling_origins(
    data: pd.DataFrame,
    penalties: tuple[float, ...],
    bootstrap: int,
) -> dict:
    """Evaluate three genuinely later outer folds through the 2024/25 season."""
    all_metrics = []
    all_predictions = []
    all_intervals = []
    all_trials = []
    fold_records = []

    for fold_number, validation_season in enumerate(ROLLING_VALIDATION_SEASONS, start=1):
        development_seasons = SEASONS[:fold_number]
        development = prepare_frame(data[data["season"].isin(development_seasons)])
        outer = prepare_frame(data[data["season"] == validation_season])
        inner_train, inner_validation = chronological_inner_split(development)

        selected = select_penalty(inner_train, inner_validation, penalties)
        model_temperature = fit_temperature(inner_validation, selected["validation_probs"])
        market_temperature = fit_temperature(
            inner_validation, inner_validation["market_prob"].to_numpy(dtype=float)
        )
        inner_model, inner_market = calibrated_vectors(
            inner_validation, selected["validation_probs"], model_temperature, market_temperature
        )
        gamma = fit_shrinkage(inner_validation, inner_model, inner_market)

        raw_outer_model = refit_and_predict(development, outer, selected["penalty"])
        outer_model, outer_market = calibrated_vectors(
            outer, raw_outer_model, model_temperature, market_temperature
        )
        outer_shrinkage = market_anchored_shrinkage(outer, outer_model, outer_market, gamma)
        probs = {
            MARKET_LABEL: outer_market,
            MODEL_LABEL: outer_model,
            SHRINKAGE_LABEL: outer_shrinkage,
        }
        fold_label = f"fold_{fold_number}"
        all_metrics.extend(metric_rows(
            outer,
            probs,
            fold=fold_label,
            development_seasons=";".join(development_seasons),
            validation_season=validation_season,
            penalty=selected["penalty"],
            model_temperature=model_temperature,
            market_temperature=market_temperature,
            gamma=gamma,
        ))

        predictions = outer[IDENTIFIER_COLUMNS].copy()
        predictions["fold"] = fold_label
        predictions["market"] = outer_market
        predictions["combined_logit"] = outer_model
        predictions["market_anchored_shrinkage"] = outer_shrinkage
        predictions["gamma"] = gamma
        all_predictions.append(predictions)

        intervals = paired_metric_intervals(outer, probs, benchmark=MARKET_LABEL, bootstrap=bootstrap)
        intervals["fold"] = fold_label
        intervals["validation_season"] = validation_season
        all_intervals.append(intervals)

        for trial in selected["trials"]:
            all_trials.append({
                "fold": fold_label,
                "development_seasons": ";".join(development_seasons),
                "inner_validation_season": inner_validation["season"].iloc[0],
                **trial,
            })
        fold_records.append({
            "fold": fold_label,
            "development_seasons": development_seasons,
            "outer_validation_season": validation_season,
            "inner_training_races": int(inner_train["race_id"].nunique()),
            "inner_validation_races": int(inner_validation["race_id"].nunique()),
            "outer_validation_races": int(outer["race_id"].nunique()),
            "penalty": selected["penalty"],
            "model_temperature": model_temperature,
            "market_temperature": market_temperature,
            "inner_validation_gamma": gamma,
            "development_max_race_order": int(development["race_order"].max()),
            "validation_min_race_order": int(outer["race_order"].min()),
        })
        print(
            f"{fold_label}: train={development_seasons}, validate={validation_season}, "
            f"penalty={selected['penalty']}, gamma={gamma:.6f}",
            flush=True,
        )

    pooled_predictions = pd.concat(all_predictions, ignore_index=True)
    # This weight is fitted only on rolling out-of-sample predictions through 2024/25.
    # It is used for the later 2025/26 evaluation, never to rewrite fold-level scores.
    pooled_gamma = fit_shrinkage(
        pooled_predictions,
        pooled_predictions["combined_logit"].to_numpy(),
        pooled_predictions["market"].to_numpy(),
    )
    return {
        "metrics": pd.DataFrame(all_metrics),
        "predictions": pooled_predictions,
        "intervals": pd.concat(all_intervals, ignore_index=True),
        "penalty_trials": pd.DataFrame(all_trials),
        "folds": fold_records,
        "pooled_gamma": pooled_gamma,
    }


def compare_with_frozen_baseline(
    test: pd.DataFrame,
    test_probs: np.ndarray,
    penalty: float,
) -> dict:
    """Verify exact reproduction before adding the new shrinkage candidate."""
    frozen = pd.read_csv(RESULTS / "test_predictions.csv")
    if len(frozen) != len(test):
        raise ValueError("Frozen test predictions no longer align with the engineered panel.")
    keys = ["race_id", "horse_id", "horse_no"]
    if not frozen[keys].reset_index(drop=True).equals(test[keys].reset_index(drop=True)):
        raise ValueError("Frozen test-prediction keys do not match the current test frame.")
    difference = float(np.max(np.abs(frozen["combined_logit"].to_numpy() - test_probs)))
    frozen_metrics = pd.read_csv(RESULTS / "model_metrics.csv")
    frozen_row = frozen_metrics[
        (frozen_metrics["split"] == "test") & (frozen_metrics["model"] == "combined_logit")
    ].iloc[0]
    current_log_loss = race_metrics(test, test_probs)["log_loss"]
    metric_difference = abs(float(frozen_row["log_loss"]) - current_log_loss)
    reproduced = difference <= 1e-8 and metric_difference <= 1e-8
    if not reproduced:
        raise ValueError(
            "The combined-logit baseline could not be reproduced; refusing to relabel "
            f"the upgrade. Max prediction difference={difference}, "
            f"log-loss difference={metric_difference}."
        )
    return {
        "reproduced": True,
        "selected_penalty": float(penalty),
        "max_absolute_prediction_difference": difference,
        "absolute_log_loss_difference": metric_difference,
    }


def run_interim_test_evaluation(
    data: pd.DataFrame,
    penalties: tuple[float, ...],
    pooled_gamma: float,
    bootstrap: int,
) -> dict:
    """Apply the frozen upgrade rule to the untouched 2025/26 interim hold-out."""
    train = prepare_frame(data[data["season"].isin(SEASONS[:3])])
    validation = prepare_frame(data[data["season"] == "2024/25"])
    test = prepare_frame(data[data["season"] == "2025/26"])
    selected = select_penalty(train, validation, penalties)
    model_temperature = fit_temperature(validation, selected["validation_probs"])
    market_temperature = fit_temperature(validation, validation["market_prob"].to_numpy(dtype=float))
    raw_test_model = selected["model"].predict_proba(
        selected["preprocessor"].transform(test), test
    )
    test_model, test_market = calibrated_vectors(
        test, raw_test_model, model_temperature, market_temperature
    )
    baseline_check = compare_with_frozen_baseline(test, test_model, selected["penalty"])
    test_shrinkage = market_anchored_shrinkage(test, test_model, test_market, pooled_gamma)
    probs = {
        MARKET_LABEL: test_market,
        MODEL_LABEL: test_model,
        SHRINKAGE_LABEL: test_shrinkage,
    }
    metrics = pd.DataFrame(metric_rows(
        test,
        probs,
        evaluation="2025/26 interim hold-out",
        penalty=selected["penalty"],
        model_temperature=model_temperature,
        market_temperature=market_temperature,
        gamma=pooled_gamma,
    ))
    predictions = test[IDENTIFIER_COLUMNS].copy()
    predictions["market"] = test_market
    predictions["combined_logit"] = test_model
    predictions["market_anchored_shrinkage"] = test_shrinkage
    predictions["gamma"] = pooled_gamma
    intervals = paired_metric_intervals(test, probs, benchmark=MARKET_LABEL, bootstrap=bootstrap)
    return {
        "metrics": metrics,
        "predictions": predictions,
        "intervals": intervals,
        "baseline_check": baseline_check,
        "model_temperature": model_temperature,
        "market_temperature": market_temperature,
        "penalty_trials": selected["trials"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS / "semester2_upgrade",
        help="New output directory; frozen interim result files are never overwritten.",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=5000,
        help="Meeting-cluster bootstrap replicates for paired intervals (default: 5000).",
    )
    parser.add_argument(
        "--penalties",
        type=str,
        default=",".join(str(value) for value in DEFAULT_PENALTIES),
        help="Comma-separated conditional-logit ridge grid; keep this prespecified.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.bootstrap < 1:
        raise ValueError("At least one bootstrap replicate is required.")
    if args.output_dir.resolve() == RESULTS.resolve():
        raise ValueError("Use a separate output directory; the frozen results root is protected.")
    penalties = tuple(float(value) for value in args.penalties.split(",") if value.strip())
    if not penalties or any(value <= 0 for value in penalties):
        raise ValueError("Every ridge penalty must be positive.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_model_data()
    rolling = run_rolling_origins(data, penalties, args.bootstrap)
    interim_test = run_interim_test_evaluation(
        data, penalties, rolling["pooled_gamma"], args.bootstrap
    )

    rolling["metrics"].to_csv(args.output_dir / "rolling_origin_metrics.csv", index=False)
    rolling["intervals"].to_csv(args.output_dir / "rolling_origin_paired_intervals.csv", index=False)
    rolling["penalty_trials"].to_csv(args.output_dir / "rolling_origin_penalty_trials.csv", index=False)
    interim_test["metrics"].to_csv(args.output_dir / "shrinkage_test_metrics.csv", index=False)
    interim_test["intervals"].to_csv(args.output_dir / "shrinkage_test_paired_intervals.csv", index=False)

    advanced = run_advanced_upgrade(Path(__file__).resolve().parents[2], args.output_dir, args.bootstrap)
    summary = {
        "upgrade": "Rolling-origin evaluation and market-anchored shrinkage",
        "baseline_files_modified": False,
        "seasons": SEASONS,
        "rolling_validation_seasons": ROLLING_VALIDATION_SEASONS,
        "shrinkage": {
            "formula": "softmax(log(q) + gamma * (log(p) - log(q)))",
            "gamma_bounds": [0.0, 1.0],
            "pooled_gamma_fitted_on_rolling_predictions_through_2024_25": rolling["pooled_gamma"],
            "test_outcomes_used_to_fit_gamma": False,
        },
        "rolling_folds": rolling["folds"],
        "final_interim_model": {
            "training_seasons": SEASONS[:3],
            "validation_season": "2024/25",
            "test_season": "2025/26",
            "penalty": interim_test["baseline_check"]["selected_penalty"],
            "model_temperature": interim_test["model_temperature"],
            "market_temperature": interim_test["market_temperature"],
            "penalty_trials": interim_test["penalty_trials"],
        },
        "baseline_reproduction_check": interim_test["baseline_check"],
        "compare_with_frozen_baseline": interim_test["baseline_check"]["reproduced"],
        "advanced_mathematical_upgrade": advanced,
        "interpretation": (
            "The 2025/26 shrinkage evaluation is interim hold-out evidence, not a confirmed "
            "future result or proof of market superiority. A genuinely new period is required "
            "for subsequent confirmatory claims. Final archived odds still do not establish "
            "betting executability."
        ),
    }
    (args.output_dir / "semester2_upgrade_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    columns = [
        "fold", "validation_season", "model", "log_loss", "brier", "top1", "ece", "gamma"
    ]
    print("\nRolling-origin metrics:", flush=True)
    print(rolling["metrics"][columns].to_string(index=False), flush=True)
    print("\n2025/26 interim hold-out metrics:", flush=True)
    print(interim_test["metrics"][["model", "log_loss", "brier", "top1", "ece", "gamma"]].to_string(index=False), flush=True)
    print(f"\nPooled shrinkage gamma: {rolling['pooled_gamma']:.8f}", flush=True)
    print(f"Outputs: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
