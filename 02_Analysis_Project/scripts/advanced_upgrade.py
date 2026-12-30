"""Empirical pipeline for the five mathematical upgrade pillars."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from causal_upgrade_features import CAUSAL_FEATURES, build_causal_upgrade_panel
from math_upgrade_lib import (
    EXTENDED_RIDGE_GRID, FUNDAMENTAL_RIDGE_GRID, SEED, MedianStandardizer,
    bca_interval, conditional_logit_objective, delta_method_standard_errors,
    design_diagnostics, expanding_blocks, fit_benter_pool, fit_fundamental_oof,
    fit_market_tau, fit_race_logit, fractional_targets, grouped_softmax,
    incremental_information_tests, race_layout, race_log_loss,
    race_log_loss_vector, race_softmax_gradient_hessian,
)

SEASONS = ["2021/22", "2022/23", "2023/24", "2024/25", "2025/26"]


def prepare(frame):
    return frame.sort_values(["race_order", "horse_no"]).reset_index(drop=True).copy()


def metric_dict(frame, probabilities):
    sizes, starts = race_layout(frame["race_id"])
    y = fractional_targets(frame)
    p = np.asarray(probabilities, dtype=float)
    brier = np.add.reduceat((p - y) ** 2, starts)
    top = []
    for start, size in zip(starts, sizes):
        winner = np.argmax(p[start:start + size]) + start
        top.append(float(y[winner] > 0))
    return {
        "log_loss": race_log_loss(p, y, sizes, starts), "brier": float(brier.mean()),
        "top1": float(np.mean(top)), "races": int(len(sizes)),
    }


def metric_rows(frame, probability_dict, **metadata):
    return [{"model": name, **metadata, **metric_dict(frame, values)}
            for name, values in probability_dict.items()]


def fit_market_offset_oof(frame, features, penalties=EXTENDED_RIDGE_GRID, blocks=3):
    frame = frame.reset_index(drop=True)
    predictions = {float(penalty): np.full(len(frame), np.nan) for penalty in penalties}
    weights = {float(penalty): np.full(len(frame), np.nan) for penalty in penalties}
    trials = []
    for block, (train, validation) in enumerate(expanding_blocks(frame, blocks=blocks), start=1):
        scaler = MedianStandardizer().fit(train, features, whiten=False)
        Z_train, Z_validation = scaler.transform(train), scaler.transform(validation)
        X_train = np.column_stack([train["log_market_prob"], Z_train])
        X_validation = np.column_stack([validation["log_market_prob"], Z_validation])
        y_train, y_validation = fractional_targets(train), fractional_targets(validation)
        sizes, starts = race_layout(validation["race_id"])
        initial = np.r_[1.0, np.zeros(len(features))]
        for penalty in penalties:
            model = fit_race_logit(
                X_train, train["race_id"], y_train, penalty=float(penalty),
                unpenalized=(0,), initial=initial,
            )
            initial = model.coefficients.copy()
            p_validation = model.predict(X_validation, validation["race_id"])
            predictions[float(penalty)][validation.index.to_numpy()] = p_validation
            weights[float(penalty)][validation.index.to_numpy()] = model.coefficients[0]
            trials.append({
                "block": block, "penalty": float(penalty), "market_weight": model.coefficients[0],
                "validation_log_loss": race_log_loss(p_validation, y_validation, sizes, starts),
            })
    mask = np.isfinite(predictions[float(penalties[0])])
    subset = frame.loc[mask]
    sizes, starts = race_layout(subset["race_id"])
    y = fractional_targets(subset)
    scores = {penalty: race_log_loss(values[mask], y, sizes, starts)
              for penalty, values in predictions.items()}
    selected = min(scores, key=lambda value: (scores[value], value))
    return {"penalty": float(selected), "predictions": predictions, "weights": weights,
            "mask": mask, "scores": scores, "trials": trials}


def isotropic_diagnostic(frame, features, market_offset, blocks=3):
    penalties = list(EXTENDED_RIDGE_GRID) + [1e6]
    predictions = {float(penalty): np.full(len(frame), np.nan) for penalty in penalties}
    weights = {float(penalty): np.full(len(frame), np.nan) for penalty in penalties}
    for train, validation in expanding_blocks(frame, blocks=blocks):
        scaler = MedianStandardizer().fit(train, features, whiten=False)
        Z_train, Z_validation = scaler.transform(train), scaler.transform(validation)
        market_mean = float(train["log_market_prob"].mean())
        market_scale = float(train["log_market_prob"].std())
        if market_scale < 1e-12:
            market_scale = 1.0
        X_train = np.column_stack([
            (train["log_market_prob"].to_numpy() - market_mean) / market_scale, Z_train,
        ])
        X_validation = np.column_stack([
            (validation["log_market_prob"].to_numpy() - market_mean) / market_scale, Z_validation,
        ])
        initial = np.zeros(X_train.shape[1])
        for penalty in penalties:
            model = fit_race_logit(
                X_train, train["race_id"], fractional_targets(train), penalty=float(penalty),
                initial=initial,
            )
            initial = model.coefficients.copy()
            predictions[float(penalty)][validation.index.to_numpy()] = model.predict(
                X_validation, validation["race_id"]
            )
            weights[float(penalty)][validation.index.to_numpy()] = model.coefficients[0] / market_scale
    mask = market_offset["mask"]
    subset = frame.loc[mask].reset_index(drop=True)
    sizes, starts = race_layout(subset["race_id"])
    y = fractional_targets(subset)
    market_tau = fit_market_tau(subset["race_id"], subset["log_market_prob"], y)
    rows = []
    for penalty in penalties:
        rows.append({
            "fold": "fold_1", "method": "Isotropic Ridge", "penalty": penalty,
            "validation_log_loss": race_log_loss(predictions[penalty][mask], y, sizes, starts),
            "fitted_market_weight": float(np.nanmean(weights[penalty])),
            "full_development_market_tau": market_tau,
        })
        if penalty in market_offset["predictions"]:
            rows.append({
                "fold": "fold_1", "method": "Market-Prior Ridge", "penalty": penalty,
                "validation_log_loss": market_offset["scores"][penalty],
                "fitted_market_weight": float(np.nanmean(market_offset["weights"][penalty][mask])),
                "full_development_market_tau": market_tau,
            })
    scaler = MedianStandardizer().fit(frame, features, whiten=False)
    X = np.column_stack([frame["log_market_prob"], scaler.transform(frame)])
    limit_model = fit_race_logit(
        X, frame["race_id"], fractional_targets(frame), penalty=1e6,
        unpenalized=(0,), initial=np.r_[market_tau, np.zeros(len(features))],
    )
    full_tau = fit_market_tau(frame["race_id"], frame["log_market_prob"], fractional_targets(frame))
    rows.append({
        "fold": "fold_1", "method": "Market-Prior Ridge", "penalty": 1e6,
        "validation_log_loss": race_log_loss(
            grouped_softmax(market_tau * subset["log_market_prob"].to_numpy(), sizes, starts), y, sizes, starts
        ),
        "fitted_market_weight": float(limit_model.coefficients[0]),
        "full_development_market_tau": full_tau,
        "fundamental_max_abs_coefficient": float(np.max(np.abs(limit_model.coefficients[1:]))),
        "market_limit_absolute_error": float(abs(limit_model.coefficients[0] - full_tau)),
    })
    return rows


def fit_outer_model(development, outer, features=CAUSAL_FEATURES, diagnostic=False):
    development, outer = prepare(development), prepare(outer)
    fundamental = fit_fundamental_oof(development, features, blocks=3)
    combined = fit_market_offset_oof(development, features, blocks=3)
    mask = fundamental["oof_mask"]
    oof = development.loc[mask].reset_index(drop=True)
    log_fund_oof = np.log(np.clip(fundamental["predictions"][mask], 1e-12, 1.0))
    stage2 = fit_benter_pool(
        oof["race_id"], oof["log_market_prob"], log_fund_oof, fractional_targets(oof),
        nonnegative=True,
    )
    stage2_free = fit_benter_pool(
        oof["race_id"], oof["log_market_prob"], log_fund_oof, fractional_targets(oof),
    )
    tau_market = fit_market_tau(
        development["race_id"], development["log_market_prob"], fractional_targets(development),
    )
    scaler = MedianStandardizer().fit(development, features, whiten=False)
    Z_development, Z_outer = scaler.transform(development), scaler.transform(outer)
    fundamental_model = fit_race_logit(
        Z_development, development["race_id"], fractional_targets(development),
        penalty=fundamental["penalty"],
    )
    p_fund_outer = fundamental_model.predict(Z_outer, outer["race_id"])
    log_fund_outer = np.log(np.clip(p_fund_outer, 1e-12, 1.0))
    X_development = np.column_stack([development["log_market_prob"], Z_development])
    X_outer = np.column_stack([outer["log_market_prob"], Z_outer])
    market_model = fit_race_logit(
        X_development, development["race_id"], fractional_targets(development),
        penalty=combined["penalty"], unpenalized=(0,),
        initial=np.r_[tau_market, np.zeros(len(features))],
    )
    sizes, starts = race_layout(outer["race_id"])
    log_market = outer["log_market_prob"].to_numpy(dtype=float)
    probabilities = {
        "Market": grouped_softmax(tau_market * log_market, sizes, starts),
        "Fundamental Logit": p_fund_outer,
        "Market-Offset Ridge": market_model.predict(X_outer, outer["race_id"]),
        "Benter Nonnegative Pool": grouped_softmax(
            stage2.coefficients[0] * log_market + stage2.coefficients[1] * log_fund_outer,
            sizes, starts,
        ),
        "Benter Unconstrained Pool": grouped_softmax(
            stage2_free.coefficients[0] * log_market + stage2_free.coefficients[1] * log_fund_outer,
            sizes, starts,
        ),
    }
    prediction_frame = outer[["race_id", "date", "season", "race_no", "horse_no", "horse_id",
                              "won", "win_odds", "win_dividend_hkd10", "race_order",
                              "log_market_prob"]].copy()
    prediction_frame["log_fundamental"] = log_fund_outer
    for name, values in probabilities.items():
        prediction_frame[name] = values
    parameters = {
        "lambda_fundamental": fundamental["penalty"], "lambda_market_offset": combined["penalty"],
        "tau_market_full_development": tau_market,
        "benter_tau": float(stage2.coefficients[0]), "alpha_nonnegative": float(stage2.coefficients[1]),
        "benter_tau_unconstrained": float(stage2_free.coefficients[0]),
        "alpha_unconstrained": float(stage2_free.coefficients[1]),
        "oof_races": int(oof["race_id"].nunique()),
        "fundamental_oof_scores": fundamental["scores"],
        "market_offset_oof_scores": combined["scores"],
    }
    diagnostic_rows = isotropic_diagnostic(development, features, combined) if diagnostic else []
    return {
        "probabilities": probabilities, "predictions": prediction_frame, "parameters": parameters,
        "diagnostics": diagnostic_rows, "market_model": market_model, "X_outer": X_outer,
        "fundamental_model": fundamental_model, "Z_outer": Z_outer,
        "fundamental_trials": fundamental["trials"], "market_offset_trials": combined["trials"],
    }


def run_rolling_upgrade(panel):
    metrics, predictions, tests, parameters = [], [], [], []
    diagnostics, fundamental_trials, market_trials = [], [], []
    for fold, season in enumerate(SEASONS[1:4], start=1):
        development = panel[panel["season"].isin(SEASONS[:fold])]
        outer = panel[panel["season"] == season]
        fitted = fit_outer_model(development, outer, diagnostic=(fold == 1))
        label = f"fold_{fold}"
        metrics.extend(metric_rows(outer, fitted["probabilities"], fold=label, validation_season=season))
        fitted["predictions"]["fold"] = label
        predictions.append(fitted["predictions"])
        tests.append(incremental_information_tests(
            outer, outer["log_market_prob"].to_numpy(),
            fitted["predictions"]["log_fundamental"].to_numpy(), label,
            oos_candidate_probabilities=fitted["predictions"]["Market-Offset Ridge"].to_numpy(),
            oos_market_probabilities=fitted["predictions"]["Market"].to_numpy(),
        ))
        parameters.append({"fold": label, "validation_season": season, **fitted["parameters"]})
        diagnostics.extend(fitted["diagnostics"])
        for row in fitted["fundamental_trials"]:
            fundamental_trials.append({"fold": label, **row})
        for row in fitted["market_offset_trials"]:
            market_trials.append({"fold": label, **row})
        print(f"Advanced {label}: {json.dumps({k: v for k, v in fitted['parameters'].items() if np.isscalar(v)})}", flush=True)
    pooled = pd.concat(predictions, ignore_index=True)
    tests.append(incremental_information_tests(
        pooled, pooled["log_market_prob"].to_numpy(), pooled["log_fundamental"].to_numpy(),
        "pooled_rolling",
        oos_candidate_probabilities=pooled["Market-Offset Ridge"].to_numpy(),
        oos_market_probabilities=pooled["Market"].to_numpy(),
    ))
    development = panel[panel["season"].isin(SEASONS[:4])]
    holdout = panel[panel["season"] == "2025/26"]
    final = fit_outer_model(development, holdout)
    metrics.extend(metric_rows(holdout, final["probabilities"], fold="holdout", validation_season="2025/26"))
    tests.append(incremental_information_tests(
        holdout, holdout["log_market_prob"].to_numpy(), final["predictions"]["log_fundamental"].to_numpy(),
        "2025/26_holdout",
        oos_candidate_probabilities=final["predictions"]["Market-Offset Ridge"].to_numpy(),
        oos_market_probabilities=final["predictions"]["Market"].to_numpy(),
    ))
    parameters.append({"fold": "holdout", "validation_season": "2025/26", **final["parameters"]})
    return {
        "metrics": pd.DataFrame(metrics), "predictions": pooled, "tests": pd.DataFrame(tests),
        "parameters": parameters, "diagnostics": pd.DataFrame(diagnostics),
        "fundamental_trials": pd.DataFrame(fundamental_trials),
        "market_offset_trials": pd.DataFrame(market_trials), "final": final,
        "holdout": prepare(holdout),
    }


def collinearity_and_signs(panel):
    from analyze import LOGIT_FEATURES

    matched = panel[panel.groupby("race_id")["won"].transform("sum") == 1]
    development = prepare(matched[matched["season"].isin(SEASONS[:4])])
    rows = []
    for design, features in [("Legacy", LOGIT_FEATURES), ("Domain-orthogonalized causal", CAUSAL_FEATURES)]:
        scaler = MedianStandardizer().fit(development, features, whiten=False)
        rows.append({"design": design, **design_diagnostics(scaler.transform(development))})

    legacy_features = LOGIT_FEATURES + ["log_market_prob"]
    legacy_scaler = MedianStandardizer().fit(development, legacy_features, whiten=False)
    legacy_model = fit_race_logit(
        legacy_scaler.transform(development), development["race_id"],
        fractional_targets(development), penalty=0.01,
    )
    causal_scaler = MedianStandardizer().fit(development, CAUSAL_FEATURES, whiten=False)
    upgraded_X = np.column_stack([
        development["log_market_prob"].to_numpy(dtype=float), causal_scaler.transform(development),
    ])
    upgraded_model = fit_race_logit(
        upgraded_X, development["race_id"], fractional_targets(development),
        penalty=0.01, unpenalized=(0,), initial=np.r_[1.0, np.zeros(len(CAUSAL_FEATURES))],
    )
    sign_rows = []
    for feature, expected in [("jockey_win_rate", 1), ("horse_last3_finish", -1)]:
        legacy_coef = legacy_model.coefficients[legacy_features.index(feature)]
        causal_name = "jockey_win_rate_causal" if feature == "jockey_win_rate" else feature
        upgraded_coef = upgraded_model.coefficients[1 + CAUSAL_FEATURES.index(causal_name)]
        legacy_reversal = legacy_coef * expected <= 0
        upgraded_reversal = upgraded_coef * expected <= 0
        sign_rows.append({
            "feature": feature, "expected_sign": expected,
            "legacy_model": "Combined Logit", "upgraded_model": "Market-Offset Ridge",
            "legacy_coefficient": legacy_coef, "upgraded_coefficient": upgraded_coef,
            "legacy_sign_reversal": legacy_reversal, "upgraded_sign_reversal": upgraded_reversal,
            "expected_sign_preserved": bool(not upgraded_reversal),
            "sign_reversal_eliminated": bool(legacy_reversal and not upgraded_reversal),
        })
    return pd.DataFrame(rows), pd.DataFrame(sign_rows)


def dead_heat_diagnostics(panel, summary):
    dead_heat_ids = panel.groupby("race_id")["won"].sum().loc[lambda values: values > 1].index
    sample = prepare(panel[panel["race_id"].isin(dead_heat_ids[:1])])
    scaler = MedianStandardizer().fit(sample, CAUSAL_FEATURES[:5], whiten=False)
    X = scaler.transform(sample)
    y = fractional_targets(sample)
    sizes, starts = race_layout(sample["race_id"])
    coefficients = np.linspace(-0.2, 0.3, X.shape[1])
    penalties = np.zeros(X.shape[1])
    _, gradient = conditional_logit_objective(coefficients, X, y, sizes, starts, penalties)
    numeric = []
    for column in range(X.shape[1]):
        delta = np.zeros(X.shape[1])
        delta[column] = 1e-6
        high = conditional_logit_objective(coefficients + delta, X, y, sizes, starts, penalties)[0]
        low = conditional_logit_objective(coefficients - delta, X, y, sizes, starts, penalties)[0]
        numeric.append((high - low) / 2e-6)
    target_sum = np.add.reduceat(y, starts)
    return {
        **summary, "fractional_target_max_sum_error": float(np.max(np.abs(target_sum - 1))),
        "dead_heat_gradient_max_finite_difference_error": float(np.max(np.abs(gradient - numeric))),
        "full_sample_includes_dead_heats": True,
        "matched_benchmark_races_retained": summary["matched_single_winner_races"],
    }


def warmup_sensitivity(rolling):
    rows = []
    for label, frame in [("All rolling outer folds", rolling),
                         ("2021/22 feature burn-in; first outer fold excluded",
                          rolling[rolling["fold"] != "fold_1"].reset_index(drop=True))]:
        for model in ["Market", "Market-Offset Ridge", "Benter Nonnegative Pool", "Fundamental Logit"]:
            rows.append({"evaluation_window": label, "model": model, **metric_dict(frame, frame[model])})
    return pd.DataFrame(rows)


def run_softmax_lightgbm(panel, frozen_predictions, frozen_metrics):
    import lightgbm as lgb
    from analyze import LGBM_CATEGORICAL, LGBM_NUMERIC, LOGIT_FEATURES, make_preprocessors

    matched = panel[panel.groupby("race_id")["won"].transform("sum") == 1]
    train = prepare(matched[matched["season"].isin(SEASONS[:3])])
    validation = prepare(matched[matched["season"] == "2024/25"])
    test = prepare(matched[matched["season"] == "2025/26"])
    _, preprocessor = make_preprocessors(train, LOGIT_FEATURES, LGBM_NUMERIC)
    X_train, X_validation, X_test = [preprocessor.transform(frame) for frame in [train, validation, test]]
    tau = fit_market_tau(train["race_id"], train["log_market_prob"], fractional_targets(train))
    offsets = [tau * frame["log_market_prob"].to_numpy(dtype=float) for frame in [train, validation, test]]
    layouts = [race_layout(frame["race_id"]) for frame in [train, validation, test]]
    targets = [fractional_targets(frame) for frame in [train, validation, test]]
    weights = [1.0 / frame["field_size"].to_numpy(dtype=float) for frame in [train, validation]]
    datasets = []
    for X, y, offset, layout, weight in [
        (X_train, targets[0], offsets[0], layouts[0], weights[0]),
        (X_validation, targets[1], offsets[1], layouts[1], weights[1]),
    ]:
        dataset = lgb.Dataset(X, label=y, weight=weight, init_score=offset, free_raw_data=False)
        datasets.append(dataset)

    def objective_factory(offset, y, layout):
        sizes, starts = layout
        def objective(preds, dataset):
            raw = np.asarray(preds) - offset
            return race_softmax_gradient_hessian(raw, offset, y, sizes, starts)
        return objective

    def evaluation_factory(y, layout):
        sizes, starts = layout
        def evaluation(preds, dataset):
            probabilities = grouped_softmax(np.asarray(preds), sizes, starts)
            return "race_softmax_nll", race_log_loss(probabilities, y, sizes, starts), False
        return evaluation

    parameters = {
        "objective": "custom", "metric": "None", "learning_rate": 0.025, "num_leaves": 15,
        "min_data_in_leaf": 100, "feature_fraction": 0.85, "bagging_fraction": 0.9,
        "bagging_freq": 1, "lambda_l1": 0.2, "lambda_l2": 5.0, "verbosity": -1,
        "seed": SEED, "num_threads": 8, "deterministic": True, "force_col_wise": True,
    }
    parameters["objective"] = objective_factory(offsets[0], targets[0], layouts[0])
    booster = lgb.train(
        parameters, datasets[0], num_boost_round=1200, valid_sets=[datasets[1]],
        feval=evaluation_factory(targets[1], layouts[1]),
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
    )
    custom = []
    for X, offset, layout in zip([X_validation, X_test], offsets[1:], layouts[1:]):
        raw = booster.predict(X, raw_score=True, num_iteration=booster.best_iteration)
        custom.append(grouped_softmax(raw + offset, *layout))
    rows = []
    for split, frame, probabilities in [("validation", validation, custom[0]), ("test", test, custom[1])]:
        rows.append({"split": split, "model": "Race-Softmax Market-Offset LightGBM",
                     "market_tau": tau, "best_iteration": int(booster.best_iteration),
                     "unique_probability_count": int(len(np.unique(probabilities))),
                     **metric_dict(frame, probabilities)})
    for split in ["validation", "test"]:
        row = frozen_metrics[(frozen_metrics["split"] == split) &
                             (frozen_metrics["model"] == "combined_lgbm")].iloc[0]
        rows.append({"split": split, "model": "Baseline Binary-Normalized LightGBM",
                     "market_tau": np.nan, "best_iteration": 350,
                     "log_loss": float(row["log_loss"]), "brier": float(row["brier"]),
                     "top1": float(row["top1"]), "races": int(test["race_id"].nunique() if split == "test" else validation["race_id"].nunique()),
                     "unique_probability_count": int(frozen_predictions["combined_lgbm"].nunique()) if split == "test" else np.nan})
    comparison = pd.DataFrame(rows)
    baseline_test = comparison[(comparison["split"] == "test") &
                               (comparison["model"] == "Baseline Binary-Normalized LightGBM")]["log_loss"].iloc[0]
    market_test = frozen_metrics[(frozen_metrics["split"] == "test") &
                                 (frozen_metrics["model"] == "Market")]["log_loss"].iloc[0]
    comparison["test_baseline_minus_market"] = baseline_test - market_test
    return comparison


def _betting_bootstrap(profit, stake, bootstrap):
    count = len(profit)
    if stake.sum() <= 0:
        return float("nan"), (float("nan"), float("nan")), (float("nan"), float("nan"))
    point = float(profit.sum() / stake.sum())
    indices = np.random.default_rng(SEED + 40).integers(0, count, size=(bootstrap, count))
    profit_sums = profit[indices].sum(axis=1)
    stake_sums = stake[indices].sum(axis=1)
    samples = np.divide(profit_sums, stake_sums, out=np.full(bootstrap, np.nan), where=stake_sums > 0)
    leave_profit = profit.sum() - profit
    leave_stake = stake.sum() - stake
    jackknife = np.divide(leave_profit, leave_stake, out=np.full(count, np.nan), where=leave_stake > 0)
    percentile = tuple(float(value) for value in np.nanquantile(samples, [0.025, 0.975]))
    bca = bca_interval(point, samples, jackknife)
    return point, percentile, bca


def uncertainty_aware_betting(final, holdout, bootstrap, model_name="Market-Offset Ridge"):
    matched = holdout[holdout.groupby("race_id")["won"].transform("sum") == 1].reset_index(drop=True)
    final_predictions = final["predictions"].set_index(["race_id", "horse_no"])
    matched_index = pd.MultiIndex.from_frame(matched[["race_id", "horse_no"]])
    positions = final_predictions.index.get_indexer(matched_index)
    if model_name == "Market-Offset Ridge":
        X = final["X_outer"][positions]
        fitted_model = final["market_model"]
    elif model_name == "Fundamental Logit":
        X = final["Z_outer"][positions]
        fitted_model = final["fundamental_model"]
    else:
        raise ValueError("Unknown probability model for uncertainty analysis.")
    standard_errors = delta_method_standard_errors(fitted_model, X, matched["race_id"])
    probabilities = final_predictions[model_name].to_numpy()[positions]
    meetings = np.array(sorted(matched["date"].unique()))
    if len(meetings) != 88:
        raise ValueError(f"Expected 88 hold-out meetings, found {len(meetings)}.")
    rows = []
    specifications = [(method, kappa, edge) for edge in [0.0, 0.05]
                      for method, kappa in [("lcb", 0.0), ("lcb", 0.5), ("lcb", 1.0),
                                            ("lcb", 1.645), ("kelly", 1.0)]]
    for method, kappa, edge_threshold in specifications:
        lower_probability = np.clip(probabilities - kappa * standard_errors, 1e-8, 1.0)
        work = matched[["race_id", "date", "race_order", "horse_no", "won", "win_odds",
                        "win_dividend_hkd10"]].copy()
        work["probability"] = probabilities
        work["standard_error"] = standard_errors
        work["lcb_probability"] = lower_probability
        work["edge"] = lower_probability * work["win_odds"] - 1
        work = work[(work["edge"] > edge_threshold) & (work["win_odds"] <= 30)].copy()
        work = work.sort_values(["race_id", "edge", "horse_no"], ascending=[True, False, True]).groupby(
            "race_id", as_index=False
        ).head(1).sort_values("race_order")
        bankroll = 100000.0
        ledgers = []
        for _, bet in work.iterrows():
            if method == "lcb":
                stake = 10.0
            else:
                full_kelly = max(0.0, (bet["lcb_probability"] * bet["win_odds"] - 1) /
                                 max(1e-12, bet["win_odds"] - 1))
                stake = min(bankroll, bankroll * 0.25 * min(full_kelly, 0.02))
            gross = stake * bet["win_dividend_hkd10"] / 10.0 if bet["won"] == 1 else 0.0
            profit = gross - stake
            bankroll += profit
            ledgers.append({**bet.to_dict(), "stake": stake, "net_profit": profit})
        ledger = pd.DataFrame(ledgers)
        meeting_profit = pd.Series(0.0, index=meetings)
        meeting_stake = pd.Series(0.0, index=meetings)
        if not ledger.empty:
            meeting_profit = meeting_profit.add(ledger.groupby("date")["net_profit"].sum(), fill_value=0.0)
            meeting_stake = meeting_stake.add(ledger.groupby("date")["stake"].sum(), fill_value=0.0)
        roi, percentile, bca = _betting_bootstrap(
            meeting_profit.to_numpy(dtype=float), meeting_stake.to_numpy(dtype=float), bootstrap,
        )
        if ledger.empty:
            total_profit = total_stake = max_drawdown = profit_without = 0.0
            strike = np.nan
        else:
            total_profit = float(ledger["net_profit"].sum())
            total_stake = float(ledger["stake"].sum())
            cumulative = ledger["net_profit"].cumsum().to_numpy()
            max_drawdown = float((np.maximum.accumulate(np.r_[0.0, cumulative])[1:] - cumulative).max())
            winning = ledger[ledger["won"] == 1]
            top_profit = float(winning["net_profit"].max()) if not winning.empty else 0.0
            profit_without = total_profit - top_profit
            strike = float(ledger["won"].mean())
        rows.append({
            "probability_model": model_name,
            "strategy": "LCB flat-stake" if method == "lcb" else "Uncertainty-shrunk quarter-Kelly",
            "kappa": kappa, "kelly_fraction": 0.0 if method == "lcb" else 0.25,
            "edge_threshold": edge_threshold, "bets": int(len(ledger)), "meetings_including_zero_bet": int(len(meetings)),
            "stake_hkd": total_stake, "profit_hkd": total_profit, "roi": roi,
            "strike_rate": strike, "max_drawdown_hkd": max_drawdown,
            "roi_percentile_ci95_low": percentile[0], "roi_percentile_ci95_high": percentile[1],
            "roi_bca_ci95_low": bca[0], "roi_bca_ci95_high": bca[1],
            "profit_without_top1_win": profit_without,
            "bootstrap_replicates": int(bootstrap),
        })
    return pd.DataFrame(rows), standard_errors


def race5_polytope(repository_root):
    money_root = Path(repository_root) / "04_Money_Flow_Prototype"
    if str(money_root) not in sys.path:
        sys.path.insert(0, str(money_root))
    from analyze_money_flow import load_records, state_from_record
    from polytope_bounds import project_simplex_box, simplex_box_intervals

    raw_path = money_root / "validation/live_20261129/race_5_raw.jsonl"
    records, inputs = load_records([raw_path])
    states = [state_from_record(record) for record in records]
    states = sorted([state for state in states if state is not None and state["race_no"] == 5],
                    key=lambda state: state["observed"])
    prepared = []
    runner_count = len(states[0]["runners"])
    for state in states:
        numbers = sorted(state["runners"], key=int)
        if len(numbers) != runner_count:
            raise ValueError("Race 5 runner counts must remain aligned across snapshots.")
        odds = [state["runners"][number]["decimal_odds"] for number in numbers]
        initial = [state["runners"][number]["implied_stake"] for number in numbers]
        intervals = simplex_box_intervals(odds, state["investment"], state["payout_rate"])
        euclidean = project_simplex_box(
            initial, intervals["lower"], intervals["upper"], state["investment"], "euclidean",
        )
        kl = project_simplex_box(initial, intervals["lower"], intervals["upper"], state["investment"], "kl")
        prepared.append((state, numbers, odds, initial, intervals, euclidean, kl))
    variable_count = len(states) * runner_count
    equality = np.zeros((len(states), variable_count))
    bounds = []
    for snapshot_index, (state, numbers, odds, initial, intervals, euclidean, kl) in enumerate(prepared):
        start = snapshot_index * runner_count
        equality[snapshot_index, start:start + runner_count] = 1.0
        bounds.extend(zip(intervals["lower"], intervals["upper"]))
    inequalities = np.zeros(((len(states) - 1) * runner_count, variable_count))
    row = 0
    for snapshot_index in range(1, len(states)):
        for runner_index in range(runner_count):
            previous = (snapshot_index - 1) * runner_count + runner_index
            current = snapshot_index * runner_count + runner_index
            inequalities[row, previous] = 1.0
            inequalities[row, current] = -1.0
            row += 1
    monotone_fit = linprog(
        np.zeros(variable_count), A_ub=inequalities, b_ub=np.zeros(len(inequalities)),
        A_eq=equality, b_eq=np.array([state["investment"] for state in states]),
        bounds=bounds, method="highs",
    )
    monotone = bool(monotone_fit.success)
    monotone_values = monotone_fit.x if monotone else np.full(variable_count, np.nan)
    rows = []
    for snapshot_index, (state, numbers, odds, initial, intervals, euclidean, kl) in enumerate(prepared):
        for index, number in enumerate(numbers):
            rows.append({
                "record_id": state["record_id"], "observed_at_utc": state["observed_at_utc"],
                "runner_no": int(number), "decimal_odds": odds[index], "odds_tick": 0.1 if odds[index] < 10 else 1.0,
                "pool_total": state["investment"], "payout_rate": state["payout_rate"],
                "naive_implied_stake_upper": initial[index],
                "pool_closure_relative": state["pool_closure_relative"],
                "box_lower": intervals["box_lower"][index], "box_upper": intervals["box_upper"][index],
                "simplex_box_min": intervals["lower"][index], "simplex_box_max": intervals["upper"][index],
                "euclidean_projection": euclidean[index], "kl_projection": kl[index],
                "monotone_projection": monotone_values[snapshot_index * runner_count + index],
                "snapshot_feasible": intervals["feasible"],
                "monotone_feasible_to_this_snapshot": monotone,
                "euclidean_budget_sum": math_fsum(euclidean), "kl_budget_sum": math_fsum(kl),
            })
    metadata = {
        "raw_records": len(records), "valid_snapshots": len(states),
        "raw_sha256": inputs[0]["sha256"], "all_snapshots_feasible": all(row["snapshot_feasible"] for row in rows),
        "monotone_projection_feasible": bool(monotone),
        "minimum_pool_closure_relative": float(min(state["pool_closure_relative"] for state in states)),
        "maximum_pool_closure_relative": float(max(state["pool_closure_relative"] for state in states)),
        "maximum_euclidean_budget_error": float(max(abs(row["euclidean_budget_sum"] - row["pool_total"]) for row in rows)),
        "maximum_kl_budget_error": float(max(abs(row["kl_budget_sum"] - row["pool_total"]) for row in rows)),
    }
    return pd.DataFrame(rows), metadata


def math_fsum(values):
    import math
    return math.fsum(values)


def run_advanced_upgrade(repository_root, output_dir, bootstrap):
    output_dir = Path(output_dir)
    data_root = Path(repository_root) / "02_Analysis_Project"
    panel, sample_summary = build_causal_upgrade_panel(
        data_root / "data/races_raw.csv", data_root / "data/runners_raw.csv",
    )
    panel = prepare(panel)
    rolling = run_rolling_upgrade(panel)
    rolling["metrics"].to_csv(output_dir / "advanced_rolling_metrics.csv", index=False)
    rolling["tests"].to_csv(output_dir / "incremental_information_tests.csv", index=False)
    rolling["diagnostics"].to_csv(output_dir / "isotropic_vs_market_prior_ridge.csv", index=False)
    rolling["fundamental_trials"].to_csv(output_dir / "fundamental_ridge_oof_trials.csv", index=False)
    rolling["market_offset_trials"].to_csv(output_dir / "market_offset_ridge_oof_trials.csv", index=False)
    pd.DataFrame([
        {key: value for key, value in parameters.items() if not isinstance(value, dict)}
        for parameters in rolling["parameters"]
    ]).to_csv(output_dir / "rolling_fitted_parameters.csv", index=False)
    diagnostics, signs = collinearity_and_signs(panel)
    diagnostics.to_csv(output_dir / "collinearity_diagnostics.csv", index=False)
    signs.to_csv(output_dir / "coefficient_sign_checks.csv", index=False)
    dead_heats = dead_heat_diagnostics(panel, sample_summary)
    pd.DataFrame([dead_heats]).to_csv(output_dir / "dead_heat_likelihood.csv", index=False)
    warmup_sensitivity(rolling["predictions"]).to_csv(output_dir / "warmup_sensitivity.csv", index=False)
    frozen_predictions = pd.read_csv(data_root / "results/test_predictions.csv")
    frozen_metrics = pd.read_csv(data_root / "results/model_metrics.csv")
    lightgbm_comparison = run_softmax_lightgbm(panel, frozen_predictions, frozen_metrics)
    lightgbm_comparison.to_csv(output_dir / "lgbm_softmax_offset_comparison.csv", index=False)
    betting_market, market_standard_errors = uncertainty_aware_betting(
        rolling["final"], rolling["holdout"], bootstrap, "Market-Offset Ridge",
    )
    betting_fundamental, fundamental_standard_errors = uncertainty_aware_betting(
        rolling["final"], rolling["holdout"], bootstrap, "Fundamental Logit",
    )
    betting = pd.concat([betting_market, betting_fundamental], ignore_index=True)
    standard_errors = np.r_[market_standard_errors, fundamental_standard_errors]
    betting.to_csv(output_dir / "uncertainty_aware_betting.csv", index=False)
    race5, race5_metadata = race5_polytope(repository_root)
    race5.to_csv(output_dir / "race5_polytope_microstructure.csv", index=False)
    summary = {
        "sample": dead_heats, "rolling_parameters": rolling["parameters"],
        "lightgbm": {"offset_market_tau": float(lightgbm_comparison["market_tau"].dropna().iloc[0]),
                     "baseline_test_minus_market": float(lightgbm_comparison["test_baseline_minus_market"].iloc[0])},
        "uncertainty": {"holdout_meetings": 88, "max_standard_error": float(np.max(standard_errors)),
                        "min_standard_error": float(np.min(standard_errors)), "bootstrap_replicates": bootstrap},
        "race5_polytope": race5_metadata,
        "runner_level_prediction_csv_written": False,
    }
    (output_dir / "advanced_upgrade_details.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
