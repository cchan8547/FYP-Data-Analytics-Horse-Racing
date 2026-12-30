"""Grouped softmax likelihoods, robust inference, and parameter uncertainty."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp
from scipy.stats import chi2, norm, t as student_t

SEED = 20261119
EXTENDED_RIDGE_GRID = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0)
FUNDAMENTAL_RIDGE_GRID = EXTENDED_RIDGE_GRID[:8]


def race_layout(race_ids) -> tuple[np.ndarray, np.ndarray]:
    ids = np.asarray(race_ids)
    if len(ids) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    boundaries = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    sizes = np.diff(boundaries)
    if len(np.unique(ids)) != len(sizes):
        raise ValueError("Runners from each race must form one contiguous block.")
    return sizes, boundaries[:-1].copy()


def fractional_targets(frame: pd.DataFrame) -> np.ndarray:
    won = frame["won"].to_numpy(dtype=float)
    sizes, starts = race_layout(frame["race_id"])
    totals = np.add.reduceat(won, starts)
    if (totals <= 0).any():
        raise ValueError("Every race needs at least one winner.")
    return won / np.repeat(totals, sizes)


def grouped_softmax(scores, sizes, starts) -> np.ndarray:
    values = np.asarray(scores, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Softmax scores must be finite.")
    maxima = np.maximum.reduceat(values, starts)
    exponentials = np.exp(values - np.repeat(maxima, sizes))
    return exponentials / np.repeat(np.add.reduceat(exponentials, starts), sizes)


def race_log_loss(probs, targets, sizes, starts) -> float:
    probabilities = np.clip(np.asarray(probs, dtype=float), 1e-15, 1.0)
    return float(-np.sum(np.asarray(targets) * np.log(probabilities)) / len(sizes))


def race_log_loss_vector(probs, targets, sizes, starts) -> np.ndarray:
    probabilities = np.clip(np.asarray(probs, dtype=float), 1e-15, 1.0)
    runner_losses = -np.asarray(targets) * np.log(probabilities)
    return np.add.reduceat(runner_losses, starts)


def conditional_logit_objective(
    coefficients, X, targets, sizes, starts, penalty_vector,
) -> tuple[float, np.ndarray]:
    scores = X @ coefficients
    probabilities = grouped_softmax(scores, sizes, starts)
    races = len(sizes)
    loss = race_log_loss(probabilities, targets, sizes, starts)
    loss += 0.5 * float(np.dot(penalty_vector, coefficients ** 2))
    gradient = X.T @ (probabilities - targets) / races + penalty_vector * coefficients
    return float(loss), gradient


@dataclass
class FittedRaceLogit:
    coefficients: np.ndarray
    penalty_vector: np.ndarray
    sizes: np.ndarray
    starts: np.ndarray
    targets: np.ndarray
    X: np.ndarray
    probabilities: np.ndarray
    result: object

    def predict(self, X, race_ids) -> np.ndarray:
        sizes, starts = race_layout(race_ids)
        return grouped_softmax(np.asarray(X) @ self.coefficients, sizes, starts)

    def fisher_hessian(self) -> np.ndarray:
        return fisher_hessian(
            self.X, self.probabilities, self.sizes, self.starts,
            self.penalty_vector * len(self.sizes),
        )


def fit_race_logit(
    X, race_ids, targets, penalty=0.0, unpenalized: tuple[int, ...] = (),
    initial=None, bounds=None, maxiter=700,
) -> FittedRaceLogit:
    design = np.asarray(X, dtype=float)
    y = np.asarray(targets, dtype=float)
    sizes, starts = race_layout(race_ids)
    if design.ndim != 2 or len(design) != len(y):
        raise ValueError("Design and target dimensions are not aligned.")
    penalties = np.full(design.shape[1], float(penalty), dtype=float)
    penalties[list(unpenalized)] = 0.0
    if initial is None:
        initial = np.zeros(design.shape[1])
    result = minimize(
        conditional_logit_objective, np.asarray(initial, dtype=float),
        args=(design, y, sizes, starts, penalties), jac=True, method="L-BFGS-B",
        bounds=bounds, options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 2e-8, "maxls": 50},
    )
    if not result.success:
        raise RuntimeError(f"Conditional-logit optimization failed: {result.message}")
    probabilities = grouped_softmax(design @ result.x, sizes, starts)
    return FittedRaceLogit(
        result.x, penalties, sizes, starts, y, design, probabilities, result,
    )


def fisher_hessian(X, probabilities, sizes, starts, ridge_diagonal=None) -> np.ndarray:
    design = np.asarray(X, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    information = np.zeros((design.shape[1], design.shape[1]), dtype=float)
    for start, size in zip(starts, sizes):
        block = slice(start, start + size)
        X_r = design[block]
        p_r = p[block]
        weighted = X_r * p_r[:, None]
        information += X_r.T @ weighted - np.outer(p_r @ X_r, p_r @ X_r)
    if ridge_diagonal is not None:
        information += np.diag(np.asarray(ridge_diagonal, dtype=float))
    return information


def delta_method_standard_errors(model: FittedRaceLogit, X, race_ids) -> np.ndarray:
    design = np.asarray(X, dtype=float)
    sizes, starts = race_layout(race_ids)
    probabilities = model.predict(design, race_ids)
    inverse_information = np.linalg.pinv(model.fisher_hessian(), rcond=1e-12)
    standard_errors = np.empty(len(design), dtype=float)
    for start, size in zip(starts, sizes):
        block = slice(start, start + size)
        X_r, p_r = design[block], probabilities[block]
        centre = p_r @ X_r
        gradients = p_r[:, None] * (X_r - centre)
        variances = np.einsum("ij,jk,ik->i", gradients, inverse_information, gradients)
        standard_errors[block] = np.sqrt(np.maximum(variances, 0.0))
    return standard_errors


class MedianStandardizer:
    def fit(self, frame: pd.DataFrame, columns: list[str], whiten=False):
        self.columns = list(columns)
        self.whiten = bool(whiten)
        values = frame[self.columns].to_numpy(dtype=float)
        self.medians = np.nanmedian(values, axis=0)
        self.medians[~np.isfinite(self.medians)] = 0.0
        imputed = np.where(np.isfinite(values), values, self.medians)
        self.means = imputed.mean(axis=0)
        self.scales = imputed.std(axis=0)
        self.scales[self.scales < 1e-10] = 1.0
        self.whitener = None
        if self.whiten:
            standardized = (imputed - self.means) / self.scales
            _, singular_values, vt = np.linalg.svd(standardized / np.sqrt(len(standardized)), full_matrices=False)
            inverse_values = 1.0 / np.maximum(singular_values, 1e-10)
            self.whitener = (vt.T * inverse_values) @ vt
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        values = frame[self.columns].to_numpy(dtype=float)
        values = np.where(np.isfinite(values), values, self.medians)
        standardized = (values - self.means) / self.scales
        return standardized @ self.whitener if self.whitener is not None else standardized

    def standardized_coefficients(self, coefficients) -> np.ndarray:
        coefficients = np.asarray(coefficients, dtype=float)
        return self.whitener @ coefficients if self.whitener is not None else coefficients


def fit_market_tau(race_ids, log_market, targets) -> float:
    sizes, starts = race_layout(race_ids)
    log_market = np.asarray(log_market, dtype=float)
    targets = np.asarray(targets, dtype=float)

    def objective(log_tau):
        probabilities = grouped_softmax(np.exp(log_tau) * log_market, sizes, starts)
        return race_log_loss(probabilities, targets, sizes, starts)

    result = minimize_scalar(objective, bounds=(-1.5, 1.5), method="bounded")
    return float(np.exp(result.x))


def fit_benter_pool(race_ids, log_market, log_fundamental, targets, nonnegative=False):
    design = np.column_stack([log_market, log_fundamental])
    bounds = [(None, None), (0.0, None)] if nonnegative else None
    return fit_race_logit(
        design, race_ids, targets, penalty=0.0, initial=np.array([1.0, 0.0]), bounds=bounds,
    )


def expanding_blocks(frame: pd.DataFrame, blocks=4, initial_fraction=0.4):
    races = frame[["race_id", "race_order"]].drop_duplicates().sort_values("race_order")
    count = len(races)
    if count < blocks + 2:
        raise ValueError("Not enough races for expanding validation blocks.")
    initial = max(1, int(np.floor(count * initial_fraction)))
    boundaries = np.linspace(initial, count, blocks + 1).astype(int)
    result = []
    for block in range(blocks):
        train_ids = set(races["race_id"].iloc[:boundaries[block]])
        validation_ids = set(races["race_id"].iloc[boundaries[block]:boundaries[block + 1]])
        train = frame[frame["race_id"].isin(train_ids)]
        validation = frame[frame["race_id"].isin(validation_ids)]
        if train.empty or validation.empty:
            continue
        result.append((train, validation))
    return result


def fit_fundamental_oof(frame, features, penalties=FUNDAMENTAL_RIDGE_GRID, blocks=4):
    frame = frame.reset_index(drop=True)
    predictions = {float(penalty): np.full(len(frame), np.nan) for penalty in penalties}
    trial_rows = []
    for block, (train, validation) in enumerate(expanding_blocks(frame, blocks=blocks), start=1):
        scaler = MedianStandardizer().fit(train, features, whiten=False)
        X_train = scaler.transform(train)
        X_validation = scaler.transform(validation)
        y_train = fractional_targets(train)
        y_validation = fractional_targets(validation)
        sizes, starts = race_layout(validation["race_id"])
        for penalty in penalties:
            model = fit_race_logit(X_train, train["race_id"], y_train, penalty=float(penalty))
            p_validation = model.predict(X_validation, validation["race_id"])
            predictions[float(penalty)][validation.index.to_numpy()] = p_validation
            trial_rows.append({
                "block": block, "penalty": float(penalty),
                "validation_log_loss": race_log_loss(p_validation, y_validation, sizes, starts),
                "train_races": int(train["race_id"].nunique()),
                "validation_races": int(validation["race_id"].nunique()),
            })
    oof_mask = np.isfinite(predictions[float(penalties[0])])
    scores = {}
    for penalty, values in predictions.items():
        subset = frame.loc[oof_mask]
        sizes, starts = race_layout(subset["race_id"])
        scores[penalty] = race_log_loss(
            values[oof_mask], fractional_targets(subset), sizes, starts,
        )
    selected = min(scores, key=lambda value: (scores[value], value))
    return {
        "penalty": float(selected), "predictions": predictions[selected],
        "oof_mask": oof_mask, "scores": scores, "trials": trial_rows,
    }


def _meeting_codes(frame: pd.DataFrame):
    race_meetings = frame.groupby("race_id", sort=False)["date"].first()
    meetings = np.array(sorted(race_meetings.unique()))
    mapping = {meeting: index for index, meeting in enumerate(meetings)}
    runner_codes = frame["race_id"].map(race_meetings.map(mapping)).to_numpy(dtype=int)
    return runner_codes, len(meetings)


def incremental_information_tests(
    frame, log_market, log_fundamental, label,
    oos_candidate_probabilities, oos_market_probabilities,
) -> dict:
    y = fractional_targets(frame)
    race_ids = frame["race_id"].to_numpy()
    sizes, starts = race_layout(race_ids)
    null = fit_race_logit(
        np.asarray(log_market, dtype=float).reshape(-1, 1), race_ids, y,
        penalty=0.0, initial=np.array([1.0]),
    )
    alternative = fit_benter_pool(race_ids, log_market, log_fundamental, y)
    constrained = fit_benter_pool(race_ids, log_market, log_fundamental, y, nonnegative=True)
    ll_null = -race_log_loss(null.probabilities, y, sizes, starts) * len(sizes)
    ll_alternative = -race_log_loss(alternative.probabilities, y, sizes, starts) * len(sizes)
    statistic = float(max(0.0, 2.0 * (ll_alternative - ll_null)))
    boundary_statistic = float(max(0.0, 2.0 * (
        -race_log_loss(constrained.probabilities, y, sizes, starts) * len(sizes) - ll_null
    )))

    log_market = np.asarray(log_market, dtype=float)
    log_fundamental = np.asarray(log_fundamental, dtype=float)
    design = np.column_stack([log_market, log_fundamental])
    p0 = null.probabilities
    residual = y - p0
    scores = design * residual[:, None]
    information = fisher_hessian(design, p0, sizes, starts)
    meeting_codes, meeting_count = _meeting_codes(frame)
    cluster_scores = np.column_stack([
        np.bincount(meeting_codes, weights=scores[:, column], minlength=meeting_count)
        for column in range(2)
    ])
    ratio = information[0, 1] / information[0, 0]
    efficient_clusters = cluster_scores[:, 1] - ratio * cluster_scores[:, 0]
    score_variance = float(np.dot(efficient_clusters, efficient_clusters))
    score = float(scores[:, 1].sum())
    rao = score ** 2 / score_variance if score_variance > 0 else 0.0

    candidate = np.asarray(oos_candidate_probabilities, dtype=float)
    market = np.asarray(oos_market_probabilities, dtype=float)
    if len(candidate) != len(frame) or len(market) != len(frame):
        raise ValueError("Out-of-sample probability vectors must align with the evaluation frame.")
    if not np.isfinite(candidate).all() or not np.isfinite(market).all():
        raise ValueError("Out-of-sample probability vectors must be finite.")
    loss_difference = race_log_loss_vector(candidate, y, sizes, starts) - race_log_loss_vector(
        market, y, sizes, starts,
    )
    race_frame = frame[["race_id", "date"]].drop_duplicates("race_id").reset_index(drop=True)
    meeting_lookup = {meeting: index for index, meeting in enumerate(sorted(frame["date"].unique()))}
    race_meeting = race_frame["date"].map(meeting_lookup).to_numpy(dtype=int)
    sums = np.bincount(race_meeting, weights=loss_difference, minlength=meeting_count)
    counts = np.bincount(race_meeting, minlength=meeting_count).astype(float)
    mean_difference = float(loss_difference.mean())
    influences = sums - mean_difference * counts
    standard_error = float(np.sqrt(np.dot(influences, influences) * meeting_count /
                                   max(1, meeting_count - 1)) / counts.sum())
    dm = mean_difference / standard_error if standard_error > 0 else 0.0
    return {
        "evaluation": label, "races": int(len(sizes)), "meetings": int(meeting_count),
        "tau_null": float(null.coefficients[0]),
        "tau_alternative": float(alternative.coefficients[0]),
        "alpha_unconstrained": float(alternative.coefficients[1]),
        "alpha_nonnegative": float(constrained.coefficients[1]),
        "log_likelihood_null": ll_null, "log_likelihood_alternative": ll_alternative,
        "wilks_lrt": statistic, "lrt_chi1_pvalue": float(chi2.sf(statistic, 1)),
        "wilks_boundary_lrt": boundary_statistic,
        "lrt_boundary_pvalue": float(0.5 * (boundary_statistic == 0.0) +
                                     0.5 * chi2.sf(boundary_statistic, 1)),
        "meeting_cluster_rao_score": float(rao),
        "rao_chi1_pvalue": float(chi2.sf(rao, 1)),
        "dm_candidate_model": "Market-Offset Ridge",
        "dm_market_model": "Calibrated Market",
        "dm_prediction_origin": "development-fitted out-of-sample",
        "dm_log_loss_difference": mean_difference, "dm_standard_error": standard_error,
        "dm_t_statistic": float(dm),
        "dm_pvalue": float(2 * student_t.sf(abs(dm), max(1, meeting_count - 1))),
    }


def race_softmax_gradient_hessian(raw_scores, init_score, targets, sizes, starts):
    """Return the exact gradient and diagonal Hessian for offset race softmax."""
    probabilities = grouped_softmax(np.asarray(raw_scores) + np.asarray(init_score), sizes, starts)
    gradient = probabilities - np.asarray(targets, dtype=float)
    hessian = probabilities * (1.0 - probabilities)
    return gradient, hessian


def design_diagnostics(X: np.ndarray) -> dict:
    values = np.asarray(X, dtype=float)
    centred = values - values.mean(axis=0)
    scales = centred.std(axis=0)
    scales[scales < 1e-12] = 1.0
    standardized = centred / scales
    singular_values = np.linalg.svd(standardized / np.sqrt(len(standardized)), compute_uv=False)
    correlation = np.corrcoef(standardized, rowvar=False)
    correlation = np.nan_to_num(correlation, nan=0.0)
    np.fill_diagonal(correlation, 1.0)
    off_diagonal = np.abs(correlation - np.eye(len(correlation)))
    inverse = np.linalg.pinv(correlation, rcond=1e-12)
    vif = np.diag(inverse)
    return {
        "features": int(values.shape[1]),
        "condition_number": float(singular_values[0] / max(singular_values[-1], 1e-15)),
        "smallest_singular_value": float(singular_values[-1]),
        "second_smallest_singular_value": float(singular_values[-2]),
        "max_pairwise_abs_correlation": float(off_diagonal.max()),
        "max_vif": float(vif.max()), "median_vif": float(np.median(vif)),
    }


def bca_interval(point, bootstrap, leave_one_out, alpha=0.05):
    samples = np.asarray(bootstrap, dtype=float)
    samples = samples[np.isfinite(samples)]
    if len(samples) < 10:
        return (float("nan"), float("nan"))
    proportion = np.clip(np.mean(samples < point), 1.0 / (2 * len(samples)),
                         1.0 - 1.0 / (2 * len(samples)))
    z0 = norm.ppf(proportion)
    jackknife = np.asarray(leave_one_out, dtype=float)
    jackknife = jackknife[np.isfinite(jackknife)]
    if len(jackknife) < 3:
        return tuple(np.quantile(samples, [alpha / 2, 1 - alpha / 2]))
    jack_mean = jackknife.mean()
    numerator = np.sum((jack_mean - jackknife) ** 3)
    denominator = 6.0 * np.sum((jack_mean - jackknife) ** 2) ** 1.5
    acceleration = numerator / denominator if denominator > 0 else 0.0
    adjusted = norm.cdf(z0 + (z0 + norm.ppf([alpha / 2, 1 - alpha / 2])) /
                        (1 - acceleration * (z0 + norm.ppf([alpha / 2, 1 - alpha / 2]))))
    adjusted = np.clip(adjusted, 0.0, 1.0)
    return tuple(float(value) for value in np.quantile(samples, adjusted))
