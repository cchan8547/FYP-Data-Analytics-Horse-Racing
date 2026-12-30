#!/usr/bin/env python3
"""Simplex-box identification for stakes reconstructed from truncated WIN odds."""
from __future__ import annotations

import math
from typing import Iterable, Sequence


def odds_tick(displayed_odds: float) -> float:
    """Return the displayed-odds increment used by the identification model."""
    value = float(displayed_odds)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Displayed odds must be finite and positive.")
    return 0.1 if value < 10.0 else 1.0


def stake_box(displayed_odds: Sequence[float], pool_total: float, payout_rate: float = 0.825):
    """Invert floor-truncated odds into coordinate-wise stake bounds."""
    total = float(pool_total)
    rate = float(payout_rate)
    if total <= 0 or not 0 < rate <= 1:
        raise ValueError("Pool total and payout rate must be positive.")
    lower, upper = [], []
    for displayed in displayed_odds:
        value = float(displayed)
        tick = odds_tick(value)
        upper.append(rate * total / value)
        lower.append(rate * total / (value + tick))
    return lower, upper


def simplex_box_intervals(
    displayed_odds: Sequence[float], pool_total: float, payout_rate: float = 0.825,
    tolerance: float = 1e-9,
):
    """Return exact coordinate ranges after intersecting boxes with the budget simplex."""
    lower, upper = stake_box(displayed_odds, pool_total, payout_rate)
    total = float(pool_total)
    sum_lower, sum_upper = math.fsum(lower), math.fsum(upper)
    scale = max(1.0, abs(total))
    feasible = sum_lower <= total + tolerance * scale and sum_upper >= total - tolerance * scale
    exact_lower, exact_upper = [], []
    for index, (low, high) in enumerate(zip(lower, upper)):
        other_upper = sum_upper - high
        other_lower = sum_lower - low
        exact_lower.append(max(low, total - other_upper))
        exact_upper.append(min(high, total - other_lower))
        if exact_lower[-1] > exact_upper[-1] + tolerance * scale:
            feasible = False
    return {
        "lower": exact_lower,
        "upper": exact_upper,
        "box_lower": lower,
        "box_upper": upper,
        "feasible": feasible,
        "closure_relative": sum_upper / total - 1.0,
    }


def _bisection_parameter(
    values: Sequence[float], lower: Sequence[float], upper: Sequence[float], total: float,
    transform, tolerance: float,
) -> float:
    def project(nu: float):
        return [min(high, max(low, transform(value, nu)))
                for value, low, high in zip(values, lower, upper)]

    left, right = -1.0, 1.0
    for _ in range(200):
        if math.fsum(project(left)) <= total:
            break
        left *= 2.0
    else:
        raise ValueError("Could not bracket the lower projection multiplier.")
    for _ in range(200):
        if math.fsum(project(right)) >= total:
            break
        right *= 2.0
    else:
        raise ValueError("Could not bracket the upper projection multiplier.")
    for _ in range(200):
        midpoint = (left + right) / 2.0
        if math.fsum(project(midpoint)) < total:
            left = midpoint
        else:
            right = midpoint
        if right - left <= tolerance:
            break
    return (left + right) / 2.0


def project_simplex_box(
    values: Sequence[float], lower: Sequence[float], upper: Sequence[float], total: float,
    method: str = "euclidean", tolerance: float = 1e-13,
):
    """Project positive initial stakes onto a feasible simplex-box polytope."""
    initial = [float(value) for value in values]
    low = [float(value) for value in lower]
    high = [float(value) for value in upper]
    target = float(total)
    if not (len(initial) == len(low) == len(high)) or not initial:
        raise ValueError("Projection vectors must be nonempty and equally sized.")
    if any(not math.isfinite(value) or value <= 0 for value in initial):
        raise ValueError("KL and quadratic starting stakes must be finite and positive.")
    if any(a > b + tolerance for a, b in zip(low, high)):
        raise ValueError("The polytope has an empty coordinate interval.")
    scale = max(1.0, abs(target))
    if math.fsum(low) > target + tolerance * scale or math.fsum(high) < target - tolerance * scale:
        raise ValueError("The simplex-box polytope is empty.")
    low = [min(target, max(0.0, value)) for value in low]
    high = [min(target, max(0.0, value)) for value in high]
    if method == "euclidean":
        nu = _bisection_parameter(initial, low, high, target, lambda x, v: x + v, tolerance)
        projected = [min(h, max(l, x + nu)) for x, l, h in zip(initial, low, high)]
    elif method == "kl":
        nu = _bisection_parameter(initial, low, high, target, lambda x, v: x * math.exp(v), tolerance)
        projected = [min(h, max(l, x * math.exp(nu))) for x, l, h in zip(initial, low, high)]
    else:
        raise ValueError("Projection method must be 'euclidean' or 'kl'.")
    residual = target - math.fsum(projected)
    if abs(residual) > tolerance * scale:
        raise ArithmeticError("Projection did not close the stake budget.")
    return projected


def monotone_projection_path(
    snapshots: Iterable[dict], method: str = "euclidean",
):
    """Project snapshots in time order while enforcing non-decreasing cumulative stakes."""
    previous = None
    rows = []
    all_feasible = True
    for snapshot in snapshots:
        intervals = simplex_box_intervals(
            snapshot["displayed_odds"], snapshot["pool_total"], snapshot.get("payout_rate", 0.825)
        )
        lower = intervals["lower"][:]
        if previous is not None:
            if len(previous) != len(lower):
                all_feasible = False
                raise ValueError("Runner sets must remain aligned for monotone reconstruction.")
            lower = [max(low, old) for low, old in zip(lower, previous)]
        feasible = intervals["feasible"] and math.fsum(lower) <= snapshot["pool_total"] + 1e-7
        all_feasible = all_feasible and feasible
        projected = None
        if feasible:
            try:
                projected = project_simplex_box(
                    snapshot["initial_stakes"],
                    lower, intervals["upper"], snapshot["pool_total"], method=method,
                )
            except ValueError:
                feasible = False
                all_feasible = False
        if projected is not None:
            previous = projected
        rows.append({**snapshot, **intervals, "monotone_feasible": feasible, "projection": projected})
    return all_feasible, rows
