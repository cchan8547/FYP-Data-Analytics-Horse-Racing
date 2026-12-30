"""Strictly prior-only feature construction from the frozen raw source tables."""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

NONFINISH_CODES = ("PU", "UR", "FE", "DNF", "DISQ")

CAUSAL_FEATURES = [
    "actual_weight_rel", "horse_weight_rel", "draw_p1", "draw_p2",
    "horse_starts_log", "horse_win_rate_causal", "horse_place_rate", "horse_mean_finish",
    "horse_last_finish", "horse_last3_finish", "horse_last3_win_causal", "horse_days_log",
    "horse_first_start", "horse_dist_starts_log", "horse_dist_specialist_delta",
    "horse_dist_place_excess", "horse_dist_finish_excess", "horse_course_starts_log",
    "horse_course_specialist_delta", "horse_course_place_excess", "horse_course_finish_excess",
    "jockey_starts_log", "jockey_win_rate_causal", "jockey_place_excess",
    "trainer_starts_log", "trainer_win_rate_causal", "trainer_place_excess",
    "actual_weight_change", "horse_weight_change", "distance_change_km", "class_change",
    "draw_p1_x_sprint", "draw_p1_x_hv", "draw_p1_x_awt",
    "time_residual_trend_90_minus_270", "time_residual_ewma270",
    "lbw_residual_trend_90_minus_270", "lbw_residual_ewma270",
    "early_pace_trend_90_minus_270", "early_pace_propensity",
    "late_kick_trend_90_minus_270", "late_kick_gain",
    "prior_pu_ewma270", "prior_ur_ewma270", "prior_fe_ewma270",
    "prior_dnf_ewma270", "prior_disq_ewma270", "early_pace_x_rival_congestion",
    "draw_p1_x_narrow_rail", "actual_weight_rel_x_distance_km", "wet_going_history_interaction",
]


def parse_lbw(value, placing=None) -> float:
    """Parse lengths behind the winner, including mixed fractions and abbreviations."""
    placing_text = "" if placing is None else str(placing).strip().upper()
    if placing_text.startswith("1"):
        return 0.0
    text = "" if value is None else str(value).strip().upper()
    if text in {"", "-", "--", "---", "—", "–", "NAN"}:
        return 0.0
    code = re.sub(r"\s+", " ", text)
    if code in {"NOSE", "N"}:
        return 0.05
    if code in {"SH", "SHORT HEAD", "S/H"}:
        return 0.1
    if code in {"HD", "HEAD", "H"}:
        return 0.2
    if code in {"NK", "NECK", "N/K"}:
        return 0.3
    if code in NONFINISH_CODES:
        return 25.0
    try:
        if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", text):
            return min(25.0, max(0.0, float(text)))
        match = re.fullmatch(r"(?:(\d+)[-\s]+)?(\d+)/(\d+)", text)
        if match:
            whole = int(match.group(1) or 0)
            return min(25.0, whole + int(match.group(2)) / int(match.group(3)))
    except (ValueError, ZeroDivisionError):
        pass
    return float("nan")


def parse_running_position(value, field_size):
    """Return first-call front propensity and penultimate-to-final normalized gain."""
    if field_size is None or int(field_size) <= 1:
        return (float("nan"), float("nan"))
    positions = [int(item) for item in re.findall(r"\d+", "" if value is None else str(value))]
    if len(positions) < 2:
        return (float("nan"), float("nan"))
    denominator = max(1, int(field_size) - 1)
    normalized = [(position - 1) / denominator for position in positions]
    early = float(np.clip(normalized[0], 0.0, 1.0))
    late = float(np.clip(normalized[-2] - normalized[-1], -1.0, 1.0))
    return early, late


def _history_stats(df, keys, prefix):
    columns = keys + ["race_id", "race_order", "won", "top3", "finish_pct"]
    temp = df[columns].copy()
    temp["mounts"] = 1
    aggregate = temp.groupby(keys + ["race_id"], as_index=False, sort=False).agg(
        race_order=("race_order", "first"), mounts=("mounts", "sum"), wins=("won", "sum"),
        places=("top3", "sum"), finish_sum=("finish_pct", "sum"),
    ).sort_values(keys + ["race_order"])
    grouped = aggregate.groupby(keys, sort=False)
    for target in ["mounts", "wins", "places", "finish_sum"]:
        aggregate[prefix + "_prior_" + target] = (
            grouped[target].cumsum() - aggregate[target]
        )
    keep = keys + ["race_id"] + [prefix + "_prior_" + target for target in
                                  ["mounts", "wins", "places", "finish_sum"]]
    return df.merge(aggregate[keep], on=keys + ["race_id"], how="left", sort=False)


def causal_ewma(df, values, half_life, condition=None, neutral=0.0):
    """Compute horse ratings at each start from earlier observations only."""
    values = np.asarray(values, dtype=float)
    condition = np.ones(len(df), dtype=bool) if condition is None else np.asarray(condition, dtype=bool)
    dates = df["date"].to_numpy(dtype="datetime64[ns]")
    ratings = np.full(len(df), float(neutral), dtype=float)
    counts = np.zeros(len(df), dtype=int)
    for _, positional in df.groupby("horse_id", sort=False).indices.items():
        indices = np.asarray(positional, dtype=int)
        indices = indices[np.lexsort((df["race_order"].to_numpy()[indices], dates[indices]))]
        weighted_sum, weight, observed, previous_date = 0.0, 0.0, 0, None
        for index in indices:
            current_date = dates[index]
            if previous_date is not None:
                elapsed = max(0.0, float((current_date - previous_date) / np.timedelta64(1, "D")))
                decay = math.exp(-math.log(2.0) * elapsed / float(half_life))
                weighted_sum *= decay
                weight *= decay
            ratings[index] = weighted_sum / weight if weight > 1e-14 else neutral
            counts[index] = observed
            if condition[index] and np.isfinite(values[index]):
                weighted_sum += values[index]
                weight += 1.0
                observed += 1
            previous_date = current_date
    return ratings, counts


def build_causal_upgrade_panel(races_path, runners_path):
    from analyze import LOGIT_FEATURES, add_entity_history

    races = pd.read_csv(races_path, parse_dates=["date"])
    runners = pd.read_csv(runners_path, parse_dates=["date"])
    metadata = races[["race_id", "class_text", "class_name", "distance_m", "rating_band",
                      "going", "course_config", "purse"]]
    df = runners.merge(metadata, on="race_id", how="left", validate="many_to_one")
    nonstarter_codes = {"WV", "WV-A", "WX", "WX-A", "WXNR"}
    nonstarter = df["placing_raw"].astype(str).str.upper().isin(nonstarter_codes)
    df = df.loc[~nonstarter].copy()
    df = df.sort_values(["date", "race_no", "course", "horse_no"]).reset_index(drop=True)
    unique_races = df[["race_id", "date", "course", "race_no"]].drop_duplicates().sort_values(
        ["date", "race_no", "course"]
    ).reset_index(drop=True)
    unique_races["race_order"] = np.arange(len(unique_races))
    df = df.merge(unique_races[["race_id", "race_order"]], on="race_id", how="left")
    df["field_size"] = df.groupby("race_id")["horse_no"].transform("size")
    df["placing_num"] = pd.to_numeric(
        df["placing_raw"].astype(str).str.extract(r"^(\d+)")[0], errors="coerce"
    )
    df["finish_pct"] = (df["placing_num"] / df["field_size"]).fillna(1.0).clip(0, 1)
    df["top3"] = (df["placing_num"] <= 3).astype(int)
    df["won"] = (df["placing_num"] == 1).astype(int)
    df["distance_m"] = pd.to_numeric(df["distance_m"], errors="coerce")
    df["surface"] = np.where(
        df["course_config"].fillna("").str.contains("ALL WEATHER", case=False), "AWT", "TURF"
    )
    df["going"] = df["going"].fillna("UNKNOWN").replace("", "UNKNOWN")
    df["class_name"] = df["class_name"].fillna("UNKNOWN").replace("", "UNKNOWN")
    class_map = {"GRIFFIN": 0, "CLASS 5": 1, "CLASS 4": 2, "CLASS 3": 3,
                 "CLASS 2": 4, "CLASS 1": 5, "GROUP 3": 6, "GROUP 2": 7, "GROUP 1": 8}
    df["class_score"] = df["class_name"].str.upper().map(class_map).fillna(3.0)
    df["raw_implied"] = 1 / df["win_odds"].where(df["win_odds"] >= 1)
    df["overround"] = df.groupby("race_id")["raw_implied"].transform("sum")
    df["market_prob"] = df["raw_implied"] / df["overround"]
    df["log_market_prob"] = np.log(df["market_prob"].clip(lower=1e-8))
    df["market_rank"] = df.groupby("race_id")["win_odds"].rank(method="min", ascending=True)
    df["log_win_odds"] = np.log(df["win_odds"].where(df["win_odds"] > 0))

    for keys, prefix, parameters in [
        (["horse_id"], "horse", (24, 24, 16)),
        (["horse_id", "distance_m"], "horse_dist", (12, 12, 8)),
        (["horse_id", "course"], "horse_course", (12, 12, 8)),
        (["jockey"], "jockey", (60, 60, 40)),
        (["trainer"], "trainer", (80, 80, 50)),
    ]:
        df = add_entity_history(df, keys, prefix, *parameters)

    race_expectation = df[["race_id", "race_order", "field_size"]].drop_duplicates("race_id").sort_values(
        "race_order"
    ).copy()
    race_expectation["expected"] = 1.0 / race_expectation["field_size"]
    cumulative = race_expectation["expected"].cumsum() - race_expectation["expected"]
    counts = np.arange(len(race_expectation))
    race_expectation["causal_expected_win_rate"] = np.where(
        counts > 0, cumulative / np.maximum(counts, 1), 1 / 12,
    )
    df = df.merge(race_expectation[["race_id", "causal_expected_win_rate"]], on="race_id", how="left")

    for keys, prefix in [(["horse_id"], "career"), (["horse_id", "distance_m"], "dist_rate"),
                         (["horse_id", "course"], "course_rate"), (["jockey"], "jockey_rate"),
                         (["trainer"], "trainer_rate")]:
        df = _history_stats(df, keys, prefix)
    df = df.copy()
    prior_expectation = df["causal_expected_win_rate"]
    df["horse_win_rate_causal"] = (
        df["career_prior_wins"] + 24 * prior_expectation
    ) / (df["career_prior_mounts"] + 24)
    df["jockey_win_rate_causal"] = (
        df["jockey_rate_prior_wins"] + 60 * prior_expectation
    ) / (df["jockey_rate_prior_mounts"] + 60)
    df["trainer_win_rate_causal"] = (
        df["trainer_rate_prior_wins"] + 80 * prior_expectation
    ) / (df["trainer_rate_prior_mounts"] + 80)
    for prefix, source in [("horse_dist", "dist_rate"), ("horse_course", "course_rate")]:
        contextual = (df[source + "_prior_wins"] + 12 * df["horse_win_rate_causal"]) / (
            df[source + "_prior_mounts"] + 12
        )
        df[prefix + "_specialist_delta"] = contextual - df["horse_win_rate_causal"]
    for prefix in ["horse_dist", "horse_course", "jockey", "trainer"]:
        df[prefix + "_place_excess"] = df[prefix + "_place_rate"] - df["horse_place_rate"]
    for prefix in ["horse_dist", "horse_course"]:
        df[prefix + "_finish_excess"] = df[prefix + "_mean_finish"] - df["horse_mean_finish"]

    horse = df.groupby("horse_id", sort=False)
    df["horse_previous_date"] = horse["date"].shift()
    df["horse_days_since"] = (df["date"] - df["horse_previous_date"]).dt.days.fillna(365).clip(0, 365)
    df["horse_last_finish"] = horse["finish_pct"].shift().fillna(0.5)
    df["horse_last3_finish"] = horse["finish_pct"].transform(
        lambda series: series.shift().rolling(3, min_periods=1).mean()
    ).fillna(0.5)
    df["horse_last3_win"] = horse["won"].transform(
        lambda series: series.shift().rolling(3, min_periods=1).mean()
    ).fillna(1 / 12)
    df["horse_last3_win_causal"] = horse["won"].transform(
        lambda series: series.shift().rolling(3, min_periods=1).mean()
    ).fillna(df["causal_expected_win_rate"])
    for column in ["actual_weight_lbs", "horse_weight_lbs", "distance_m", "class_score"]:
        df["previous_" + column] = horse[column].shift()
    df["actual_weight_change"] = (df["actual_weight_lbs"] - df["previous_actual_weight_lbs"]).fillna(0)
    df["horse_weight_change"] = (df["horse_weight_lbs"] - df["previous_horse_weight_lbs"]).fillna(0)
    df["distance_change_km"] = ((df["distance_m"] - df["previous_distance_m"]) / 1000).fillna(0)
    df["class_change"] = (df["class_score"] - df["previous_class_score"]).fillna(0)
    df["actual_weight_rel"] = df["actual_weight_lbs"] - df.groupby("race_id")["actual_weight_lbs"].transform("mean")
    df["horse_weight_rel"] = df["horse_weight_lbs"] - df.groupby("race_id")["horse_weight_lbs"].transform("mean")
    df["draw_ratio"] = (df["draw"] - 1) / (df["field_size"] - 1).clip(lower=1)
    df["draw_ratio_sq"] = df["draw_ratio"] ** 2
    df["draw_p1"] = df["draw_ratio"] - 0.5
    df["draw_p2"] = (df["draw_ratio"] - 0.5) ** 2 - 1 / 12
    df["distance_km"] = df["distance_m"] / 1000
    df["course_hv"] = (df["course"] == "HV").astype(int)
    df["surface_awt"] = (df["surface"] == "AWT").astype(int)
    df["draw_x_sprint"] = df["draw_ratio"] * (df["distance_m"] <= 1200).astype(int)
    df["draw_x_hv"] = df["draw_ratio"] * df["course_hv"]
    df["draw_x_awt"] = df["draw_ratio"] * df["surface_awt"]
    df["draw_p1_x_sprint"] = df["draw_p1"] * (df["distance_m"] <= 1200).astype(int)
    df["draw_p1_x_hv"] = df["draw_p1"] * df["course_hv"]
    df["draw_p1_x_awt"] = df["draw_p1"] * df["surface_awt"]
    df = df.copy()
    for column in ["horse_starts", "horse_dist_starts", "horse_course_starts", "jockey_starts", "trainer_starts"]:
        df[column + "_log"] = np.log1p(df[column].fillna(0))
    df["horse_first_start"] = (df["horse_starts"].fillna(0) == 0).astype(int)
    df["horse_days_log"] = np.log1p(df["horse_days_since"])

    df["lbw_parsed"] = [parse_lbw(value, placing) for value, placing in
                        zip(df["lbw"], df["placing_raw"])]
    df["finish_seconds"] = pd.to_numeric(df["finish_seconds"], errors="coerce")
    for column in ["finish_seconds", "lbw_parsed"]:
        mean = df.groupby("race_id")[column].transform("mean")
        scale = df.groupby("race_id")[column].transform(lambda values: values.std(ddof=0))
        df[column.replace("_seconds", "").replace("_parsed", "") + "_race_z"] = (
            (df[column] - mean) / scale.replace(0, np.nan)
        )
    pace = [parse_running_position(value, size) for value, size in
            zip(df["running_position"], df["field_size"])]
    df["early_pace_raw"] = [item[0] for item in pace]
    df["late_kick_raw"] = [item[1] for item in pace]
    for source, output in [("finish_race_z", "time_residual"), ("lbw_race_z", "lbw_residual"),
                           ("early_pace_raw", "early_pace"), ("late_kick_raw", "late_kick")]:
        for half_life in [90, 270]:
            rating, count = causal_ewma(df, df[source], half_life)
            df[f"{output}_ewma{half_life}"] = rating
            if half_life == 270:
                df[f"{output}_prior_starts"] = count
    for output in ["time_residual", "lbw_residual", "early_pace", "late_kick"]:
        df[f"{output}_trend_90_minus_270"] = (
            df[f"{output}_ewma90"] - df[f"{output}_ewma270"]
        )
    df = df.copy()
    placing_upper = df["placing_raw"].astype(str).str.upper().str.strip()
    for code in NONFINISH_CODES:
        rating, _ = causal_ewma(df, (placing_upper == code).astype(float), 270)
        df[f"prior_{code.lower()}_ewma270"] = rating
    df["early_pace_propensity"] = np.where(
        df["early_pace_prior_starts"] > 0, df["early_pace_ewma270"], 0.5
    )
    df["late_kick_gain"] = df["late_kick_ewma270"]
    front = (df["early_pace_propensity"] < 0.25).astype(int)
    front_total = front.groupby(df["race_id"]).transform("sum")
    df["rival_front_runner_congestion"] = front_total - front
    df["early_pace_x_rival_congestion"] = df["early_pace_propensity"] * df["rival_front_runner_congestion"]
    narrow = df["course_config"].fillna("").str.upper().str.contains(r"TURF\s*-\s*\"?C(?:\+3)?\"?\s*(?:COURSE)?$", regex=True)
    df["draw_p1_x_narrow_rail"] = df["draw_p1"] * narrow.astype(int)
    df["actual_weight_rel_x_distance_km"] = df["actual_weight_rel"] * (df["distance_km"] - 1.4)
    wet = df["going"].str.upper().str.contains("WET|SOFT|YIELDING", regex=True).astype(int)
    wet_finish, wet_count = causal_ewma(df, df["finish_pct"], 270, condition=wet, neutral=0.5)
    df["prior_wet_starts"] = wet_count
    df["wet_going_history_interaction"] = wet * (wet_count > 0) * (0.5 - wet_finish)

    quality = df.groupby("race_id").agg(
        winners=("won", "sum"), field=("horse_no", "size"),
        odds_ok=("win_odds", lambda values: bool((values.notna() & (values >= 1)).all())),
        draw_ok=("draw", lambda values: bool(values.notna().all())),
        weight_ok=("actual_weight_lbs", lambda values: bool(values.notna().all())),
        distance_ok=("distance_m", lambda values: bool(values.notna().all())),
        winner_dividend=("win_dividend_hkd10", lambda values: float(values[df.loc[values.index, "won"] == 1].sum())),
    )
    quality["valid"] = ((quality["winners"] >= 1) & quality["field"].between(4, 14) &
                        quality["odds_ok"] & quality["draw_ok"] & quality["weight_ok"] &
                        quality["distance_ok"] & (quality["winner_dividend"] > 0))
    valid_ids = set(quality.index[quality["valid"]])
    panel = df[df["race_id"].isin(valid_ids)].copy().sort_values(
        ["race_order", "horse_no"]
    ).reset_index(drop=True)
    missing = set(LOGIT_FEATURES + CAUSAL_FEATURES) - set(panel.columns)
    if missing:
        raise ValueError(f"Missing upgraded feature columns: {sorted(missing)}")
    summary = {
        "starter_races": int(panel["race_id"].nunique()),
        "dead_heat_races": int((quality.loc[quality["valid"], "winners"] > 1).sum()),
        "matched_single_winner_races": int((quality.loc[quality["valid"], "winners"] == 1).sum()),
        "runners": int(len(panel)),
        "lbw_missing_rate": float(panel["lbw_parsed"].isna().mean()),
        "finish_seconds_missing_rate": float(panel["finish_seconds"].isna().mean()),
        "running_position_missing_rate": float(panel["early_pace_raw"].isna().mean()),
    }
    return panel, summary
