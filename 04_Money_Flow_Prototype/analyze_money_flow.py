#!/usr/bin/env python3
"""Fixed-cutoff analysis of timestamped HKJC WIN market snapshots.

Raw observations are never modified. Outputs are market-implied estimates, not
 ticket-level transactions or evidence about individual bettors.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from hkjc_money_flow import (
    format_utc,
    normalize_record,
    parse_timestamp,
    runner_number,
    to_float,
)

DEFAULT_CUTOFF_MINUTES = (15, 10, 5, 1, 0)
CAVEAT = (
    "Market-implied stake allocations reconstructed from WIN odds and pool investment; "
    "not ticket-level transactions, bettor identities, bet counts, or evidence of 'smart money'."
)

RACE_CUTOFF_FIELDS = [
    "meeting_date", "venue", "race_no", "scheduled_start", "cutoff_minutes_to_off",
    "target_cutoff_utc", "selection_status", "record_id", "observed_at_utc",
    "observation_lag_seconds", "pool_id", "pool_status", "sell_status",
    "pool_investment", "odds_source_time_utc", "pool_source_time_utc",
    "source_gap_seconds", "runner_count", "sum_implied_stake",
    "pool_closure_error", "pool_closure_relative", "payout_rate", "quality_flags",
]

RUNNER_FIELDS = [
    "meeting_date", "venue", "race_no", "scheduled_start", "cutoff_minutes_to_off",
    "target_cutoff_utc", "record_id", "observed_at_utc", "pool_id", "runner_no",
    "raw_odds_value", "decimal_odds", "pool_investment", "implied_stake",
    "implied_stake_share", "previous_cutoff_minutes_to_off", "previous_record_id",
    "previous_observed_at_utc", "previous_decimal_odds", "previous_pool_investment",
    "previous_implied_stake", "previous_implied_stake_share", "interval_seconds",
    "pool_investment_change", "implied_stake_flow", "implied_stake_share_change",
    "implied_flow_per_minute", "comparison_status", "is_negative_flow", "quality_flags",
]

SUMMARY_FIELDS = [
    "meeting_date", "venue", "race_no", "scheduled_start", "raw_record_count",
    "valid_state_count", "selected_cutoff_count", "coverage_complete",
    "first_selected_cutoff", "last_selected_cutoff", "first_observed_at_utc",
    "last_observed_at_utc", "first_pool_investment", "last_pool_investment",
    "pool_investment_change", "pool_investment_change_percent",
    "last_pool_closure_relative", "negative_runner_intervals", "quality_flags",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_records(paths: Iterable[Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    for path in paths:
        # Hash the same byte snapshot that is parsed. This keeps metadata coherent
        # even if an append-only collector adds later records after this read.
        data = path.read_bytes()
        count = 0
        for line_number, line in enumerate(data.decode("utf-8-sig").splitlines(), start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: each JSONL record must be an object")
            records.append(value)
            count += 1
        inputs.append({"path": str(path), "sha256": hashlib.sha256(data).hexdigest(),
                       "record_count": count, "bytes_read": len(data)})
    return records, inputs


def state_from_record(
    record: dict[str, Any], payout_rate: float = 0.825,
    max_source_gap_seconds: float = 120.0, closure_tolerance: float = 0.20,
    stale_after_seconds: float = 300.0,
) -> dict[str, Any] | None:
    """Create a calculated in-memory state; return None when stake cannot be estimated."""
    n = normalize_record(record)
    investment = n["investment"]
    if investment is None or investment <= 0 or not n["odds_nodes"]:
        return None
    flags = set(n["initial_flags"])
    if n["is_synthetic"]:
        flags.add("SYNTHETIC_DATA")
    elif not n["odds_convention_verified"]:
        flags.add("ODDS_CONVENTION_UNVERIFIED")
    if str(n["sell_status"]).upper() == "STOP_SELL":
        flags.add("NOT_SELLING_AT_OBSERVATION")
    odds_source = n["odds_source"]
    pool_source = n["pool_source"]
    if odds_source is None:
        flags.add("MISSING_ODDS_SOURCE_TIME")
    if pool_source is None:
        flags.add("MISSING_POOL_SOURCE_TIME")
    source_gap = None
    if odds_source is not None and pool_source is not None:
        source_gap = abs((odds_source - pool_source).total_seconds())
        if source_gap > max_source_gap_seconds:
            flags.add("SOURCE_TIMESTAMP_MISMATCH")
    for source, prefix in ((odds_source, "ODDS"), (pool_source, "POOL")):
        if source is None:
            continue
        age = (n["observed"] - source).total_seconds()
        if stale_after_seconds > 0 and age > stale_after_seconds:
            flags.add(f"STALE_{prefix}_SOURCE")
        if age < -60:
            flags.add(f"{prefix}_SOURCE_TIME_IN_FUTURE")
    runners: dict[str, dict[str, Any]] = {}
    for node in n["odds_nodes"]:
        if not isinstance(node, dict):
            continue
        number = runner_number(node.get("combString"))
        odds = to_float(node.get("oddsValue"))
        if not number or odds is None or odds <= 0:
            flags.add("PARTIAL_ODDS_INVALID")
            continue
        share = payout_rate / odds
        runners[number] = {
            "runner_no": number,
            "raw_odds_value": str(node.get("oddsValue") if node.get("oddsValue") is not None else ""),
            "decimal_odds": odds,
            "implied_stake": investment * share,
            "implied_stake_share": share,
        }
    if not runners:
        return None
    sum_stake = sum(float(row["implied_stake"]) for row in runners.values())
    closure = sum_stake - investment
    closure_relative = closure / investment
    if abs(closure_relative) > closure_tolerance:
        flags.add("POOL_CLOSURE_LARGE")
    return {
        "record_id": n["record_id"], "observed": n["observed"],
        "observed_at_utc": format_utc(n["observed"]), "meeting_date": n["meeting_date"],
        "venue": n["venue"], "race_no": int(n["race_no"]), "pool_id": n["pool_id"],
        "status": n["status"], "sell_status": n["sell_status"], "investment": investment,
        "odds_source": odds_source, "pool_source": pool_source,
        "odds_source_at_utc": format_utc(odds_source), "pool_source_at_utc": format_utc(pool_source),
        "source_gap_seconds": source_gap, "runners": runners, "sum_implied_stake": sum_stake,
        "pool_closure_error": closure, "pool_closure_relative": closure_relative,
        "payout_rate": payout_rate, "quality_flags": flags,
    }


def select_snapshot(
    states: list[dict[str, Any]], target: datetime, max_age_seconds: float,
) -> dict[str, Any] | None:
    """Select the latest observation available no later than target, without look-ahead."""
    eligible = [state for state in states if state["observed"] <= target]
    if not eligible:
        return None
    selected = max(eligible, key=lambda state: state["observed"])
    if (target - selected["observed"]).total_seconds() > max_age_seconds:
        return None
    return selected


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def money(value: Any) -> str:
    return "—" if value is None or value == "" else f"HK${float(value):,.0f}"


def analyze(args: argparse.Namespace) -> dict[str, Any]:
    records, input_metadata = load_records(args.raw)
    schedule_path = args.schedule
    schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    requested_races = set(args.races) if args.races else None
    states_by_race: dict[int, list[dict[str, Any]]] = {}
    raw_counts: dict[int, int] = {}
    for record in records:
        request = record.get("request") or {}
        try:
            race_no = int(record.get("race_no", request.get("raceNo")))
        except (TypeError, ValueError):
            continue
        if requested_races is not None and race_no not in requested_races:
            continue
        raw_counts[race_no] = raw_counts.get(race_no, 0) + 1
        state = state_from_record(
            record, payout_rate=args.payout_rate,
            max_source_gap_seconds=args.max_source_gap_seconds,
            closure_tolerance=args.closure_tolerance,
            stale_after_seconds=args.stale_after_seconds,
        )
        if state is not None:
            states_by_race.setdefault(race_no, []).append(state)
    for states in states_by_race.values():
        states.sort(key=lambda state: (state["observed"], state["record_id"]))

    cutoff_rows: list[dict[str, Any]] = []
    runner_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    report_blocks: list[str] = []
    for race in schedule["races"]:
        race_no = int(race["race_no"])
        if requested_races is not None and race_no not in requested_races:
            continue
        scheduled = parse_timestamp(race["scheduled_start"])
        if scheduled is None:
            raise ValueError(f"Invalid scheduled_start for race {race_no}")
        states = states_by_race.get(race_no, [])
        selected: list[tuple[int, datetime, dict[str, Any]]] = []
        previous: tuple[int, dict[str, Any]] | None = None
        all_flags: set[str] = set()
        for minutes in args.cutoffs:
            target = scheduled - timedelta(minutes=minutes)
            state = select_snapshot(states, target, args.max_cutoff_age_seconds)
            base = {
                "meeting_date": schedule["meeting_date"], "venue": schedule["venue"],
                "race_no": race_no, "scheduled_start": race["scheduled_start"],
                "cutoff_minutes_to_off": minutes, "target_cutoff_utc": format_utc(target),
                "payout_rate": args.payout_rate,
            }
            if state is None:
                cutoff_rows.append({**base, "selection_status": "missing_cutoff_data",
                                    "quality_flags": "CUTOFF_DATA_UNAVAILABLE"})
                continue
            selected.append((minutes, target, state))
            flags = set(state["quality_flags"])
            if previous is not None:
                previous_numbers = set(previous[1]["runners"])
                current_numbers = set(state["runners"])
                if previous_numbers - current_numbers:
                    flags.add("RUNNERS_MISSING")
                if current_numbers - previous_numbers:
                    flags.add("RUNNERS_ADDED")
            all_flags.update(flags)
            lag = (target - state["observed"]).total_seconds()
            cutoff_rows.append({
                **base, "selection_status": "selected", "record_id": state["record_id"],
                "observed_at_utc": state["observed_at_utc"], "observation_lag_seconds": lag,
                "pool_id": state["pool_id"], "pool_status": state["status"],
                "sell_status": state["sell_status"], "pool_investment": state["investment"],
                "odds_source_time_utc": state["odds_source_at_utc"],
                "pool_source_time_utc": state["pool_source_at_utc"],
                "source_gap_seconds": state["source_gap_seconds"] if state["source_gap_seconds"] is not None else "",
                "runner_count": len(state["runners"]), "sum_implied_stake": state["sum_implied_stake"],
                "pool_closure_error": state["pool_closure_error"],
                "pool_closure_relative": state["pool_closure_relative"],
                "quality_flags": "|".join(sorted(flags)),
            })
            for number, current in sorted(state["runners"].items(), key=lambda item: int(item[0])):
                row_flags = set(flags)
                row = {
                    **base, "record_id": state["record_id"], "observed_at_utc": state["observed_at_utc"],
                    "pool_id": state["pool_id"], **current,
                }
                if previous is None:
                    row["comparison_status"] = "first_selected_cutoff"
                    row["is_negative_flow"] = ""
                else:
                    previous_minutes, old = previous
                    old_runner = old["runners"].get(number)
                    row["previous_cutoff_minutes_to_off"] = previous_minutes
                    row["previous_record_id"] = old["record_id"]
                    row["previous_observed_at_utc"] = old["observed_at_utc"]
                    row["previous_pool_investment"] = old["investment"]
                    row["interval_seconds"] = (state["observed"] - old["observed"]).total_seconds()
                    row["pool_investment_change"] = state["investment"] - old["investment"]
                    if old["pool_id"] != state["pool_id"]:
                        row["comparison_status"] = "not_comparable_pool_changed"
                        row_flags.add("POOL_ID_CHANGED")
                    elif old_runner is None:
                        row["comparison_status"] = "runner_absent_at_previous_cutoff"
                        row_flags.add("RUNNER_ADDED")
                    elif row["interval_seconds"] <= 0:
                        row["comparison_status"] = "not_comparable_non_chronological"
                        row_flags.add("NON_CHRONOLOGICAL_SNAPSHOT")
                    else:
                        flow = current["implied_stake"] - old_runner["implied_stake"]
                        share_change = current["implied_stake_share"] - old_runner["implied_stake_share"]
                        row.update({
                            "previous_decimal_odds": old_runner["decimal_odds"],
                            "previous_implied_stake": old_runner["implied_stake"],
                            "previous_implied_stake_share": old_runner["implied_stake_share"],
                            "implied_stake_flow": flow, "implied_stake_share_change": share_change,
                            "implied_flow_per_minute": flow / (row["interval_seconds"] / 60.0),
                            "comparison_status": "estimated_negative_flow" if flow < 0 else "estimated",
                            "is_negative_flow": int(flow < 0),
                        })
                        if flow < 0:
                            row_flags.add("NEGATIVE_IMPLIED_FLOW")
                            all_flags.add("NEGATIVE_IMPLIED_FLOW")
                row["quality_flags"] = "|".join(sorted(row_flags))
                runner_rows.append(row)
            previous = (minutes, state)

        summary: dict[str, Any] = {
            "meeting_date": schedule["meeting_date"], "venue": schedule["venue"], "race_no": race_no,
            "scheduled_start": race["scheduled_start"], "raw_record_count": raw_counts.get(race_no, 0),
            "valid_state_count": len(states), "selected_cutoff_count": len(selected),
            "coverage_complete": int(len(selected) == len(args.cutoffs)),
            "quality_flags": "|".join(sorted(all_flags)) or "NONE",
        }
        if selected:
            first_minutes, _, first = selected[0]
            last_minutes, _, last = selected[-1]
            change = last["investment"] - first["investment"]
            summary.update({
                "first_selected_cutoff": first_minutes, "last_selected_cutoff": last_minutes,
                "first_observed_at_utc": first["observed_at_utc"],
                "last_observed_at_utc": last["observed_at_utc"],
                "first_pool_investment": first["investment"], "last_pool_investment": last["investment"],
                "pool_investment_change": change,
                "pool_investment_change_percent": 100 * change / first["investment"],
                "last_pool_closure_relative": last["pool_closure_relative"],
                "negative_runner_intervals": sum(
                    row["race_no"] == race_no and row.get("is_negative_flow") == 1 for row in runner_rows
                ),
            })
            movement = []
            for number, last_runner in last["runners"].items():
                first_runner = first["runners"].get(number)
                if first_runner is None:
                    continue
                movement.append({
                    "runner_no": number, "first_odds": first_runner["decimal_odds"],
                    "last_odds": last_runner["decimal_odds"],
                    "first_stake": first_runner["implied_stake"], "last_stake": last_runner["implied_stake"],
                    "stake_change": last_runner["implied_stake"] - first_runner["implied_stake"],
                    "first_share": first_runner["implied_stake_share"],
                    "last_share": last_runner["implied_stake_share"],
                    "share_change": last_runner["implied_stake_share"] - first_runner["implied_stake_share"],
                })
            movement.sort(key=lambda row: row["share_change"], reverse=True)
            lines = [
                f"## Race {race_no}", "",
                f"Scheduled start: {race['scheduled_start']}. Selected cutoffs: "
                + ", ".join(f"T-{m}" if m else "T-0" for m, _, _ in selected) + ".",
                "",
                f"Pool investment changed from {money(first['investment'])} at T-{first_minutes} "
                f"to {money(last['investment'])} at T-{last_minutes} "
                f"({money(change)}; {change / first['investment']:+.2%}).",
                "",
                "Runner movement below compares the first and last selected cutoffs. "
                "Negative values are retained as approximation diagnostics.", "",
                "| Runner | Odds first → last | Implied stake first → last | Implied stake change | Share change (pp) |",
                "|---:|---:|---:|---:|---:|",
            ]
            for row in movement:
                lines.append(
                    f"| {row['runner_no']} | {row['first_odds']:g} → {row['last_odds']:g} | "
                    f"{money(row['first_stake'])} → {money(row['last_stake'])} | "
                    f"{money(row['stake_change'])} | {100 * row['share_change']:+.3f} |"
                )
            lines.extend(["", f"Last-snapshot pool-closure relative error: {last['pool_closure_relative']:+.2%}.", ""])
            report_blocks.append("\n".join(lines))
        else:
            summary["negative_runner_intervals"] = 0
            report_blocks.append(f"## Race {race_no}\n\nNo valid cutoff observations were available.\n")
        summaries.append(summary)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(args.output_dir / "cutoff_race_snapshots.csv", RACE_CUTOFF_FIELDS, cutoff_rows)
    write_csv(args.output_dir / "cutoff_runner_money_flow.csv", RUNNER_FIELDS, runner_rows)
    write_csv(args.output_dir / "race_summary.csv", SUMMARY_FIELDS, summaries)
    complete = bool(summaries) and all(row["coverage_complete"] == 1 for row in summaries)
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "analysis_status": "COMPLETE_REQUESTED_CUTOFFS" if complete else "PARTIAL_OR_MISSING_CUTOFFS",
        "caveat": CAVEAT, "inputs": input_metadata,
        "schedule": {"path": str(schedule_path), "sha256": sha256_file(schedule_path),
                     "source_url": schedule.get("source_url", "")},
        "parameters": {"payout_rate": args.payout_rate, "cutoff_minutes_to_off": args.cutoffs,
                       "max_cutoff_age_seconds": args.max_cutoff_age_seconds,
                       "max_source_gap_seconds": args.max_source_gap_seconds,
                       "stale_after_seconds": args.stale_after_seconds,
                       "closure_tolerance": args.closure_tolerance},
        "race_summaries": summaries,
        "interpretation_warnings": [
            "Scheduled starts are used for fixed cutoffs; they are not asserted actual off times.",
            "Odds/dividend rounding, withdrawals, refunds, stale observations and timestamp mismatch can distort estimates.",
            "Negative implied flow is retained and must not automatically be interpreted as money leaving a runner.",
            "The default live-data warning ODDS_CONVENTION_UNVERIFIED remains unless independently resolved.",
            "These outputs do not establish predictive improvement or betting profitability.",
        ],
    }
    (args.output_dir / "analysis_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = "\n".join([
        "# Timestamped WIN market-implied money-flow analysis", "",
        f"**Status:** {metadata['analysis_status']}  ",
        f"**Generated:** {metadata['generated_at_utc']}  ",
        f"**Interpretation:** {CAVEAT}", "",
        f"Official schedule source: {schedule.get('source_url', '')}", "",
        "Cutoffs use only the latest raw observation timestamped no later than each target. "
        "The maximum permitted observation age is "
        f"{args.max_cutoff_age_seconds:g} seconds. No final dividend or post-race information is used.", "",
        *report_blocks,
        "## Required interpretation limits", "",
        *[f"- {warning}" for warning in metadata["interpretation_warnings"]], "",
    ])
    (args.output_dir / "analysis_summary.md").write_text(report, encoding="utf-8")
    return metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, nargs="+", required=True, help="Raw collector JSONL file(s)")
    parser.add_argument("--schedule", type=Path, required=True, help="Official race-schedule JSON")
    parser.add_argument("--races", type=int, nargs="+", help="Optional race-number subset")
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory")
    parser.add_argument("--cutoffs", type=int, nargs="+", default=list(DEFAULT_CUTOFF_MINUTES),
                        help="Minutes before scheduled off, chronological order (default: 15 10 5 1 0)")
    parser.add_argument("--max-cutoff-age-seconds", type=float, default=120.0)
    parser.add_argument("--max-source-gap-seconds", type=float, default=120.0)
    parser.add_argument("--stale-after-seconds", type=float, default=300.0,
                        help="Flag source timestamps older than this; 0 disables the check")
    parser.add_argument("--closure-tolerance", type=float, default=0.20)
    parser.add_argument("--payout-rate", type=float, default=0.825)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0 < args.payout_rate <= 1:
        parser.error("payout-rate must be in (0,1]")
    if any(value < 0 for value in (args.max_cutoff_age_seconds, args.max_source_gap_seconds,
                                   args.stale_after_seconds, args.closure_tolerance)):
        parser.error("time and closure tolerances must be nonnegative")
    if (args.cutoffs != sorted(args.cutoffs, reverse=True)
            or any(value < 0 for value in args.cutoffs)
            or len(set(args.cutoffs)) != len(args.cutoffs)):
        parser.error("cutoffs must be unique, nonnegative and in descending chronological order")
    try:
        metadata = analyze(args)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"status": metadata["analysis_status"], "output_dir": str(args.output_dir),
                      "races": len(metadata["race_summaries"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
