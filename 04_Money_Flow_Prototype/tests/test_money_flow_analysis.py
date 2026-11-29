import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analyze_money_flow import (  # noqa: E402
    analyze,
    build_parser,
    select_snapshot,
    state_from_record,
)
from hkjc_money_flow import parse_timestamp  # noqa: E402


def record(observed, investment=10_000_000, odds="5.0", record_id="SYNTH-1"):
    return {
        "record_id": record_id,
        "source": "SYNTHETIC",
        "is_synthetic": True,
        "observed_at_utc": observed,
        "meeting_date": "2026-01-05",
        "venue": "ST",
        "race_no": 1,
        "pool_id": "SYNTH-20260105-ST-R1-WIN",
        "status": "OPEN",
        "sell_status": "SELLING",
        "odds_source_time": observed,
        "pool_source_time": observed,
        "pool_investment": investment,
        "odds": [{"combString": "1", "oddsValue": odds}],
    }


class FixedCutoffAnalysisTests(unittest.TestCase):
    def test_cutoff_selection_never_uses_future_observation(self):
        early = state_from_record(record("2026-01-05T02:54:00Z"))
        late = state_from_record(record("2026-01-05T02:56:00Z", record_id="SYNTH-2"))
        target = parse_timestamp("2026-01-05T02:55:00Z")
        selected = select_snapshot([late, early], target, 120)
        self.assertEqual(selected["record_id"], "SYNTH-1")

    def test_cutoff_selection_rejects_excessively_old_observation(self):
        state = state_from_record(record("2026-01-05T02:50:00Z"))
        target = parse_timestamp("2026-01-05T02:55:00Z")
        self.assertIsNone(select_snapshot([state], target, 120))

    def test_analysis_preserves_negative_implied_flow(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "raw.jsonl"
            observations = [
                record("2026-01-05T02:45:00Z", record_id="SYNTH-1"),
                record("2026-01-05T02:50:00Z", investment=11_000_000, odds="10.0", record_id="SYNTH-2"),
            ]
            raw.write_text("".join(json.dumps(row) + "\n" for row in observations), encoding="utf-8")
            schedule = root / "schedule.json"
            schedule.write_text(json.dumps({
                "meeting_date": "2026-01-05", "venue": "ST", "source_url": "synthetic://schedule",
                "races": [{"race_no": 1, "scheduled_start": "2026-01-05T03:00:00Z"}],
            }), encoding="utf-8")
            parser = build_parser()
            args = parser.parse_args([
                "--raw", str(raw), "--schedule", str(schedule), "--races", "1",
                "--cutoffs", "15", "10", "--output-dir", str(root / "output"),
            ])
            metadata = analyze(args)
            self.assertEqual(metadata["analysis_status"], "COMPLETE_REQUESTED_CUTOFFS")
            with (root / "output" / "cutoff_runner_money_flow.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]["comparison_status"], "estimated_negative_flow")
            self.assertLess(float(rows[1]["implied_stake_flow"]), 0)
            self.assertIn("NEGATIVE_IMPLIED_FLOW", rows[1]["quality_flags"])
            self.assertIn("SYNTHETIC_DATA", rows[1]["quality_flags"])
            self.assertEqual(metadata["inputs"][0]["record_count"], 2)
            self.assertEqual(metadata["inputs"][0]["bytes_read"], raw.stat().st_size)
            self.assertAlmostEqual(metadata["race_summaries"][0]["pool_investment_change_percent"], 10.0)


if __name__ == "__main__":
    unittest.main()
