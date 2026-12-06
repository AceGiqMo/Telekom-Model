import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.telekom_churn.data import (DataValidationError, attach_target,
                                    build_features, validate_feature_table)


class DataPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "raw/cdr/dt=2026-01-01").mkdir(parents=True)
        (self.root / "raw/tickets/dt=2026-01-01").mkdir(parents=True)
        (self.root / "raw/telemetry/dt=2026-01-01").mkdir(parents=True)
        (self.root / "reference").mkdir()
        cdr = pd.DataFrame({"subscriber_key": ["a", "a", "b"], "event_ts": ["2026-01-01", "2026-01-20", "2026-01-18"], "duration_sec": [10, -5, 20], "bytes_down": [100, 200, -1], "charge": [1, 2, 1], "roaming_flag": [0, 1, 0], "node_id": ["n1", "n1", "n2"], "service_type": ["voice", "data", "voice"], "tariff_id": ["t1", "t1", "t2"], "region_id": [1, 1, 2]})
        cdr.to_csv(self.root / "raw/cdr/dt=2026-01-01/cdr.csv", index=False)
        pd.DataFrame({"subscriber_key": ["a"], "ticket_id": ["x"], "category": ["billing"], "channel": ["phone"], "retention_contact": [True]}).to_csv(self.root / "raw/tickets/dt=2026-01-01/tickets.csv", index=False)
        (self.root / "raw/telemetry/dt=2026-01-01/telemetry.jsonl").write_text('{"node_id":"n1","load_pct":50,"error_rate":0.01,"latency_ms":10,"temperature_c":20}\n')
        pd.DataFrame({"subscriber_key": ["a", "b"], "churned": [1, 0]}).to_csv(self.root / "reference/churn_truth.csv", index=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_build_features_and_join_target(self):
        features, stats = build_features(self.root)
        self.assertEqual(len(features), 2)
        self.assertEqual(features.loc[features.subscriber_key == "a", "total_duration"].iloc[0], 10)
        self.assertEqual(features.loc[features.subscriber_key == "a", "ticket_count"].iloc[0], 1)
        self.assertEqual(features.loc[features.subscriber_key == "a", "avg_load"].iloc[0], 50)
        model = attach_target(features, self.root)
        validate_feature_table(model, require_target=True)
        self.assertEqual(model.churned.sum(), 1)
        self.assertEqual(stats["subscribers"], 2)

    def test_invalid_target_fails(self):
        frame = pd.DataFrame({"subscriber_key": ["a"], "churned": [2]})
        frame.to_csv(self.root / "reference/churn_truth.csv", index=False)
        with self.assertRaises(DataValidationError):
            attach_target(pd.DataFrame({"subscriber_key": ["a"]}), self.root)

    def test_duplicate_subscriber_fails(self):
        with self.assertRaises(DataValidationError):
            validate_feature_table(pd.DataFrame({"subscriber_key": ["a", "a"]}))


if __name__ == "__main__":
    unittest.main()
