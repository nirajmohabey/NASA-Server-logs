from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import yaml

from evaluation.inject import _target_inject_count, inject_anomalies
from pipeline.load_data import load_all_logs
from pipeline.orchestrator import partition_masks, run_pipeline
from pipeline.preprocess import preprocess


def logs(n=40):
    return pd.DataFrame({
        "time": np.arange(1000, 1000+n),
        "host": ["z" if i < n // 2 else "a" for i in range(n)],
        "url": [f"/page/{i}" for i in range(n)],
        "method": "GET", "bytes": 100, "response": 200,
    })


def test_load_retains_recent_requests_within_limits(tmp_path):
    logs().to_csv(tmp_path / "1.tsv", sep="\t", index=False)
    logs().to_csv(tmp_path / "2.tsv", sep="\t", index=False)
    sample = load_all_logs(tmp_path, max_rows_per_file=5, max_total_rows=8)
    assert len(sample) == 8 and sample.time.min() == 1035
    small = load_all_logs(tmp_path, max_bytes_per_file=200, max_total_bytes=200)
    assert 0 < len(small) < 8 and small.time.max() == 1039


def test_generation_budget_and_host_templates():
    cfg = {"enabled": True, "types": {"volume_spike": True},
           "min_per_type": 10000, "max_generated_rows": 4}
    assert _target_inject_count(1, {**cfg, "max_generated_rows": 9000}) == 2000
    sample, labels = inject_anomalies(preprocess(logs()), cfg, np.random.default_rng(1))
    assert labels.sum() == 4
    assert sample[sample.ground_truth_anomaly == 1].host.nunique() == 1


def test_reordering_preserves_splits_and_rejects_relabeling():
    timeline = pd.DataFrame({"_row_id": [0, 1], "_split": ["train", "eval"],
                             "ground_truth_anomaly": [0, 1]})
    featured = timeline.iloc[::-1].reset_index(drop=True)
    train, score = partition_masks(timeline, featured)
    assert train.tolist() == [False, True] and score.tolist() == [True, False]
    featured.loc[0, "_split"] = "train"
    with pytest.raises(ValueError):
        partition_masks(timeline, featured)


def test_live_scores_only_later_hosts_and_evaluation_is_isolated(tmp_path):
    logs().to_csv(tmp_path / "batch.tsv", sep="\t", index=False)
    config = {
        "paths": {"data_folder": str(tmp_path), "outputs_dir": str(tmp_path / "out")},
        "data": {"train_time_fraction": 0.5},
        "injection": {"enabled": True, "types": {"volume_spike": True}, "min_per_type": 5},
        "models": {"isolation_forest": {"enabled": True, "n_estimators": 5}},
    }
    cfg = tmp_path / "run.yaml"
    cfg.write_text(yaml.safe_dump(config), encoding="utf-8")
    with patch("pipeline.orchestrator.inject_anomalies", side_effect=AssertionError):
        run_pipeline(cfg)
    path = tmp_path / "out/anomaly_scores.csv"
    live = pd.read_csv(path)
    assert set(live.host) == {"a"} and set(live._row_id) == set(range(20, 40))
    assert live.ground_truth_anomaly.isna().all()
    run_pipeline(cfg, evaluate=True)
    result = pd.read_csv(tmp_path / "out/evaluation/anomaly_scores.csv")
    assert len(result) == 25 and result.ground_truth_anomaly.sum() == 5
    pd.testing.assert_frame_equal(live, pd.read_csv(path))
