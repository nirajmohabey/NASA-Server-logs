import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import yaml

from evaluation.inject import _target_inject_count, inject_anomalies
from pipeline.load_data import load_all_logs
from pipeline.features import feature_columns_for
from pipeline.orchestrator import engineer_all_features, partition_masks, run_pipeline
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


@pytest.mark.parametrize("kind", ["volume_spike", "timing_burst", "rare_status", "abnormal_url"])
def test_injected_rows_use_the_calendar_of_their_new_timestamp(kind):
    # One request an hour over 60 days, 200 ms before the next hour, so shifted copies cross it.
    frame = logs(1440).assign(time=np.arange(1440) * 3600.0 + 3599.8)
    base = preprocess(frame)
    config = {"enabled": True, "types": {kind: True}, "min_per_type": 60}
    combined, labels = inject_anomalies(base, config, np.random.default_rng(3))
    featured = engineer_all_features(combined, base, {})
    injected = featured[featured.ground_truth_anomaly == 1]
    assert len(injected) == labels.sum() == 60
    for part in (injected, featured):
        when = part["datetime"].dt
        assert (part["hour"] == when.hour).all()
        assert (part["dayofweek"] == when.dayofweek).all()
        assert (part["month"] == when.month).all()
        assert (part["minute_bucket"] == when.floor("min")).all()


@pytest.mark.parametrize("windows", [["10min"], ["5min", "10min", "2h"]])
def test_configured_windows_reach_the_model(tmp_path, windows):
    logs().to_csv(tmp_path / "batch.tsv", sep="\t", index=False)
    cfg = tmp_path / "run.yaml"
    cfg.write_text(yaml.safe_dump({
        "paths": {"data_folder": str(tmp_path), "outputs_dir": str(tmp_path / "out")},
        "data": {"train_time_fraction": 0.5},
        "features": {"rolling_windows": windows},
        "injection": {"enabled": True, "types": {"timing_burst": True}, "min_per_type": 5},
        "models": {"isolation_forest": {"enabled": True, "n_estimators": 5}},
    }), encoding="utf-8")
    run_pipeline(cfg)
    run_pipeline(cfg, evaluate=True)
    report = json.loads((tmp_path / "out/evaluation/evaluation_report.json").read_text())
    columns = report["data"]["feature_columns"]
    assert columns == feature_columns_for(windows)
    assert [c for c in columns if "_count_" in c and c.startswith("host")] == [
        "host_req_count_" + w.replace("min", "m") for w in windows
    ]


def test_ten_minute_count_covers_ten_minutes():
    frame = preprocess(logs(4).assign(host="a", time=[0, 300, 599, 1200]))
    out = engineer_all_features(frame, frame, {"features": {"rolling_windows": ["10min"]}})
    assert out["host_req_count_10m"].tolist() == [1, 2, 3, 1]


def test_duplicate_windows_are_rejected():
    with pytest.raises(ValueError):
        feature_columns_for(["10min", "10m"])


def test_lfs_pointer_is_explained(tmp_path):
    (tmp_path / "log.tsv").write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 9\n")
    with pytest.raises(ValueError, match="git lfs pull"):
        load_all_logs(tmp_path)
