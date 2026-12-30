# HTTP log anomaly detection

## 1. Executive Summary

Score unusual requests in NASA-style HTTP access logs. The pipeline groups alerts for review and measures precision and recall against anomalies injected into the evaluation data.

## 2. Problem

Web and application logs are high-volume, mostly normal, and occasionally contain traffic that is **abnormal** relative to typical behavior (bursts, rare status codes, odd URLs, coordinated timing). Operators need:

- A **score** that ranks suspicious lines.
- A **decision** that maps scores to operational handling without pretending unsupervised models have oracle labels on real traffic.
- **Evaluation** that is **defensible**: metrics tied to **known** synthetic anomalies, not fabricated all-normal ground truth.

## 3. System Overview

End-to-end flow:

**Data → preprocess → time split → synthetic injection (eval only) → feature engineering → scale → fit models → score → evaluate vs injection labels → apply decision thresholds → write artifacts.**

| Stage | Location |
|--------|----------|
| Load / clean / time parse | `pipeline/load_data.py`, `pipeline/preprocess.py` |
| Injection (labeled) | `evaluation/inject.py` |
| Features | `pipeline/features.py` |
| Models + scaling | `models/detector.py` |
| Metrics + threshold sweep | `evaluation/metrics.py`, `evaluation/thresholds.py` |
| Decisions | `decision_engine/engine.py` |
| Orchestration | `pipeline/orchestrator.py` |
| Entrypoint | `run.py` |
| Configuration | `configs/default.yaml`, `configs/smoke.yaml` |

Run everything with:

```bash
git lfs install && git lfs pull   # the logs are stored with Git LFS
pip install -r requirements.txt
python run.py --config configs/default.yaml
```

For a **fast** reproducible check on a small slice:

```bash
python run.py --config configs/smoke.yaml --evaluate
```

## 4. Data & Anomaly Injection

- **Data**: Tab-separated access logs under `data/` (e.g. `log_1.tsv`, `log_2.tsv`) with columns such as `host`, `time`, `method`, `url`, `response`, `bytes`, `referer`, `useragent`.
- **Train/eval split**: Rows are sorted by `datetime`; an early **time fraction** (`data.train_time_fraction`) is **train**; the remainder is **eval**.
- **Injection** (eval only): Synthetic rows are appended with `ground_truth_anomaly = 1`; originals are `0`. Types (toggle per `configs/*.yaml`):
  - **Volume spike**: many near-duplicate requests around a tight time window for a sampled host.
  - **Rare status**: uncommon HTTP status codes (e.g. 418, 5xx family).
  - **Abnormal URL**: very long, random path segments.
  - **Timing burst**: many requests from a host with tight timestamps.
- **Reproducibility**: `seed` in YAML drives `numpy.random.Generator` for sampling and (where applicable) model randomness (e.g. Isolation Forest `random_state`).

Ordinary runs score real requests and leave the label field empty. Add `--evaluate` for a separate synthetic run under `outputs/evaluation/`. The hard limit is 2,000 generated rows, configurable downward with `injection.max_generated_rows`.

The loader reads recent complete requests from the end of each TSV, starting with the last filename in lexical order. Use sortable rotation names and one request per line. Defaults allow 100,000 rows or 32 MiB per file and 200,000 rows or 64 MiB overall. Adjust these budgets in the `data` configuration for larger offline runs. Each scored row retains its timeline identifier through feature sorting.

## 5. Feature Engineering

Features are built on a **single timeline** (train + eval, sorted by time) so rolling windows see realistic host history, while **endpoint rarity** uses **train-only** URL statistics to limit leakage.

Examples:

- Temporal: `hour`, `dayofweek`, `month`, taken from each row's final timestamp after any injection.
- Request shape: `url_length`, `response_class`, `is_file`, `log_bytes`.
- Errors: `is_client_error`, `is_server_error`.
- Endpoint: `endpoint_train_count`, `endpoint_rarity_score`, `is_rare_endpoint` (threshold from config).
- Burst proxy: `same_host_minute_seq` within host + minute bucket.
- Rolling per host (configurable windows, e.g. `5min`, `1h`): request counts and mean client-error rate. Each window in `features.rolling_windows` adds one count and one rate column to the model, so `10min` adds `host_req_count_10m` and `host_client_error_rate_10m`.

The model matrix columns are listed in `evaluation_report.json` under `data.feature_columns`.

## 6. Models

- **StandardScaler** is fit **only on train rows**; all models consume the scaled matrix.
- **Isolation Forest** (default **primary** for decisions and primary evaluation metrics): strong baseline for mixed numerical features.
- **Local Outlier Factor (novelty mode)**: optional; training subsample configurable (`max_train_samples`) for cost control.
- **One-Class SVM**: optional; also subsampled for tractability on large logs.

Primary model name is `evaluation.primary_model` in YAML and is echoed in outputs.

## 7. Evaluation (Injected Anomalies Only)

**No fake all-normal labels** are used. Metrics are **only** meaningful relative to **injected** positives:

- **Precision / recall / F1** with positive class = injected anomaly (`ground_truth_anomaly == 1`).
- **ROC-AUC** and **average precision** when both classes exist in eval.
- **Threshold sensitivity**: sweeps thresholds at train-score **percentiles** (`evaluation.threshold_percentiles`) and records PRF per point.

Two operating points are reported in `evaluation_report.json`:

- **`metrics_primary_at_investigate_threshold`**: binary prediction = `score >= t_investigate` (anything sent to triage).
- **`metrics_primary_at_alert_threshold`**: binary prediction = `score >= t_alert` (stricter).

These numbers are **not** “production accuracy” on real attacks; they measure **recovery of known synthetic injections** under a chosen unsupervised score and threshold policy.

## 8. Decision Logic

Decisions use the **primary** model’s anomaly score, where **higher = more anomalous**.

- **`ignore`**: score below `train_percentile_investigate` of **train** scores.
- **`investigate`**: score ≥ investigate percentile and < alert percentile.
- **`alert`**: score ≥ `train_percentile_alert` of **train** scores.

Thresholds are **configurable** in `decision_engine` in YAML and are recorded in `alerts_summary.json`.

## 9. Results (Honest)

After a run, expect:

| Artifact | Purpose |
|----------|---------|
| `outputs/anomaly_scores.csv` | Eval-period rows with per-model scores, primary score, and `decision`. |
| `outputs/alerts_summary.json` | Thresholds, decision counts, top scored lines (truncated URL), alerts-by-hour buckets. |
| `outputs/evaluation_report.json` | Distributions, PRF, sweep table, assumptions, feature list. |

The files committed under `outputs/` come from an earlier version that wrote evaluation results there and gave injected rows the calendar fields of their template. Fetch the logs with `git lfs pull`, then rerun both commands in section 3 to replace them.

**Expect imperfection.** Unsupervised scores rank “weird” points; many real lines are unusual yet benign. With injection rates and types in config, **precision is often modest** and **recall depends on whether injected patterns appear extreme in feature space. The value of this project is **correct methodology and system shape**, not inflated accuracy.

## 10. Limitations

- **Offline batch only**: no streaming ingestion, sharding, or real-time serving.
- **Injected anomalies are synthetic**: they approximate but do not replace red-team traffic or labeled incidents.
- **Rolling and multi-file full runs** on millions of lines can be **CPU- and memory-heavy**; use `smoke.yaml` or row caps for iteration.
- **Host-level and URL cardinality**: extremely sparse hosts or paths can dominate behavior; subsampling changes statistics.
- **Windows / joblib**: you may see loky core-count warnings; they do not invalidate results (optional: set `LOKY_MAX_CPU_COUNT`).
- **Git LFS**: the logs in `data/` are stored with Git LFS. Without it a clone holds small pointer files, and the run stops with a message that says so.

---

**Stochasticity** is controlled by `seed` in config. **Credibility** comes from injection-backed metrics and explicit assumptions in `evaluation_report.json`.

Run the tests with `pip install pytest` and `python -m pytest -q`. They use generated logs, so they do not need Git LFS.
