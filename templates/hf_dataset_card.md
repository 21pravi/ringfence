---
license: cc-by-sa-4.0
pretty_name: RingFence-CDR-IN
language:
- en
task_categories:
- tabular-classification
- graph-ml
tags:
- fraud-detection
- telecom
- call-detail-records
- scam-detection
- india
- synthetic
- cybersecurity
- conformal-prediction
size_categories:
- 1M<n<10M
configs:
- config_name: cdr
  data_files: data/cdr.parquet
- config_name: subscribers
  data_files: data/subscribers.parquet
- config_name: labels
  data_files: data/labels.parquet
- config_name: daily_usage
  data_files: data/daily_usage.parquet
- config_name: cells
  data_files: data/cells.parquet
- config_name: victim_sessions
  data_files: data/victim_sessions.parquet
- config_name: features_sim
  data_files: data/features_sim.parquet
  default: true
- config_name: features_victim_day
  data_files: data/features_victim_day.parquet
- config_name: labels_victim_day
  data_files: data/labels_victim_day.parquet
- config_name: cdr_truth
  data_files: data/cdr_truth.parquet
---

# RingFence-CDR-IN

**A synthetic Indian mobile-network dataset for catching scam-calling SIM farms, and their victims, from call metadata alone.**

{{N_SIMS}} SIMs · {{N_CALLS_FULL}} calls · {{N_DAYS}} days · {{N_RINGS}} scam rings ({{N_EVASIVE_RINGS}} evasive, test-only) · {{N_VICTIM_SESSIONS}} victim sessions

| | |
|---|---|
| Models trained on it | {{HF_MODEL_URL}} |
| Live demo | {{HF_SPACE_URL}} |
| Code + simulator | {{GITHUB_URL}} |
| Kaggle mirror + notebook | {{KAGGLE_DATASET_URL}} · {{KAGGLE_NOTEBOOK_URL}} |

## Why

Investment and "digital arrest" scams made up 85% of the roughly Rs 19,800 crore Indians reported losing to cyber fraud in 2025. Both run on mobile SIMs. Open scam datasets are SMS or chat text, which says nothing about voice scams. There is no public telecom-metadata dataset with Indian scam rings, the tactics they use to evade detection, and the legitimate users who look like them. This dataset fills that gap. It contains no audio and no message text, only the CDR fields an operator already stores.

## What makes it hard (on purpose)

- **Hard negatives:** delivery riders (40+ calls/day to strangers), field sales agents cold-calling shared lead lists, registered telemarketers sweeping sequential numbers, corporate bulk SIMs activated in number blocks, brand-new SIMs.
- **Evasive "low-and-slow" rings exist only in the test split:** throttled volume, one clean handset per SIM, scattered numbers, sleeper SIMs, fake reciprocity.
- **Ring-level splits:** no ring appears in both train and test.
- **Victim side:** day-level labels for on-net victims, including digital-arrest isolation (calls to family collapse during the ordeal).

## Files

| Config | Rows | Use |
|---|---|---|
| `cdr` | one per call | raw call detail records |
| `subscribers` | one per on-net SIM | KYC/profile: activation date, plan, segment, KYC retailer |
| `daily_usage` | SIM x day | data MB, SMS counts, recharges |
| `cells` | cell site | coordinates (km) and neutral region code |
| `labels` | one per SIM | `split`, `label_scam`, `scam_type`, `archetype`, `ring_id`, `evasive`, victim flags |
| `victim_sessions` / `labels_victim_day` | session / victim-day | Task B ground truth |
| `features_sim` (default) | one per SIM | 55 ready-made features (behaviour, provenance, call graph) |
| `features_victim_day` | candidate subscriber-day | 22 victim-alert features |
| `cdr_truth` | one per call | why each call happened. **Ground truth: do not use as a feature.** |

```python
from datasets import load_dataset
X = load_dataset("{{HF_USER}}/{{DATASET_ID}}", "features_sim")["train"].to_pandas()
y = load_dataset("{{HF_USER}}/{{DATASET_ID}}", "labels")["train"].to_pandas()
df = X.merge(y, on="sim_idx")
train, test = df[df.split == "train"], df[df.split == "test"]
```

## Tasks and reference results (test split)

| Task | Metric | Reference (RingFence) | Simple rule |
|---|---|---|---|
| A. Scam-SIM detection | PR-AUC, all / evasive rings | {{PR_AUC}} / {{PR_AUC_EV}} | - |
| A. at the re-verify tier | scam caught / legit actioned | {{RV_RECALL}} / {{RV_FPR}} | volume >50/day: {{RULE_RECALL}} / {{RULE_FPR}} |
| A. fairness | legit telemarketers / riders actioned | {{RF_FPR_TM}} / {{RF_FPR_GIG}} | {{RULE_FPR_TM}} / {{RULE_FPR_GIG}} |
| B. Victim-in-session alert | PR-AUC; precision/recall at 1 per 1,000 subscriber-days | {{V_PR_AUC}}; {{V_PREC}} / {{V_REC}} | 60-min call with a new number: {{V_RULE_PREC}} / {{V_RULE_REC}} |
| C. Ring discovery | test rings recovered / purity | {{RING_FOUND}}/{{RING_FOUND}} / {{RING_PURITY}} | - |

![false actions](figures/fig2_false_actions_by_group.png)
![victim timeline](figures/fig6_victim_timeline.png)

## Generation and calibration

Simulated with the open-source generator in the GitHub repo (seed 42, about 25 seconds on two CPU cores; `python -m ringfence.simulate --seed 42`). Usage is calibrated to TRAI's 2025-26 minutes-of-use figures. Scam mechanics follow published I4C, DoT and press accounts. Phone numbers come from series that cannot be real Indian mobile numbers. See [DATASHEET.md](DATASHEET.md) for the full datasheet, sources and limitations.

## Responsible use

This is synthetic data for building and testing detection methods. Regions are neutral codes, and region is not a model feature. Do not use the data to draw conclusions about real places or people.

## Citation

```
@misc{ray2026ringfence,
  title  = {RingFence-CDR-IN: a synthetic telecom-metadata benchmark for scam-SIM and victim detection in India},
  author = {Ray, Praviveek},
  year   = {2026},
  url    = {{{HF_DATASET_URL}}}
}
```
