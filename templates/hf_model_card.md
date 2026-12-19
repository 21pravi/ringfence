---
license: mit
library_name: lightgbm
pipeline_tag: tabular-classification
tags:
- fraud-detection
- telecom
- scam-detection
- conformal-prediction
- lightgbm
- india
- cybersecurity
datasets:
- {{HF_USER}}/{{DATASET_ID}}
metrics:
- average_precision
- recall
model-index:
- name: {{MODEL_ID}}
  results:
  - task:
      type: tabular-classification
      name: Scam-SIM detection (unseen rings)
    dataset:
      name: RingFence-CDR-IN test split
      type: {{HF_USER}}/{{DATASET_ID}}
    metrics:
    - type: average_precision
      value: {{PR_AUC}}
      name: PR-AUC (all test SIMs)
    - type: average_precision
      value: {{PR_AUC_EV}}
      name: PR-AUC (evasive rings never seen in training)
  - task:
      type: tabular-classification
      name: Victim-in-session alert
    dataset:
      name: RingFence-CDR-IN test split
      type: {{HF_USER}}/{{DATASET_ID}}
    metrics:
    - type: average_precision
      value: {{V_PR_AUC}}
      name: PR-AUC (candidate subscriber-days)
---

# RingFence: scam-SIM and victim detection from call metadata

Three LightGBM models plus a calibration layer, trained on [RingFence-CDR-IN]({{HF_DATASET_URL}}).

| File | What it does |
|---|---|
| `risk_model.txt` | Scam-SIM risk from 55 behavioural, provenance and call-graph features. Trained with **evasion-aware augmentation**. |
| `conformal_thresholds.json` | Per-group (segment x calling profile) thresholds for the tiers **suspend + re-verify** (alpha 0.2%), **re-verify** (1%) and **watchlist** (5%) |
| `type_model.txt` | Likely scam type for flagged SIMs: digital arrest, investment/task, KYC robocall, SIM-box |
| `victim_model.txt` + `victim_threshold.json` | Victim-in-session alert on candidate subscriber-days, set to 1 alert per 1,000 subscriber-days |
| `risk_model_no_eaa.txt`, `risk_model_behavioural_only.txt` | ablation baselines |
| `ringfence/` | feature pipeline, conformal tiers, reason codes, ring discovery, inference API |

Try it: {{HF_SPACE_URL}} · Code: {{GITHUB_URL}} · Notebook: {{KAGGLE_NOTEBOOK_URL}}

## Use

```python
from ringfence import features as F
from ringfence.inference import RingFence

cdr, subs, du, cells = F.load("path/to/ringfence-cdr-in/data")   # or your own CDR export, same schema
rf = RingFence(".")                                               # this repo's files
sims = rf.score_sims(cdr, subs, du, cells)        # risk, tier, action, likely_type, reasons
clusters, edges = rf.rings(cdr, subs, sims)       # flagged SIMs grouped into farms
alerts = rf.victim_alerts(cdr, subs, sims)        # subscriber-days that look like an ongoing scam call
```

`example.py` runs all three. Every flag comes with plain-language reasons from TreeSHAP contributions, for example: *"its handset has carried 9 different SIMs | 11 neighbouring numbers activated in the same week (bulk block) | only 4% of numbers it calls ever call back"*.

## Evaluation (test split: rings never seen in training)

| | Result |
|---|---|
| PR-AUC (all / evasive rings) | **{{PR_AUC}} / {{PR_AUC_EV}}** |
| Recall at 0.1% / 1% false-positive rate | {{R01}} / {{R1}} |
| Scam SIMs reaching the re-verify tier | **{{RV_RECALL}}** (evasive: {{RV_RECALL_EV}}) |
| Legit users actioned (re-verify or above) | **{{RV_FPR}}**, close to 1% in every group: riders {{RF_FPR_GIG}}, telemarketers {{RF_FPR_TM}}, sales agents {{RF_FPR_FS}}, elderly {{RF_FPR_ELD}}, new SIMs {{RF_FPR_NEW}} |
| Suspend + re-verify tier | {{SU_RECALL}} of scam SIMs, {{SU_FPR}} of legit (only where 0.2% can be certified) |
| Scam-type accuracy / macro-F1 | {{TYPE_ACC}} / {{TYPE_F1}} (evasive rings: {{TYPE_ACC_EV}}) |
| Victim alert: precision / recall at budget | {{V_PREC}} / {{V_REC}}; digital-arrest sessions caught on day 1: **{{V_DA_DAY1}}** |
| Independent network (new seed, ¼ size) | PR-AUC {{TR_PR_AUC}}, recall {{TR_RECALL}}, legit actioned {{TR_FPR}} |

**Ablation:** the evasive-ring PR-AUC is {{PR_AUC_EV_BEHAV}} with behaviour only and {{PR_AUC_EV_PROV}} with provenance added (shortcut learning). With evasion-aware augmentation it is **{{PR_AUC_EV}}**.

![EAA ablation](figures/fig1_evasion_aware.png)
![guarantee](figures/fig4_conformal_guarantee.png)

## How it was trained

- **Split by ring.** About 60% of standard rings and 30% of legit SIMs for training. A further 30% of legit SIMs are held out for calibration only. Test: 40% of legit SIMs, 40% of standard rings, and all evasive rings.
- **Evasion-aware augmentation.** Two extra copies of each training scam SIM, with retailer, number-block, handset and SIM-age features replaced by those of a random legit SIM, each at weight 0.5.
- **Mondrian split-conformal tiers.** For each group the threshold is the ceil((n+1)(1-alpha))-th smallest calibration score. Where n is too small for alpha, the tier is disabled in that group.
- **Victim model.** Counterparty risk comes from out-of-fold (ring-grouped) risk scores, so there is no leakage.

## Limitations

Trained on synthetic data. Before production use, re-train and re-calibrate on the operator's own CDRs: the code reads the same schema. The guarantee assumes calibration and live subscribers are exchangeable, so re-calibrate after drift. Victims on other operators are visible only from the scam side.
