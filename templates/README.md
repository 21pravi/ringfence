# RingFence

**Catching scam-calling SIMs, and the people they are calling, from telecom metadata alone.**

RingFence is a dataset and set of models for Indian mobile operators. Using only call detail records (who called whom, when, for how long, from which cell and handset), it

1. scores every SIM for scam risk and assigns an action tier with a **per-group false-action guarantee**,
2. groups flagged SIMs into **rings** so a whole farm is taken down together, and
3. raises a **victim alert** when a subscriber looks like they are being held on a "digital arrest" or investment-scam call right now.

No call audio and no SMS text are used.

| | Link |
|---|---|
| Dataset (Hugging Face) | {{HF_DATASET_URL}} |
| Dataset (Kaggle) | {{KAGGLE_DATASET_URL}} |
| Models + model card | {{HF_MODEL_URL}} |
| Live demo (operator console) | {{HF_SPACE_URL}} |
| Kaggle notebook (train + evaluate end to end) | {{KAGGLE_NOTEBOOK_URL}} |
| Idea description | [docs/IDEA.md](docs/IDEA.md) |

---

## Why this problem

- Indians reported about **Rs 19,800 crore** lost to cyber fraud in 2025. Fake investment schemes took 77% of it and "digital arrest" scams 8% (I4C / NCRP data).
- These scams run on mobile numbers: the calls, and the WhatsApp accounts, are tied to SIMs. The government's AI tool (ASTR) has disconnected **88 lakh** SIMs taken on forged KYC, and citizen reports on Chakshu have led to **50.9 lakh** more disconnections (DoT, July 2026).
- Operators already hold the data needed to act earlier, but there is **no public CDR-level scam dataset for India**. Open scam datasets are mostly SMS or chat text, which says nothing about voice scams.
- Rules in use today ("more than N calls a day", "new SIM + many contacts") **hurt delivery riders and registered telemarketers** and **miss scammers who keep their volume low**.

Sources are listed in [docs/DATASHEET.md](docs/DATASHEET.md#sources).

## How it works

```mermaid
flowchart LR
    A[CDR + KYC + daily usage] --> B[55 SIM features<br/>behaviour, provenance, call graph]
    B --> C[LightGBM risk<br/>evasion-aware training]
    C --> D[Per-group conformal tiers<br/>suspend / reverify / watchlist]
    D --> E[Ring discovery<br/>handsets, leads, calls, retailer+block]
    C --> F[Counterparty risk]
    A --> G[Subscriber-day features<br/>long calls, isolation, counterparty fan-out]
    F --> G
    G --> H[Victim alert<br/>1 per 1,000 subscriber-days]
```

**Evasion-aware augmentation (EAA).** If a model is trained on today's farms, it learns shortcuts: shared handsets, bulk number blocks, one KYC retailer. A ring that scrubs those artefacts slips through. EAA adds copies of every training scam SIM with its scrubbable provenance signals swapped for those of a random legitimate SIM. The model then also has to learn behaviour.

**Per-group conformal guarantee.** Thresholds are calibrated separately for each observable group (segment x calling profile: cold-caller, new SIM, low-volume, regular) on held-out legitimate SIMs. In every group, the expected share of legitimate users actioned is at most alpha. Auto-suspension is only allowed where the calibration set is large enough to certify alpha = 0.2%. Everywhere else, flagged SIMs go to re-verification, which is how DoT already handles suspect connections.

**Victim alert.** A subscriber-day becomes a candidate when it has a call of 8 minutes or more. The model scores the dominant counterparty (fan-out, inbound/outbound pattern, its own risk score) together with isolation signals: calls to family drop, and calls from contacts go unanswered.

## Results (test split: unseen rings only)

The test split has {{N_TEST}} SIMs, including {{N_TEST_SCAM}} scam SIMs from rings the model never saw. {{N_TEST_EVASIVE}} of those come from "low-and-slow" rings whose tactics never appear in training.

| Scam-SIM risk | Volume rule (>50 calls/day) | RingFence |
|---|---|---|
| Scam SIMs caught | {{RULE_RECALL}} | **{{RV_RECALL}}** (re-verify tier or above) |
| ...from low-and-slow rings | {{RULE_RECALL_EV}} | **{{RV_RECALL_EV}}** |
| ...digital-arrest callers | {{RULE_RECALL_DA}} | **{{RV_RECALL_DA}}** |
| Legit users actioned | {{RULE_FPR}} | **{{RV_FPR}}** |
| Registered telemarketers actioned | {{RULE_FPR_TM}} | **{{RF_FPR_TM}}** |
| Delivery riders actioned | {{RULE_FPR_GIG}} | **{{RF_FPR_GIG}}** |

| Model | PR-AUC (all) | PR-AUC (low-and-slow rings) | Recall at 0.1% FPR |
|---|---|---|---|
| Behaviour only | {{PR_AUC_BEHAV}} | {{PR_AUC_EV_BEHAV}} | {{R01_BEHAV}} |
| All features | {{PR_AUC_NOEAA}} | {{PR_AUC_EV_NOEAA}} | {{R01_NOEAA}} |
| **All features + EAA (RingFence)** | **{{PR_AUC}}** | **{{PR_AUC_EV}}** | **{{R01}}** |

| Victim alert (budget: 1 alert per 1,000 subscriber-days) | |
|---|---|
| Precision / recall | **{{V_PREC}} / {{V_REC}}** ({{V_ALERTS}} alerts over {{V_SUBDAYS}} subscriber-days) |
| Digital-arrest sessions alerted on the **first day** | **{{V_DA_DAY1}}** |
| Rule "60-min call with a new number", same alert count | {{V_RULE_PREC}} precision / {{V_RULE_REC}} recall, vs RingFence {{V_SAME_PREC}} / {{V_SAME_REC}} |
| PR-AUC without -> with counterparty risk from the SIM model | {{V_PR_AUC_NOCP}} -> **{{V_PR_AUC}}** |

| Ring discovery (flagged test SIMs) | |
|---|---|
| Test rings recovered | {{RING_FOUND}} of {{RING_FOUND}}, each within one cluster; {{RING_EV_FOUND}}/{{RING_EV_TOTAL}} evasive |
| Cluster purity | {{RING_PURITY}} ({{RING_LEGIT}} legit SIMs swept in, all already flagged) |

**Transfer check.** I scored a completely separate network (new seed, ¼ size, {{TR_SIMS}} SIMs) with the same models. Results: PR-AUC {{TR_PR_AUC}}, {{TR_RECALL}} of scam SIMs caught, {{TR_FPR}} of legit users actioned, and {{TR_VICTIMS_ALERTED}} of {{TR_VICTIMS}} victims alerted.

![EAA](docs/figures/fig1_evasion_aware.png)
![False actions by group](docs/figures/fig2_false_actions_by_group.png)
![Recall by type](docs/figures/fig3_recall_by_type.png)
![Guarantee](docs/figures/fig4_conformal_guarantee.png)
![Rings](docs/figures/fig5_discovered_rings.png)
![Victim](docs/figures/fig6_victim_timeline.png)

## The dataset: RingFence-CDR-IN

{{N_SIMS}} SIMs, {{N_CALLS}} calls over {{N_DAYS}} days, {{N_RINGS}} scam rings ({{N_EVASIVE_RINGS}} evasive), and {{N_VICTIM_SESSIONS}} victim sessions ({{N_ONNET_VICTIMS}} victims are on-net subscribers with day-level labels).

| Group | Who | Why it is in the data |
|---|---|---|
| Legit: personal, elderly | ordinary users | the base population; elderly users are the main digital-arrest targets |
| Legit: delivery riders, field sales agents, registered telemarketers | high outbound volume to strangers | **hard negatives** for volume rules |
| Legit: corporate bulk SIMs, new SIMs | consecutive numbers activated together; brand-new SIMs | **hard negatives** for provenance rules |
| Scam: digital arrest | hours-long calls over consecutive days, "officer" hand-overs, victim isolation | 8% of 2025 losses, no volume signature |
| Scam: investment / task | cold calls from shared lead lists, follow-ups with hooked victims | 77% of 2025 losses |
| Scam: KYC robocall | auto-dialler sweeping consecutive numbers | SIM-bank farms |
| Scam: SIM-box bypass | relayed calls, many SIMs per box, no data or SMS | interconnect fraud |
| Evasive variants (test only) | throttled volume, one clean handset per SIM, scattered numbers, "sleeper" SIMs, fake reciprocity | tests generalisation to new tactics |

Files: `cdr`, `subscribers`, `daily_usage`, `cells`, `labels`, `victim_sessions`, `cdr_truth`, plus ready-made `features_sim`, `features_victim_day` and `labels_victim_day`. Splits are by **ring**, so no ring has SIMs in both train and test. Full schema, calibration sources and limitations: [docs/DATASHEET.md](docs/DATASHEET.md).

## Reproduce

```bash
pip install -r requirements.txt
python -m scripts.build_all      # simulate -> features -> train -> transfer test -> figures -> docs (~3 min, any OS)
python -m pytest -q tests
python release/hf_space/app.py   # local operator console at http://127.0.0.1:7860
```

(`make all`, `make test` and `make app` do the same on Mac and Linux.)

Everything is seeded; `make all` reproduces every number above.

Publishing (needs your own tokens):

```bash
python -m scripts.build_all --hf-user <hf> --kaggle-user <kaggle>
python -m scripts.publish_hf --hf-user <hf>          # dataset, model, Space
python -m scripts.publish_kaggle                     # dataset, then notebook
```

## Repository layout

```
ringfence/        simulate.py  features.py  train.py  conformal.py  rings.py  explain.py  inference.py
scripts/          build_features  transfer_test  make_figures  prepare_release  publish_hf  publish_kaggle.sh
app/              Gradio operator console (Hugging Face Space) + bundled sample network
notebooks/        Kaggle notebook (self-contained, runs on the released dataset)
templates/        README, idea write-up and cards, rendered from artifacts/metrics.json
docs/             DATASHEET.md, IDEA.md, figures/
tests/            simulator invariants, leakage checks, conformal guarantee, end-to-end inference
```

## Limitations

- **The data is synthetic.** It is calibrated to public figures (TRAI usage, I4C loss shares, reported digital-arrest durations), but real CDRs are messier. The pipeline reads the same schema an operator exports, so retraining on real data needs no code changes.
- Results on non-evasive rings are close to perfect because farms really are this obvious in metadata. The **low-and-slow rings and the hard negatives** are where the numbers mean something.
- The per-group guarantee holds in expectation, assuming test users are exchangeable with calibration users. It needs re-calibration after drift. Small groups cannot certify 0.2%, so they never get auto-suspension.
- Off-net victims (other operators' customers) are visible only from the scam side. Cross-operator sharing would close that gap.

## Author

**Praviveek Ray**, Data Scientist (telecom subscriber analytics: churn, segmentation and recommender models for five operators).
Code: MIT. Data: CC BY-SA 4.0.
