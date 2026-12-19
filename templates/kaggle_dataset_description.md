# RingFence-CDR-IN

A **synthetic Indian mobile-network dataset** for catching scam-calling SIM farms, and the people they are calling, using call metadata only (no audio, no message text).

**{{N_SIMS}} SIMs · {{N_CALLS_FULL}} calls · {{N_DAYS}} days · {{N_RINGS}} scam rings ({{N_EVASIVE_RINGS}} evasive, test-only) · {{N_VICTIM_SESSIONS}} victim sessions**

## Why

Investment and "digital arrest" scams caused 85% of the roughly Rs 19,800 crore Indians reported losing to cyber fraud in 2025 (I4C). Both run on mobile SIMs. Public scam datasets are SMS text, and no public CDR dataset represents Indian scam rings, how they evade detection, or the legitimate users who look like them.

## Contents

- `cdr.parquet`: call detail records (caller, callee, start time, duration, answered, cell, IMEI)
- `subscribers.parquet`: SIM profile and KYC (activation date, plan, segment, KYC retailer)
- `daily_usage.parquet`: data MB, SMS, recharges per SIM-day
- `cells.parquet`: cell coordinates and neutral region codes
- `labels.parquet`: split, scam label, scam type, archetype, ring id, evasive flag, victim flags
- `victim_sessions.parquet`, `labels_victim_day.parquet`: victim-side ground truth
- `features_sim.parquet`, `features_victim_day.parquet`: ready-made features (55 and 22)
- `cdr_truth.parquet`: why each call happened (ground truth; never use as a feature)

## Built-in difficulty

Hard negatives (delivery riders, field sales agents, registered telemarketers, corporate bulk SIMs, new SIMs); ring-level splits; "low-and-slow" rings that appear only in test.

## Reference results (test split)

- Scam-SIM PR-AUC {{PR_AUC}} overall, **{{PR_AUC_EV}}** on evasive rings (vs {{PR_AUC_EV_NOEAA}} without evasion-aware augmentation)
- {{RV_RECALL}} of scam SIMs caught at {{RV_FPR}} of legit users actioned. A volume rule catches {{RULE_RECALL}} and flags {{RULE_FPR_TM}} of registered telemarketers.
- Victim alert: {{V_DA_DAY1}} of digital-arrest sessions caught on day 1, at 1 alert per 1,000 subscriber-days

Notebook: {{KAGGLE_NOTEBOOK_URL}} · Models: {{HF_MODEL_URL}} · Demo: {{HF_SPACE_URL}} · Code and simulator: {{GITHUB_URL}}

License: CC BY-SA 4.0. Synthetic data; phone numbers come from series that cannot be real Indian mobile numbers.
