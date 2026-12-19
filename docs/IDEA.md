# RingFence: idea description

**One line:** A dataset and models that let a mobile operator catch scam-calling SIM farms, and the people they are calling, from call metadata alone. Every action comes with a per-group cap, backed by conformal calibration, on how many legitimate users get hit.

## Problem

Indians reported about Rs 19,800 crore lost to cyber fraud in 2025. Most of it came from investment scams (77%) and "digital arrest" scams (8%), and both run on mobile SIMs. DoT disconnects lakhs of fraudulent connections, but operators still rely on threshold rules. Those rules cut off delivery riders and telemarketers, and they miss scammers who keep their call volume low. There is also no public CDR-level scam dataset for India to build anything better on. Open scam datasets are mostly SMS or chat text, which says nothing about voice scams.

## What I built

**1. Dataset: RingFence-CDR-IN (8.5M calls, 19,744 SIMs, 28 days).** I wrote a simulator from my experience building churn and segmentation models on telecom subscriber data. It has 39 scam rings: digital arrest, investment/task, KYC robocall and SIM-box. The rings share handsets, compromised KYC retailers, bulk number blocks and purchased lead lists, the way real farms do. It also has the legitimate users that break today's rules: delivery riders, field sales agents, registered telemarketers, corporate bulk SIMs and new SIMs. Nine "low-and-slow" rings use evasion tactics and appear only in the test set. Victims carry day-level labels, including the isolation a digital-arrest victim goes through. Everything is calibrated to public TRAI and I4C figures and uses the schema an operator exports, so the same code runs on real data.

**2. Scam-SIM model.** LightGBM on 55 behavioural, provenance and call-graph features. I found that a standard model learns shortcuts from easy farms and drops to 0.56 PR-AUC on evasive rings. **Evasion-aware augmentation** (training copies with scrubbable provenance swapped out) brings it back to **0.95**.

**3. Action tiers with a guarantee.** Per-group (Mondrian) conformal calibration keeps false re-verification near 1% in every group: riders 1.4%, telemarketers 0.0%, sales agents 1.4%, elderly users 1.3%. A single global threshold hits 50% of telemarketers. Auto-suspension is only allowed where 0.2% can be certified.

**4. Ring discovery.** Flagged SIMs are linked by shared handsets, lead lists, coordination calls and retailer + number block. All 21 test rings were recovered (9/9 evasive) at 91% purity.

**5. Victim alert.** A second model reads the victim's side: hours on the line with a high-fan-out number while calls to family collapse. It catches **93%** of digital-arrest sessions on the first day, at 1 alert per 1,000 subscriber-days (83% precision).

## Results on unseen rings

- **100%** of scam SIMs reach the re-verify tier, including 100% of the evasive rings. Only **1.00%** of legit users are actioned.
- A volume rule catches 43% of scam SIMs, none of the digital-arrest callers or evasive rings, and flags 100% of registered telemarketers.
- On a completely separate simulated network the models never saw, results hold: PR-AUC 0.987, 100% caught, 0.97% false actions.

## Why it matters

An operator can run it on CDRs it already stores, without reading any content. It gives regulators and customers an auditable promise about false disconnections. Victim alerts arrive while the scam is still in progress, when a call from the bank or the operator can still stop the transfer.

## Links

- GitHub: https://github.com/21pravi/ringfence
- Hugging Face dataset: https://huggingface.co/datasets/praviveek/ringfence-cdr-in
- Hugging Face model: https://huggingface.co/praviveek/ringfence-scam-sim-detector
- Live demo: https://huggingface.co/spaces/praviveek/ringfence-console
- Kaggle dataset: https://www.kaggle.com/datasets/praviveek/ringfence-cdr-in
- Kaggle notebook: https://www.kaggle.com/code/praviveek/ringfence-scam-sim-and-victim-detection
