### What you are looking at

The console shows the **test split** of RingFence-CDR-IN: {{N_TEST}} SIMs, including {{N_TEST_SCAM}} scam SIMs from rings the models never saw ({{N_TEST_EVASIVE}} from "low-and-slow" rings whose tactics never appear in training).

### Pipeline

1. **Features (55 per SIM).** Behaviour (volume, reciprocity, call-length mix, regularity, number sweeping, mobility, data/SMS); provenance (KYC retailer bursts, number blocks, handset sharing, SIM age); call graph (shared lead lists, ring density, neighbours' profiles).
2. **Risk model.** LightGBM trained with **evasion-aware augmentation**. Training scam SIMs are duplicated with their scrubbable provenance swapped for legit values, so the model also learns behaviour. On evasive rings: PR-AUC {{PR_AUC_EV_NOEAA}} without it, **{{PR_AUC_EV}}** with it.
3. **Action tiers.** Thresholds are calibrated separately per group (segment x calling profile) on held-out legit SIMs (split-conformal, Mondrian). Each group's expected false-action rate is at most alpha: 0.2% for suspend + re-verify, 1% for re-verify, 5% for watchlist. Auto-suspension is only enabled where 0.2% can be certified.
4. **Ring discovery.** Flagged SIMs are linked by shared handsets, shared lead lists, coordination calls between high-fan-out SIMs, or the same retailer and number block together.
5. **Victim alert.** For subscriber-days with a call of 8 minutes or more, the model reads the dominant counterparty (fan-out, risk score, call pattern) and isolation signals (calls to family drop, contacts go unanswered).

### Results on unseen rings

| | Volume rule (>50 calls/day) | RingFence |
|---|---|---|
| Scam SIMs caught | {{RULE_RECALL}} | **{{RV_RECALL}}** |
| Evasive rings caught | {{RULE_RECALL_EV}} | **{{RV_RECALL_EV}}** |
| Legit users actioned | {{RULE_FPR}} | **{{RV_FPR}}** |
| Registered telemarketers actioned | {{RULE_FPR_TM}} | **{{RF_FPR_TM}}** |

Victim alert: {{V_PREC}} precision and {{V_REC}} recall at 1 alert per 1,000 subscriber-days; **{{V_DA_DAY1}}** of digital-arrest sessions are caught on their first day.

### Honest notes

The data is synthetic, calibrated to public TRAI, I4C and DoT figures. Standard farms are easy to spot in metadata. The numbers that matter are on the evasive rings and the hard-negative groups.
