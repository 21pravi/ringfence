"""Plain-language reason codes from LightGBM per-feature contributions (TreeSHAP)."""
from __future__ import annotations

import numpy as np
import pandas as pd

TEMPLATES = {
    "out_per_day": "places {v:.0f} outgoing calls per active day",
    "max_out_day": "peaked at {v:.0f} outgoing calls in one day",
    "uniq_callees_per_day": "calls {v:.0f} different numbers per day",
    "new_callee_frac": "dials a number it has not called before on {p:.0%} of outgoing calls",
    "repeat_callee_frac": "only {p:.0%} of the people it calls are called twice",
    "reciprocity": "only {p:.0%} of numbers it calls ever call back",
    "out_in_ratio": "makes {v:.0f}x more calls than it receives",
    "ans_rate_out": "only {p:.0%} of its outgoing calls are answered",
    "frac_short_out": "{p:.0%} of answered calls end within 20 seconds",
    "med_dur_out": "median answered call lasts {v:.0f}s",
    "long_calls_30m": "{v:.0f} calls longer than 30 minutes",
    "max_dur_out": "longest outgoing call lasted {m:.0f} minutes",
    "gap_cv": "machine-like regular gaps between calls (CV {v:.2f})",
    "gap_median_s": "median gap between calls is {v:.0f}s",
    "seq_callee_frac": "{p:.0%} of calls dial consecutive numbers (number sweeping)",
    "sim_age_days": "SIM was {v:.0f} days old when traffic started",
    "imei_sim_degree_max": "its handset has carried {v:.0f} different SIMs",
    "n_imei": "moved across {v:.0f} handsets in the window",
    "agent_same_week": "{v:.0f} other SIMs activated by the same retailer within 3 days",
    "agent_burst_7d": "its KYC retailer activated {v:.0f} SIMs in a single week",
    "agent_new_share": "{p:.0%} of its KYC retailer's base was activated in the last 6 months",
    "agent_acts_180d": "its KYC retailer activated {v:.0f} SIMs in 180 days",
    "block_cohort": "{v:.0f} neighbouring numbers activated in the same week (bulk block)",
    "lead_overlap_max": "shares {p:.0%} of its call list with another SIM (shared lead list)",
    "lead_overlap_n": "overlaps call lists with {v:.0f} other SIMs",
    "ring_density": "its on-net contacts mostly call each other ({p:.0%} closed triangles)",
    "nbr_imei_degree": "the SIMs it talks to sit on shared handsets (avg {v:.1f} SIMs/handset)",
    "nbr_sim_age": "the SIMs it talks to are on average {v:.0f} days old",
    "nbr_out_per_day": "its on-net contacts place {v:.0f} calls/day on average",
    "sms_out_per_day": "sends {v:.0f} SMS per day",
    "data_mb_per_day": "uses {v:.0f} MB of data per day",
    "recharges": "{v:.0f} recharges in 28 days",
    "recharge_mean_inr": "average recharge of Rs {v:.0f}",
    "n_cells": "seen on {v:.0f} cell sites",
    "top_cell_frac": "{p:.0%} of activity from a single cell site",
    "gyration_km": "moves within a {v:.1f} km radius",
    "night_frac": "{p:.0%} of calls between midnight and 6am",
    "hour_entropy": "calling-hour spread (entropy {v:.2f})",
    "weekend_ratio": "weekend/weekday call ratio {v:.2f}",
    "offnet_callee_frac": "{p:.0%} of calls go to other operators",
    "in_per_day": "receives {v:.1f} calls per day",
    "uniq_callers_per_day": "{v:.1f} different callers per day",
    "onnet_partners": "talks to {v:.0f} on-net subscribers",
    "p90_dur_out": "90th-percentile call lasts {v:.0f}s",
    "frac_long_out": "{p:.0%} of answered calls exceed 20 minutes",
    "med_dur_in": "median incoming call {v:.0f}s",
    "office_frac": "{p:.0%} of calls in office hours",
    "nbr_lead_overlap": "its contacts share call lists with others ({v:.2f})",
    "active_days": "active on {v:.0f} of the 28 days",
}


def describe(feature, value):
    t = TEMPLATES.get(feature)
    if t is None:
        return f"{feature} = {value:.3g}"
    return t.format(v=value, p=value, m=value / 60.0)


def reason_codes(model, X: pd.DataFrame, top=3):
    """Return list[list[(feature, value, contribution, text)]] pushing each row toward 'scam'."""
    contrib = model.predict(X, pred_contrib=True)[:, :-1]
    out = []
    for i in range(len(X)):
        order = np.argsort(-contrib[i])
        rows = []
        for j in order[:top]:
            if contrib[i, j] <= 0:
                break
            f = X.columns[j]
            v = float(X.iat[i, j])
            rows.append((f, v, float(contrib[i, j]), describe(f, v)))
        out.append(rows)
    return out
