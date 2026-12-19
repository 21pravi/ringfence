"""Segment-wise (Mondrian) split-conformal thresholds for action tiers.

For each subscriber segment s and tier alpha, the threshold is the
ceil((n_s + 1)(1 - alpha))-th smallest risk score among n_s held-out LEGIT
subscribers of that segment. If test legit subscribers are exchangeable with
the calibration ones, then for every segment

    P(legit subscriber is placed in this tier or above) <= alpha.

That is a per-segment false-action guarantee: gig riders, shops and enterprise
lines each get their own bound instead of sharing one global FPR that the
majority segment dominates. When a segment is too small for a given alpha the
threshold is +inf (the tier is never auto-triggered there) - a conservative,
honest fallback.
"""
from __future__ import annotations

import json
import math

import numpy as np

TIERS = [  # (name, alpha) from most to least severe
    ("suspend_and_reverify", 0.002),
    ("reverify", 0.01),
    ("watchlist", 0.05),
]


def group_key(segment, out_per_day, new_callee_frac, sim_age_days=None):
    """Mondrian group = declared segment x observable calling profile.

    Profiles (first match wins), all from data the operator already has - never labels:
      cold_caller  >= 15 calls/day and >= half to one-off numbers (riders, sales agents)
      new_sim      SIM younger than 90 days when traffic started
      low_volume   < 3 outgoing calls/day (often older users)
      regular      everyone else
    Each group gets its own false-action guarantee, so no minority profile is judged
    against the quiet majority's score distribution.
    """
    seg = np.asarray(segment).astype(str)
    opd = np.asarray(out_per_day, float)
    cold = (opd >= 15) & (np.asarray(new_callee_frac) >= 0.5)
    new = np.zeros(len(seg), bool) if sim_age_days is None else (np.asarray(sim_age_days) < 90)
    low = opd < 3
    prof = np.where(cold, "cold_caller", np.where(new, "new_sim", np.where(low, "low_volume", "regular")))
    return np.char.add(np.char.add(seg, "|"), prof.astype(str))


def threshold(scores, alpha):
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    return float("inf") if k > n else float(s[k - 1])


def fit(scores, segments, tiers=TIERS):
    scores, segments = np.asarray(scores), np.asarray(segments)
    table = {}
    for seg in np.unique(segments):
        m = segments == seg
        table[str(seg)] = {name: threshold(scores[m], a) for name, a in tiers}
        table[str(seg)]["n_calib"] = int(m.sum())
    return {"tiers": [{"name": n, "alpha": a} for n, a in tiers], "thresholds": table}


def assign(scores, segments, cal):
    out = np.full(len(scores), "none", dtype=object)
    for i, (s, seg) in enumerate(zip(scores, segments)):
        th = cal["thresholds"].get(str(seg))
        if th is None:  # unseen segment: use the most conservative thresholds available
            th = {t["name"]: max(v[t["name"]] for v in cal["thresholds"].values()) for t in cal["tiers"]}
        for t in cal["tiers"]:
            if s > th[t["name"]]:
                out[i] = t["name"]
                break
    return out


def save(cal, path):
    def enc(x):
        return "inf" if isinstance(x, float) and math.isinf(x) else x
    c = {"tiers": cal["tiers"],
         "thresholds": {k: {kk: enc(vv) for kk, vv in v.items()} for k, v in cal["thresholds"].items()}}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(c, f, indent=2)


def load(path):
    with open(path, encoding="utf-8") as f:
        c = json.load(f)
    for v in c["thresholds"].values():
        for k in list(v):
            if v[k] == "inf":
                v[k] = float("inf")
    return c
