"""End-to-end scoring for new CDR batches.

    from ringfence.inference import RingFence
    rf = RingFence("artifacts")
    sims = rf.score_sims(cdr, subscribers, daily_usage, cells)
    alerts = rf.victim_alerts(cdr, subscribers, sims)

Input schemas are documented in docs/DATASHEET.md (same as the released dataset).
"""
from __future__ import annotations

import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import conformal, explain, features, rings

SCAM_TYPES = ["digital_arrest", "investment_task", "kyc_robocall", "simbox_bypass"]
ACTION = {
    "suspend_and_reverify": "Bar outgoing calls until KYC re-verification",
    "reverify": "Send for KYC re-verification",
    "watchlist": "Monitor; no customer impact",
    "none": "No action",
}


class RingFence:
    def __init__(self, model_dir="artifacts"):
        self.dir = model_dir
        self.risk = lgb.Booster(model_file=os.path.join(model_dir, "risk_model.txt"))
        self.type = lgb.Booster(model_file=os.path.join(model_dir, "type_model.txt"))
        self.victim = lgb.Booster(model_file=os.path.join(model_dir, "victim_model.txt"))
        self.cal = conformal.load(os.path.join(model_dir, "conformal_thresholds.json"))
        with open(os.path.join(model_dir, "victim_threshold.json"), encoding="utf-8") as f:
            vt = json.load(f)
        self.victim_th = vt["threshold_raw_score"]
        self.victim_feats = vt["features"]

    # ------------------------------------------------------------------ Task A
    def score_sims(self, cdr, subs, du=None, cells=None, reasons=True):
        if du is None:
            du = pd.DataFrame(columns=["sim_idx", "day", "data_mb", "sms_out", "sms_in", "recharge_inr"])
        if cells is None:
            ids = pd.unique(pd.concat([cdr.caller_cell, cdr.callee_cell]))
            cells = pd.DataFrame({"cell_id": ids[ids >= 0], "x_km": 0.0, "y_km": 0.0, "region": "NA"})
        subs = subs.reset_index(drop=True).copy()
        if "sim_idx" not in subs:
            subs["sim_idx"] = np.arange(len(subs))
        X = features.build_sim_features(cdr, subs, du, cells)
        F = X[features.SIM_FEATURES]
        out = subs[["sim_idx", "msisdn", "segment"]].copy()
        out["risk"] = self.risk.predict(F)
        out["group"] = conformal.group_key(subs.segment.values, X.out_per_day.values, X.new_callee_frac.values,
                                           X.sim_age_days.values)
        out["tier"] = conformal.assign(out.risk.values, out.group.values, self.cal)
        out["action"] = out.tier.map(ACTION)
        out["likely_type"] = [SCAM_TYPES[i] for i in self.type.predict(F).argmax(1)]
        out.loc[out.tier == "none", "likely_type"] = ""
        if reasons:
            rc = explain.reason_codes(self.risk, F, top=3)
            out["reasons"] = [" | ".join(r[3] for r in rr) for rr in rc]
        return out.join(X.drop(columns=["sim_idx"]))

    def rings(self, cdr, subs, sim_scores, tiers=("suspend_and_reverify", "reverify")):
        flagged = sim_scores[sim_scores.tier.isin(tiers)].msisdn.values
        return rings.discover(cdr, subs, flagged)

    # ------------------------------------------------------------------ Task B
    def victim_alerts(self, cdr, subs, sim_scores=None, top=None):
        subs = subs.reset_index(drop=True).copy()
        if "sim_idx" not in subs:
            subs["sim_idx"] = np.arange(len(subs))
        exclude = None
        if sim_scores is not None:      # do not raise victim alerts on SIMs we already suspect
            bad = set(sim_scores[sim_scores.tier.isin(["suspend_and_reverify", "reverify"])].msisdn)
            exclude = subs.msisdn.isin(bad).values
        V = features.build_victim_features(cdr, subs, exclude=exclude)
        risk = sim_scores.set_index("msisdn").risk if sim_scores is not None else pd.Series(dtype=float)
        V["cp_risk"] = V.cp_msisdn.map(risk).fillna(-1.0)
        V["score"] = self.victim.predict(V[self.victim_feats], raw_score=True)
        V["alert"] = V.score >= self.victim_th
        V = V.merge(subs[["sim_idx", "msisdn"]], on="sim_idx")
        V = V.sort_values("score", ascending=False)
        return V.head(top) if top else V
