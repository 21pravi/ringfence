"""Score a completely independent simulated network (new seed, different size) with the trained models.

This checks that the models are not memorising the training world: population-level
features (retailer bursts, number blocks, lead overlaps) all change with the network.
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from ringfence import features as F
from ringfence.inference import RingFence
from ringfence.simulate import generate

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=2027)
ap.add_argument("--scale", type=float, default=0.25)
ap.add_argument("--out", default="/tmp/ringfence_transfer")
ap.add_argument("--models", default="artifacts")
a = ap.parse_args()

generate(a.out, seed=a.seed, scale=a.scale, verbose=False)
cdr, subs, du, cells = F.load(a.out)
lab = pd.read_parquet(f"{a.out}/labels.parquet")
rf = RingFence(a.models)
s = rf.score_sims(cdr, subs, du, cells).merge(
    lab[["msisdn", "label_scam", "scam_type", "evasive", "archetype"]], on="msisdn")
flag = s.tier.isin(["suspend_and_reverify", "reverify"]).values
y = s.label_scam.values
res = {"seed": a.seed, "scale": a.scale, "n_sims": len(s), "n_scam": int(y.sum()),
       "pr_auc": float(average_precision_score(y, s.risk)),
       "reverify_or_above": {"recall": float(flag[y == 1].mean()), "fpr_legit": float(flag[y == 0].mean()),
                             "recall_evasive": float(flag[(y == 1) & s.evasive.values].mean()),
                             "fpr_by_archetype": s[y == 0].assign(f=flag[y == 0]).groupby("archetype").f.mean().round(4).to_dict()}}
cdr_v = cdr[["start_time", "caller_msisdn", "callee_msisdn", "duration_s", "answered"]]
va = rf.victim_alerts(cdr_v, subs, s)
vs = pd.read_parquet(f"{a.out}/victim_sessions.parquet")
vs = vs[vs.victim_onnet]
al = va[va.alert]
res["victim_alerts"] = {"alerts": int(len(al)), "alerts_on_true_victims": int(al.msisdn.isin(vs.victim_msisdn).sum()),
                        "victims": int(vs.victim_msisdn.nunique()),
                        "victims_alerted": int(al[al.msisdn.isin(vs.victim_msisdn)].msisdn.nunique()),
                        "subscriber_days": int((y == 0).sum() * 21)}
print(json.dumps(res, indent=2))
json.dump(res, open(f"{a.models}/transfer_metrics.json", "w", encoding="utf-8"), indent=2)
