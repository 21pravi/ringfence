"""Score a network with the released RingFence models.

    pip install lightgbm pandas pyarrow scipy numpy
    python example.py --data path/to/ringfence-cdr-in/data
"""
import argparse

import pandas as pd

from ringfence import features as F
from ringfence.inference import RingFence

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="folder with cdr / subscribers / daily_usage / cells parquet files")
a = ap.parse_args()

cdr, subs, du, cells = F.load(a.data)
rf = RingFence(".")                       # folder holding the model files from this repo
sims = rf.score_sims(cdr, subs, du, cells)
print(sims.tier.value_counts())
print(sims[sims.tier != "none"].sort_values("risk", ascending=False)
      [["msisdn", "risk", "tier", "likely_type", "reasons"]].head(10).to_string())

clusters, edges = rf.rings(cdr, subs, sims)
print("candidate rings:", clusters[clusters.cluster >= 0].cluster.nunique())

alerts = rf.victim_alerts(cdr[["start_time", "caller_msisdn", "callee_msisdn", "duration_s", "answered"]], subs, sims)
print("victim alerts:", int(alerts.alert.sum()))
