import os

import pandas as pd
import pytest

from ringfence import features as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "artifacts")


@pytest.mark.skipif(not os.path.exists(f"{ART}/risk_model.txt"), reason="run `make train` first")
def test_inference_on_unseen_world(medium_world):
    small_world = medium_world
    from ringfence.inference import RingFence
    rf = RingFence(ART)
    cdr, subs, du, cells = F.load(small_world)
    s = rf.score_sims(cdr, subs, du, cells)
    lab = pd.read_parquet(f"{small_world}/labels.parquet")
    s = s.merge(lab[["msisdn", "label_scam"]], on="msisdn")
    flag = s.tier.isin(["suspend_and_reverify", "reverify"])
    assert flag[s.label_scam == 1].mean() > 0.9          # catches scam SIMs in a network it never saw
    assert flag[s.label_scam == 0].mean() < 0.03         # without acting on many legit users
    assert s.loc[flag, "reasons"].str.len().gt(0).all()
    cl, _ = rf.rings(cdr, subs, s)
    assert (cl.cluster >= 0).any()
    va = rf.victim_alerts(cdr, subs, s)
    assert {"score", "alert", "msisdn"} <= set(va.columns)


@pytest.mark.skipif(not os.path.exists(f"{ART}/metrics.json"), reason="run `make train` first")
def test_headline_metrics_hold():
    import json
    m = json.load(open(f"{ART}/metrics.json"))
    a = m["task_a_scam_sim"]
    assert a["ablation"]["full+EAA"]["pr_auc_evasive"] > a["ablation"]["full"]["pr_auc_evasive"]
    rv = a["conformal"]["segment_x_calling_profile"]["tiers"]["reverify"]
    for g in ["gig_delivery", "registered_telemarketer", "field_sales_agent", "elderly"]:
        assert rv[f"fpr_{g}"] < 0.03
