"""Train and evaluate RingFence models.

Task A  scam-SIM risk      : LightGBM (binary) + scam-type classifier + Mondrian conformal tiers
Task B  victim-in-session  : LightGBM (binary) on candidate subscriber-days

Splits are by scam RING (no ring has SIMs in both train and test) and every
"low-and-slow" evasive ring is test-only, so the test set measures
generalisation to rings and tactics the model never saw.
"""
from __future__ import annotations

import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from . import conformal, explain, rings
from .features import SIM_FEATURES, VICTIM_FEATURES

DAY = 86_400
SEED = 7

# Feature families (for ablation). "Behavioural" is what a single SIM's own CDR shows;
# "provenance" is KYC retailer / number block / handset; "graph" is cross-SIM structure.
PROVENANCE = ["agent_acts_180d", "agent_burst_7d", "agent_new_share", "agent_same_week", "block_cohort",
              "n_imei", "imei_sim_degree_max"]
GRAPH = ["lead_overlap_max", "lead_overlap_n", "onnet_partners", "nbr_out_per_day", "nbr_sim_age",
         "nbr_lead_overlap", "nbr_imei_degree", "ring_density"]
BEHAVIOURAL = [f for f in SIM_FEATURES if f not in PROVENANCE + GRAPH]

RISK_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=20,
                   feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                   scale_pos_weight=5.0, verbose=-1, seed=SEED, deterministic=True, num_threads=2)
TYPE_PARAMS = dict(objective="multiclass", learning_rate=0.05, num_leaves=7, min_data_in_leaf=5,
                   feature_fraction=0.7, verbose=-1, seed=SEED, deterministic=True, num_threads=2)
# Few positive days (~250 in train): small trees + strong L2, chosen by 5-fold CV on train
# (grouped by subscriber, 3 seeds). The less regularised version overfit badly (CV PR-AUC ~0.2).
VICTIM_PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=7, min_data_in_leaf=50,
                     feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
                     verbose=-1, seed=SEED, deterministic=True, num_threads=2)
VICTIM_ROUNDS = 400
SCAM_TYPES = ["digital_arrest", "investment_task", "kyc_robocall", "simbox_bypass"]
LEGIT_GROUPS = ["personal", "elderly", "new_sim_legit", "field_sales_agent", "gig_delivery", "small_business",
                "registered_telemarketer", "corporate_bulk"]


def rules(X):
    """Threshold rules of the kind used today, for comparison."""
    return {
        "rule_volume_50": (X.out_per_day > 50).values,
        "rule_volume_or_new": ((X.out_per_day > 50) | ((X.sim_age_days < 90) & (X.uniq_callees_per_day > 15))).values,
    }


def cp_upper(k, n, conf=0.95):
    """Clopper-Pearson upper bound on a rate."""
    return float(beta.ppf(conf, k + 1, n - k)) if n else float("nan")


def recall_at_fpr(y, s, fpr=0.001):
    neg = np.sort(s[y == 0])
    th = neg[int(np.ceil((1 - fpr) * len(neg))) - 1]
    return float((s[y == 1] > th).mean()), float(th)


def _group_rates(flag, lab):
    out = {}
    for g in LEGIT_GROUPS:
        m = (lab.archetype.values == g)
        out[f"fpr_{g}"] = float(flag[m].mean()) if m.any() else None
    for t in SCAM_TYPES:
        m = (lab.scam_type.values == t)
        out[f"recall_{t}"] = float(flag[m].mean()) if m.any() else None
    s = lab.label_scam.values == 1
    out["recall_all"] = float(flag[s].mean())
    out["recall_evasive"] = float(flag[s & lab.evasive.values].mean())
    out["recall_non_evasive"] = float(flag[s & ~lab.evasive.values].mean())
    out["fpr_all_legit"] = float(flag[~s].mean())
    out["n_flagged_legit"] = int(flag[~s].sum())
    return out


# Signals a ring can scrub cheaply: buy SIMs from many retailers over months, one clean
# handset per SIM, scattered numbers, let SIMs "age" before use.
SCRUBBABLE = PROVENANCE + ["nbr_imei_degree", "sim_age_days"]


def evasion_augment(tr, feats, rng, copies=2):
    """Evasion-aware augmentation (EAA).

    For every training scam SIM, add copies whose scrubbable provenance features are
    replaced by those of a random legitimate SIM. The behaviour stays the same, so the
    model cannot lean only on farm artefacts that tomorrow's ring will remove.
    """
    scam = tr[tr.label_scam == 1]
    legit = tr[tr.label_scam == 0]
    cols = [c for c in SCRUBBABLE if c in feats]
    aug = []
    for _ in range(copies):
        a = scam.copy()
        donors = legit.sample(len(a), replace=True, random_state=int(rng.integers(1 << 31)))
        a[cols] = donors[cols].values
        aug.append(a)
    out = pd.concat([tr] + aug, ignore_index=True)
    w = np.r_[np.ones(len(tr)), np.full(len(out) - len(tr), 1.0 / copies)]
    return out, w


def train_risk(df, feats, rounds=400, augment=False, split="train"):
    tr = df[df.split == split] if split else df
    w = None
    if augment:
        tr, w = evasion_augment(tr, feats, np.random.default_rng(SEED))
    d = lgb.Dataset(tr[feats], tr.label_scam.values, weight=w, free_raw_data=False)
    return lgb.train(RISK_PARAMS, d, num_boost_round=rounds)


def oof_scores(df, feats, augment=True, k=5):
    """Out-of-fold risk for TRAIN SIMs (folds grouped by ring; legit SIMs are their own group)."""
    from sklearn.model_selection import GroupKFold
    tr = df[df.split == "train"].reset_index(drop=True)
    groups = np.where(tr.ring_id.values >= 0, tr.ring_id.values, 100_000 + tr.sim_idx.values)
    out = np.zeros(len(tr))
    for a, b in GroupKFold(k).split(tr, groups=groups):
        sub = tr.iloc[a].assign(split="train")
        m = train_risk(sub, feats, augment=augment)
        out[b] = m.predict(tr.iloc[b][feats])
    return pd.Series(out, index=tr.sim_idx.values)


def task_a(data_dir, out_dir):
    X = pd.read_parquet(f"{data_dir}/features_sim.parquet")
    lab = pd.read_parquet(f"{data_dir}/labels.parquet")
    subs = pd.read_parquet(f"{data_dir}/subscribers.parquet")[["sim_idx", "segment", "msisdn"]]
    df = X.merge(lab.drop(columns=["msisdn"]), on="sim_idx").merge(subs, on="sim_idx")
    te = df[df.split == "test"].reset_index(drop=True)
    cal = df[(df.split == "calib") & (df.label_scam == 0)].reset_index(drop=True)
    res = {"n_train": int((df.split == "train").sum()), "n_calib": len(cal), "n_test": len(te),
           "n_test_scam": int(te.label_scam.sum()), "n_test_evasive": int((te.label_scam & te.evasive).sum())}

    # ---------------- ablation: behavioural only vs + provenance vs full
    variants = {"behavioural": (BEHAVIOURAL, False),
                "behavioural+provenance": (BEHAVIOURAL + PROVENANCE, False),
                "full": (SIM_FEATURES, False),
                "full+EAA": (SIM_FEATURES, True)}
    models, abl = {}, {}
    y = te.label_scam.values
    ev = te.evasive.values
    for name, (feats, aug) in variants.items():
        m = train_risk(df, feats, augment=aug)
        s = m.predict(te[feats])
        sub_ev = (y == 0) | ev
        sub_ne = (y == 0) | ~ev
        r01, _ = recall_at_fpr(y, s, 0.001)
        r1, _ = recall_at_fpr(y, s, 0.01)
        abl[name] = dict(pr_auc=average_precision_score(y, s), roc_auc=roc_auc_score(y, s),
                         pr_auc_evasive=average_precision_score(y[sub_ev], s[sub_ev]),
                         pr_auc_non_evasive=average_precision_score(y[sub_ne], s[sub_ne]),
                         recall_at_fpr_0p1pct=r01, recall_at_fpr_1pct=r1,
                         recall_evasive_at_fpr_1pct=recall_at_fpr(y[sub_ev], s[sub_ev], 0.01)[0])
        models[name] = m
        te[f"score_{name}"] = s
    res["ablation"] = abl
    risk = models["full+EAA"]
    te["score"] = te["score_full+EAA"]

    # ---------------- rules
    res["rules"] = {k: _group_rates(v, te) for k, v in rules(te).items()}

    # ---------------- conformal tiers (Mondrian), fitted on held-out legit only
    cal_scores = risk.predict(cal[SIM_FEATURES])
    order = ["suspend_and_reverify", "reverify", "watchlist"]
    res["conformal"] = {}
    for scheme in ["segment", "segment_x_calling_profile"]:
        if scheme == "segment":
            g_cal, g_te = cal.segment.values, te.segment.values
        else:
            g_cal = conformal.group_key(cal.segment, cal.out_per_day, cal.new_callee_frac, cal.sim_age_days)
            g_te = conformal.group_key(te.segment, te.out_per_day, te.new_callee_frac, te.sim_age_days)
        C = conformal.fit(cal_scores, g_cal)
        tier = conformal.assign(te.score.values, g_te, C)
        tiers = {}
        for k, name in enumerate(order):
            flag = np.isin(tier, order[:k + 1])
            r = _group_rates(flag, te)
            r["alpha"] = dict(conformal.TIERS)[name]
            r["by_group"] = {}
            for g in np.unique(g_te):
                m = (g_te == g) & (y == 0)
                kk, nn = int(flag[m].sum()), int(m.sum())
                r["by_group"][str(g)] = dict(n_legit=nn, false_actions=kk, fpr=kk / max(nn, 1),
                                             fpr_ci95_upper=cp_upper(kk, nn))
            tiers[name] = r
        res["conformal"][scheme] = {"tiers": tiers, "thresholds": C["thresholds"]}
        if scheme == "segment_x_calling_profile":
            te["tier"] = tier
            te["conformal_group"] = g_te
            C_deploy = C

    # single global threshold at the same 1% budget, for contrast with Mondrian
    gth = conformal.threshold(cal_scores, 0.01)
    gflag = te.score.values > gth
    res["global_threshold_1pct"] = {**_group_rates(gflag, te), **{
        f"fpr_segment_{seg}": float(gflag[(te.segment.values == seg) & (y == 0)].mean())
        for seg in ["personal", "business", "enterprise"]}}

    # ---------------- scam-type classifier (trained on train scam SIMs)
    trs = df[(df.split == "train") & (df.label_scam == 1)]
    tmap = {t: i for i, t in enumerate(SCAM_TYPES)}
    tm = lgb.train({**TYPE_PARAMS, "num_class": len(SCAM_TYPES)},
                   lgb.Dataset(trs[SIM_FEATURES], trs.scam_type.map(tmap).values), num_boost_round=200)
    tes = te[te.label_scam == 1]
    pt = tm.predict(tes[SIM_FEATURES]).argmax(1)
    yt = tes.scam_type.map(tmap).values
    res["type_model"] = dict(accuracy=float((pt == yt).mean()), macro_f1=float(f1_score(yt, pt, average="macro")),
                             accuracy_evasive=float((pt == yt)[tes.evasive.values].mean()))
    te["pred_type"] = "none"
    te.loc[te.label_scam == 1, "pred_type"] = [SCAM_TYPES[i] for i in pt]
    allp = tm.predict(te[SIM_FEATURES]).argmax(1)
    te["pred_type_any"] = [SCAM_TYPES[i] for i in allp]

    # ---------------- reason codes for every test SIM
    rc = explain.reason_codes(risk, te[SIM_FEATURES], top=3)
    te["reasons"] = [" | ".join(r[3] for r in rr) for rr in rc]
    imp = pd.Series(risk.feature_importance("gain"), index=SIM_FEATURES).sort_values(ascending=False)
    res["top_features_gain"] = {k: float(v) for k, v in (imp / imp.sum()).head(15).items()}

    # ---------------- persist
    os.makedirs(out_dir, exist_ok=True)
    risk.save_model(f"{out_dir}/risk_model.txt")
    models["full"].save_model(f"{out_dir}/risk_model_no_eaa.txt")
    models["behavioural"].save_model(f"{out_dir}/risk_model_behavioural_only.txt")
    tm.save_model(f"{out_dir}/type_model.txt")
    conformal.save(C_deploy, f"{out_dir}/conformal_thresholds.json")
    keep = ["sim_idx", "msisdn", "segment", "archetype", "scam_type", "ring_id", "evasive", "label_scam",
            "score", "score_full", "score_behavioural", "tier", "conformal_group", "pred_type_any",
            "reasons"] + SIM_FEATURES
    te[keep].to_parquet(f"{out_dir}/test_predictions_sim.parquet", index=False)

    # risk score for EVERY SIM without label leakage: out-of-fold for train SIMs,
    # the final (train-only) model for calib/test SIMs. Feeds the victim model.
    oof = oof_scores(df, SIM_FEATURES)
    rest = df[df.split != "train"]
    allsc = pd.concat([oof, pd.Series(risk.predict(rest[SIM_FEATURES]), index=rest.sim_idx.values)])
    pd.DataFrame({"sim_idx": allsc.index, "risk": allsc.values}).to_parquet(f"{out_dir}/sim_risk_scores.parquet",
                                                                           index=False)
    return res


def victim_labels(data_dir):
    truth = pd.read_parquet(f"{data_dir}/cdr_truth.parquet")
    truth = truth[truth.session_id >= 0]
    cdr = pd.read_parquet(f"{data_dir}/cdr.parquet", columns=["call_id", "start_time", "caller_msisdn",
                                                              "callee_msisdn", "duration_s"])
    s = cdr.merge(truth, on="call_id")
    start = pd.Timestamp(cdr.start_time.min()).normalize()
    s["day"] = (s.start_time - start).dt.days
    sess = pd.read_parquet(f"{data_dir}/victim_sessions.parquet")
    s = s.merge(sess[["session_id", "victim_msisdn", "scam_type", "victim_onnet"]], on="session_id")
    s = s[s.victim_onnet]
    lab = pd.read_parquet(f"{data_dir}/labels.parquet")[["sim_idx", "msisdn"]]
    s = s.merge(lab, left_on="victim_msisdn", right_on="msisdn")
    pos = s.groupby(["sim_idx", "day"]).agg(victim_type=("scam_type", "first"),
                                             session_id=("session_id", "first")).reset_index()
    return pos


def task_b(data_dir, out_dir):
    V = pd.read_parquet(f"{data_dir}/features_victim_day.parquet")
    lab = pd.read_parquet(f"{data_dir}/labels.parquet")
    pos = victim_labels(data_dir)
    pos.to_parquet(f"{data_dir}/labels_victim_day.parquet", index=False)   # released with the dataset
    V = V.merge(lab[["sim_idx", "split", "label_scam", "archetype"]], on="sim_idx")
    V = V[V.label_scam == 0]                         # victims are ordinary subscribers
    V = V.merge(pos, on=["sim_idx", "day"], how="left")
    V["y"] = V.victim_type.notna().astype(int)
    risk = pd.read_parquet(f"{out_dir}/sim_risk_scores.parquet").merge(lab[["sim_idx", "msisdn"]], on="sim_idx")
    V["cp_risk"] = V.cp_msisdn.map(risk.set_index("msisdn").risk).fillna(-1.0)
    pos_all = pos.merge(lab[["sim_idx", "split", "label_scam"]], on="sim_idx")
    pos_all = pos_all[(pos_all.day >= 7) & (pos_all.label_scam == 0)]
    res = {"candidate_rows": len(V), "positive_rows": int(V.y.sum()),
           "candidate_filter_recall": float(len(V[V.y == 1]) / max(len(pos_all), 1)),
           "candidate_filter_recall_by_type": pos_all.merge(V[V.y == 1][["sim_idx", "day"]].assign(c=1),
                                                            on=["sim_idx", "day"], how="left").assign(
               c=lambda d: d.c.fillna(0)).groupby("victim_type").c.mean().to_dict()}
    tr = V[V.split != "test"]
    te = V[V.split == "test"].copy()
    feats = VICTIM_FEATURES + ["cp_risk"]
    m0 = lgb.train(VICTIM_PARAMS, lgb.Dataset(tr[VICTIM_FEATURES], tr.y.values), num_boost_round=VICTIM_ROUNDS)
    res["pr_auc_without_cp_risk"] = float(average_precision_score(te.y.values, m0.predict(te[VICTIM_FEATURES], raw_score=True)))
    m = lgb.train(VICTIM_PARAMS, lgb.Dataset(tr[feats], tr.y.values), num_boost_round=VICTIM_ROUNDS)
    te["score"] = m.predict(te[feats], raw_score=True)
    y, s = te.y.values, te.score.values
    res["pr_auc"] = float(average_precision_score(y, s))
    res["roc_auc"] = float(roc_auc_score(y, s))
    # baseline rule: an hour-long call with a number first seen in the last 2 days
    rule = ((te.cp_max_min >= 60) & (te.cp_first_seen_ago <= 2)).values
    res["rule_long_new_number"] = dict(precision=float(y[rule].mean()) if rule.any() else 0.0,
                                       recall=float(rule[y == 1].mean()), alerts=int(rule.sum()))
    # operating point: same number of alerts as the rule, then a 1-in-1000 budget
    n_sub_days = te.groupby("day").sim_idx.nunique().sum()
    n_test_subs = int((lab.split == "test").sum() - lab[(lab.split == "test")].label_scam.sum())
    ops = {}
    for name, k in [("same_alerts_as_rule", int(rule.sum())),
                    ("budget_1_per_1000_subscriber_days", int(round(n_test_subs * 21 / 1000)))]:
        k = max(k, 1)
        th = np.sort(s)[::-1][k - 1]
        f = s >= th
        ops[name] = dict(alerts=int(f.sum()), precision=float(y[f].mean()), recall=float(f[y == 1].mean()),
                         recall_by_type=te[f & (y == 1)].victim_type.value_counts().div(
                             te[y == 1].victim_type.value_counts()).fillna(0).to_dict(),
                         threshold=float(th))
    res["operating_points"] = ops
    res["n_test_subscriber_days"] = int(n_test_subs * 21)
    # first-day detection for digital-arrest sessions (alert on the first day of the ordeal)
    th = ops["budget_1_per_1000_subscriber_days"]["threshold"]
    da = te[(te.y == 1) & (te.victim_type == "digital_arrest")]
    if len(da):
        first = da.sort_values("day").drop_duplicates("session_id")
        res["digital_arrest_caught_on_first_day"] = float((first.score >= th).mean())
        caught = da[da.score >= th].groupby("session_id").size().index
        res["digital_arrest_sessions_caught_any_day"] = float(len(caught) / da.session_id.nunique())
    imp = pd.Series(m.feature_importance("gain"), index=feats).sort_values(ascending=False)
    res["top_features_gain"] = {k: float(v) for k, v in (imp / imp.sum()).head(10).items()}
    m.save_model(f"{out_dir}/victim_model.txt")
    with open(f"{out_dir}/victim_threshold.json", "w", encoding="utf-8") as f:
        json.dump({"threshold_raw_score": th, "budget": "1 alert per 1,000 subscriber-days",
                   "features": feats}, f, indent=2)
    te.to_parquet(f"{out_dir}/test_predictions_victim.parquet", index=False)
    return res


def task_rings(data_dir, out_dir):
    """Group test SIMs flagged at 'reverify' or above into candidate rings."""
    te = pd.read_parquet(f"{out_dir}/test_predictions_sim.parquet")
    lab = pd.read_parquet(f"{data_dir}/labels.parquet")
    subs = pd.read_parquet(f"{data_dir}/subscribers.parquet")
    flagged = te[te.tier.isin(["suspend_and_reverify", "reverify"])].msisdn.values
    cdr = pd.read_parquet(f"{data_dir}/cdr.parquet", columns=["start_time", "caller_msisdn", "callee_msisdn",
                                                              "caller_imei", "callee_imei"])
    cdr = cdr[cdr.caller_msisdn.isin(flagged) | cdr.callee_msisdn.isin(flagged)]
    cl, E = rings.discover(cdr, subs, flagged)
    cl.to_parquet(f"{out_dir}/test_rings.parquet", index=False)
    E.to_parquet(f"{out_dir}/test_ring_edges.parquet", index=False)
    r = rings.evaluate(cl, lab)
    r["edge_counts"] = E.edge.value_counts().to_dict()
    ev = lab[(lab.split == "test") & lab.evasive]
    d = cl.merge(lab, on="msisdn")
    r["evasive_rings_found"] = int(d[(d.cluster >= 0) & d.evasive].ring_id.nunique())
    r["evasive_rings_total"] = int(ev.ring_id.nunique())
    return r


def run(data_dir="data", out_dir="artifacts"):
    os.makedirs(out_dir, exist_ok=True)
    res = {"task_a_scam_sim": task_a(data_dir, out_dir), "task_b_victim_alert": task_b(data_dir, out_dir)}
    res["ring_discovery"] = task_rings(data_dir, out_dir)
    with open(f"{out_dir}/metrics.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, default=float)
    json.dump({"sim_features": SIM_FEATURES, "victim_features": VICTIM_FEATURES,
               "families": {"behavioural": BEHAVIOURAL, "provenance": PROVENANCE, "graph": GRAPH}},
              open(f"{out_dir}/feature_spec.json", "w", encoding="utf-8"), indent=2)
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="artifacts")
    a = ap.parse_args()
    r = run(a.data, a.out)
    print(json.dumps(r, indent=2, default=float))
