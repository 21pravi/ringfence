"""Feature engineering from raw CDR + profile tables.

Two feature sets:

* `build_sim_features`   one row per on-net SIM (Task A: scam-SIM risk)
* `build_victim_features` one row per (subscriber, day) candidate (Task B: victim-in-session alert)

Everything here uses only data an operator already holds. No labels are read,
so the same code runs on a real operator's CDR export with the same schema.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

DAY = 86_400

SIM_FEATURES = [
    # activity & profile
    "active_days", "sim_age_days", "plan_postpaid", "registered_telemarketer", "segment_business",
    "segment_enterprise",
    # volume
    "out_per_day", "in_per_day", "max_out_day", "out_in_ratio", "uniq_callees_per_day",
    "uniq_callers_per_day", "new_callee_frac", "repeat_callee_frac", "reciprocity",
    # duration
    "ans_rate_out", "med_dur_out", "p90_dur_out", "frac_short_out", "frac_long_out", "max_dur_out",
    "med_dur_in", "long_calls_30m",
    # time
    "night_frac", "office_frac", "hour_entropy", "weekend_ratio", "gap_cv", "gap_median_s",
    # numbering
    "seq_callee_frac", "offnet_callee_frac",
    # mobility & device
    "n_cells", "top_cell_frac", "gyration_km", "n_imei", "imei_sim_degree_max",
    # usage
    "data_mb_per_day", "sms_out_per_day", "sms_in_per_day", "recharges", "recharge_mean_inr",
    # KYC / numbering provenance
    "agent_acts_180d", "agent_burst_7d", "agent_new_share", "agent_same_week", "block_cohort",
    # graph
    "lead_overlap_max", "lead_overlap_n", "onnet_partners", "nbr_out_per_day", "nbr_sim_age",
    "nbr_lead_overlap", "nbr_imei_degree", "ring_density",
]


def _entropy(counts):
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


CDR_COLS = ["start_time", "caller_msisdn", "callee_msisdn", "duration_s", "answered",
            "caller_cell", "callee_cell", "caller_imei", "callee_imei"]


def load(data_dir):
    cdr = pd.read_parquet(f"{data_dir}/cdr.parquet", columns=CDR_COLS)
    subs = pd.read_parquet(f"{data_dir}/subscribers.parquet")
    du = pd.read_parquet(f"{data_dir}/daily_usage.parquet")
    cells = pd.read_parquet(f"{data_dir}/cells.parquet")
    return cdr, subs, du, cells


def _prep(cdr, subs):
    start = pd.Timestamp(cdr.start_time.min()).normalize()
    t = (pd.to_datetime(cdr.start_time) - start).dt.total_seconds().values.astype(np.int64)
    idx = pd.Index(subs.msisdn.values.astype(np.int64))
    c_idx = idx.get_indexer(cdr.caller_msisdn.values)
    e_idx = idx.get_indexer(cdr.callee_msisdn.values)
    act_day = (pd.to_datetime(subs.activation_date) - start).dt.days.values
    return start, t, c_idx, e_idx, act_day


def party_view(cdr, subs, light=False):
    """Each call seen from each on-net party: (sim, counterparty, t, day, dur, answered, out?, cell, imei)."""
    start, t, c_idx, e_idx, act_day = _prep(cdr, subs)
    o = c_idx >= 0
    i = e_idx >= 0
    if light:
        pv = pd.DataFrame({
            "sim": np.concatenate([c_idx[o], e_idx[i]]).astype(np.int32),
            "cp": np.concatenate([cdr.callee_msisdn.values[o], cdr.caller_msisdn.values[i]]),
            "t": np.concatenate([t[o], t[i]]).astype(np.int32),
            "dur": np.concatenate([cdr.duration_s.values[o], cdr.duration_s.values[i]]).astype(np.int32),
            "ans": np.concatenate([cdr.answered.values[o], cdr.answered.values[i]]),
            "out": np.concatenate([np.ones(o.sum(), bool), np.zeros(i.sum(), bool)]),
        })
        pv["day"] = (pv.t // DAY).astype(np.int16)
        return pv, start, act_day
    pv = pd.DataFrame({
        "sim": np.concatenate([c_idx[o], e_idx[i]]).astype(np.int32),
        "cp": np.concatenate([cdr.callee_msisdn.values[o], cdr.caller_msisdn.values[i]]),
        "t": np.concatenate([t[o], t[i]]),
        "dur": np.concatenate([cdr.duration_s.values[o], cdr.duration_s.values[i]]).astype(np.int32),
        "ans": np.concatenate([cdr.answered.values[o], cdr.answered.values[i]]),
        "out": np.concatenate([np.ones(o.sum(), bool), np.zeros(i.sum(), bool)]),
        "cell": np.concatenate([cdr.caller_cell.values[o], cdr.callee_cell.values[i]]).astype(np.int32),
        "imei": np.concatenate([cdr.caller_imei.values[o], cdr.callee_imei.values[i]]),
    })
    pv["day"] = (pv.t // DAY).astype(np.int16)
    pv["hour"] = ((pv.t % DAY) // 3600).astype(np.int8)
    return pv, start, act_day


# =============================================================================== Task A
def build_sim_features(cdr, subs, du, cells, verbose=False):
    subs = subs.reset_index(drop=True)
    n = len(subs)
    pv, start, act_day = party_view(cdr, subs)
    n_days = int(pv.day.max()) + 1
    F = pd.DataFrame(index=np.arange(n))
    F["sim_idx"] = subs.sim_idx.values if "sim_idx" in subs else np.arange(n)

    out = pv[pv.out]
    inc = pv[~pv.out]
    active_days = pv.groupby("sim").day.nunique()
    du_days = du.groupby("sim_idx").day.nunique() if len(du) else pd.Series(dtype=float)
    F["active_days"] = np.maximum(active_days.reindex(F.index).fillna(0).values,
                                  du_days.reindex(F.sim_idx).fillna(0).values)
    first_day = pv.groupby("sim").day.min().reindex(F.index).fillna(0).values
    F["sim_age_days"] = first_day - act_day
    F["plan_postpaid"] = (subs.plan.values == "postpaid").astype(int)
    F["registered_telemarketer"] = subs.registered_telemarketer.values.astype(int)
    F["segment_business"] = (subs.segment.values == "business").astype(int)
    F["segment_enterprise"] = (subs.segment.values == "enterprise").astype(int)
    ad = np.maximum(F.active_days.values, 1)

    # ---- volume
    n_out = out.groupby("sim").size().reindex(F.index).fillna(0).values
    n_in = inc.groupby("sim").size().reindex(F.index).fillna(0).values
    F["out_per_day"] = n_out / ad
    F["in_per_day"] = n_in / ad
    F["max_out_day"] = out.groupby(["sim", "day"]).size().groupby("sim").max().reindex(F.index).fillna(0).values
    F["out_in_ratio"] = n_out / (n_in + 1)
    oc = out.groupby(["sim", "cp"]).size()
    uniq_callees = oc.groupby("sim").size().reindex(F.index).fillna(0).values
    F["uniq_callees_per_day"] = uniq_callees / ad
    ic = inc.groupby(["sim", "cp"]).size()
    F["uniq_callers_per_day"] = ic.groupby("sim").size().reindex(F.index).fillna(0).values / ad
    F["new_callee_frac"] = uniq_callees / np.maximum(n_out, 1)
    F["repeat_callee_frac"] = (oc >= 2).groupby("sim").mean().reindex(F.index).fillna(0).values
    ko = (oc.index.get_level_values(0).values.astype(np.int64) << 35) | oc.index.get_level_values(1).values
    ki = (ic.index.get_level_values(0).values.astype(np.int64) << 35) | ic.index.get_level_values(1).values
    both = np.intersect1d(ko, ki, assume_unique=True) >> 35
    recip = pd.Series(both).value_counts()
    F["reciprocity"] = recip.reindex(F.index).fillna(0).values / np.maximum(uniq_callees, 1)
    del ko, ki, both

    # ---- durations
    g = out.groupby("sim")
    F["ans_rate_out"] = g.ans.mean().reindex(F.index).fillna(0).values
    oa = out[out.ans]
    ga = oa.groupby("sim").dur
    F["med_dur_out"] = ga.median().reindex(F.index).fillna(0).values
    F["p90_dur_out"] = ga.quantile(0.9).reindex(F.index).fillna(0).values
    F["frac_short_out"] = (oa.dur < 20).groupby(oa.sim).mean().reindex(F.index).fillna(0).values
    F["frac_long_out"] = (oa.dur > 1200).groupby(oa.sim).mean().reindex(F.index).fillna(0).values
    F["max_dur_out"] = ga.max().reindex(F.index).fillna(0).values
    ia = inc[inc.ans]
    F["med_dur_in"] = ia.groupby("sim").dur.median().reindex(F.index).fillna(0).values
    pa = pv[pv.ans & (pv.dur >= 1800)]
    F["long_calls_30m"] = pa.groupby("sim").size().reindex(F.index).fillna(0).values

    # ---- time of day / regularity
    F["night_frac"] = (out.hour < 6).groupby(out.sim).mean().reindex(F.index).fillna(0).values
    F["office_frac"] = out.hour.between(10, 17).groupby(out.sim).mean().reindex(F.index).fillna(0).values
    hc = out.groupby(["sim", "hour"]).size().unstack(fill_value=0)
    ent = pd.Series([_entropy(r) for r in hc.values], index=hc.index)
    F["hour_entropy"] = ent.reindex(F.index).fillna(0).values
    wk = ((start.dayofweek + out.day.values) % 7) >= 5
    days_arr = np.arange(n_days)
    n_we = max(int((((start.dayofweek + days_arr) % 7) >= 5).sum()), 1)
    n_wd = max(n_days - n_we, 1)
    we_rate = pd.Series(wk, index=out.index).groupby(out.sim).sum() / n_we
    wd_rate = pd.Series(~wk, index=out.index).groupby(out.sim).sum() / n_wd
    F["weekend_ratio"] = (we_rate / (wd_rate + 1e-3)).reindex(F.index).fillna(0).values
    os_ = out.sort_values(["sim", "t"])
    gap = np.diff(os_.t.values, prepend=0).astype(float)
    same = np.r_[False, (os_.sim.values[1:] == os_.sim.values[:-1]) & (os_.day.values[1:] == os_.day.values[:-1])]
    gdf = pd.DataFrame({"sim": os_.sim.values[same], "gap": gap[same]})
    gg = gdf.groupby("sim").gap
    F["gap_cv"] = (gg.std() / (gg.mean() + 1)).reindex(F.index).fillna(0).values
    F["gap_median_s"] = gg.median().reindex(F.index).fillna(DAY).values

    # ---- numbering patterns
    seq_same = np.r_[False, os_.sim.values[1:] == os_.sim.values[:-1]]
    dnum = np.abs(np.diff(os_.cp.values, prepend=0))
    seq = seq_same & (dnum <= 10) & (dnum > 0)
    F["seq_callee_frac"] = pd.Series(seq, index=os_.index).groupby(os_.sim.values).mean().reindex(F.index).fillna(0).values
    off = pd.Series(pd.Index(subs.msisdn.values.astype(np.int64)).get_indexer(out.cp.values) < 0, index=out.index)
    F["offnet_callee_frac"] = off.groupby(out.sim).mean().reindex(F.index).fillna(0).values

    # ---- mobility
    cell_xy = cells.set_index("cell_id")[["x_km", "y_km"]]
    pc = pv[pv.cell >= 0]
    cc = pc.groupby(["sim", "cell"]).size().rename("n").reset_index()
    F["n_cells"] = cc.groupby("sim").size().reindex(F.index).fillna(0).values
    F["top_cell_frac"] = (cc.groupby("sim").n.max() / cc.groupby("sim").n.sum()).reindex(F.index).fillna(1).values
    cc = cc.join(cell_xy, on="cell")
    cc["wx"] = cc.n * cc.x_km; cc["wy"] = cc.n * cc.y_km
    s = cc.groupby("sim")[["n", "wx", "wy"]].sum()
    cc = cc.join((s.wx / s.n).rename("mx"), on="sim").join((s.wy / s.n).rename("my"), on="sim")
    cc["d2"] = cc.n * ((cc.x_km - cc.mx) ** 2 + (cc.y_km - cc.my) ** 2)
    F["gyration_km"] = np.sqrt(cc.groupby("sim").d2.sum() / s.n).reindex(F.index).fillna(0).values

    # ---- handset sharing
    pi = pv[pv.imei >= 0][["sim", "imei"]].drop_duplicates()
    F["n_imei"] = pi.groupby("sim").size().reindex(F.index).fillna(0).values
    deg = pi.groupby("imei").sim.nunique()
    pi = pi.join(deg.rename("deg"), on="imei")
    F["imei_sim_degree_max"] = pi.groupby("sim").deg.max().reindex(F.index).fillna(0).values

    # ---- usage
    if len(du):
        ug = du.groupby("sim_idx")
        div = np.maximum(F.active_days.values, 1)
        F["data_mb_per_day"] = ug.data_mb.sum().reindex(F.sim_idx).fillna(0).values / div
        F["sms_out_per_day"] = ug.sms_out.sum().reindex(F.sim_idx).fillna(0).values / div
        F["sms_in_per_day"] = ug.sms_in.sum().reindex(F.sim_idx).fillna(0).values / div
        r = du[du.recharge_inr > 0].groupby("sim_idx").recharge_inr
        F["recharges"] = r.size().reindex(F.sim_idx).fillna(0).values
        F["recharge_mean_inr"] = r.mean().reindex(F.sim_idx).fillna(0).values
    else:
        for c in ["data_mb_per_day", "sms_out_per_day", "sms_in_per_day", "recharges", "recharge_mean_inr"]:
            F[c] = 0.0

    # ---- KYC agent & number-block provenance
    ag = pd.DataFrame({"agent": subs.pos_agent_id.values, "act": act_day})
    recent = ag[ag.act >= -180]
    F["agent_acts_180d"] = recent.groupby("agent").size().reindex(ag.agent).fillna(0).values
    burst = {}
    for a, grp in recent.groupby("agent"):
        d = np.sort(grp.act.values)
        j = np.searchsorted(d, d + 7, side="right")
        burst[a] = int((j - np.arange(len(d))).max())
    F["agent_burst_7d"] = ag.agent.map(burst).fillna(0).values
    F["agent_new_share"] = (ag.act >= -180).groupby(ag.agent).mean().reindex(ag.agent).values
    F["agent_same_week"] = _same_window_count(ag.agent.values, act_day, 3)
    F["block_cohort"] = _block_cohort(subs.msisdn.values.astype(np.int64), act_day)

    # ---- graph: lead-list overlap between high-fanout SIMs
    lo_max, lo_n = _lead_overlap(oc, n)
    F["lead_overlap_max"] = lo_max
    F["lead_overlap_n"] = lo_n
    # on-net SIM-SIM call graph (SIGN-style 1-hop propagation of a few base features)
    on = pv[pv.out]
    tgt = pd.Index(subs.msisdn.values.astype(np.int64)).get_indexer(on.cp.values)
    m = tgt >= 0
    A = sp.coo_matrix((np.ones(m.sum()), (on.sim.values[m], tgt[m])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    A.setdiag(0); A.eliminate_zeros()
    deg_on = np.asarray(A.sum(1)).ravel()
    F["onnet_partners"] = deg_on
    Dinv = sp.diags(1.0 / np.maximum(deg_on, 1))
    base = np.c_[np.log1p(F.out_per_day.values), np.clip(F.sim_age_days.values, -30, 3650),
                 F.lead_overlap_max.values, F.imei_sim_degree_max.values]
    prop = Dinv @ A @ base
    F["nbr_out_per_day"] = np.expm1(prop[:, 0])
    F["nbr_sim_age"] = np.where(deg_on > 0, prop[:, 1], -1)
    F["nbr_lead_overlap"] = prop[:, 2]
    F["nbr_imei_degree"] = prop[:, 3]
    # local clustering among on-net partners: ring-mates call each other
    A = A.tocsr()
    tri = np.zeros(n)
    for lo in range(0, n, 1500):
        blk = A[lo:lo + 1500]
        tri[lo:lo + 1500] = np.asarray((blk @ A).multiply(blk).sum(1)).ravel() / 2
    F["ring_density"] = np.where(deg_on >= 2, tri / np.maximum(deg_on * (deg_on - 1) / 2, 1), 0)

    F = F.fillna(0)
    return F[["sim_idx"] + SIM_FEATURES]


def _same_window_count(agent, act, w):
    out = np.zeros(len(agent), np.int64)
    df = pd.DataFrame({"a": agent, "d": act, "i": np.arange(len(agent))})
    for _, g in df.groupby("a"):
        d = g.d.values
        o = np.argsort(d)
        ds = d[o]
        lo = np.searchsorted(ds, ds - w, "left")
        hi = np.searchsorted(ds, ds + w, "right")
        out[g.i.values[o]] = hi - lo - 1
    return out


def _block_cohort(msisdn, act, span=100, w=7):
    """How many other on-net SIMs sit within +-span numbers AND were activated within +-w days."""
    o = np.argsort(msisdn)
    ms, ad = msisdn[o], act[o]
    res = np.zeros(len(ms), np.int64)
    lo = np.searchsorted(ms, ms - span, "left")
    hi = np.searchsorted(ms, ms + span, "right")
    for k in range(len(ms)):
        if hi[k] - lo[k] > 1:
            res[k] = int((np.abs(ad[lo[k]:hi[k]] - ad[k]) <= w).sum()) - 1
    out = np.zeros(len(ms), np.int64)
    out[o] = res
    return out


def _lead_overlap(oc, n, min_callees=30, max_indeg=50, thr=0.02):
    """Jaccard overlap of callee sets: rings share purchased lead lists, gig riders don't share customers."""
    s = oc.reset_index()[["sim", "cp"]]
    per_sim = s.groupby("sim").size()
    keep_sims = per_sim[per_sim >= min_callees].index
    s = s[s.sim.isin(keep_sims)]
    indeg = s.groupby("cp").size()
    s = s[s.cp.map(indeg).between(2, max_indeg)]
    lo_max = np.zeros(n); lo_n = np.zeros(n)
    if s.empty:
        return lo_max, lo_n
    cols, _ = pd.factorize(s.cp)
    M = sp.csr_matrix((np.ones(len(s)), (s.sim.values, cols)), shape=(n, cols.max() + 1))
    size = per_sim.reindex(np.arange(n)).fillna(0).values
    I = (M @ M.T).tocoo()
    msk = I.row != I.col
    r, c, v = I.row[msk], I.col[msk], I.data[msk]
    jac = v / (size[r] + size[c] - v)
    df = pd.DataFrame({"r": r, "j": jac})
    lo_max[:] = df.groupby("r").j.max().reindex(np.arange(n)).fillna(0).values
    lo_n[:] = (df.j >= thr).groupby(df.r).sum().reindex(np.arange(n)).fillna(0).values
    return lo_max, lo_n


# =============================================================================== Task B
VICTIM_FEATURES = [
    "sim_age_days", "segment_business",
    "cp_minutes", "cp_calls", "cp_max_min", "cp_inbound_share", "cp_prior_days", "cp_first_seen_ago",
    "cp_streak_days", "cp_onnet", "cp_sim_age", "cp_fanout_out", "cp_fanout_in", "cp_out_per_day",
    "cp_median_dur", "cp_partners_today",
    "long_min_total", "n_long_cps", "n_parties_today", "isolation_ratio", "contacts_unanswered_frac",
    "first_long_hour",
]


def build_victim_features(cdr, subs, min_long_s=480, first_day=7, exclude=None):
    """Candidate (subscriber, day) rows: any answered call >= 8 min on day >= 7.

    The dominant counterparty of the day (most minutes) is described together with
    day-level isolation signals. `exclude` is an optional boolean mask of SIMs to skip
    (e.g. SIMs already flagged by the risk model).
    """
    subs = subs.reset_index(drop=True)
    pv, start, act_day = party_view(cdr, subs, light=True)
    if exclude is not None:
        pv = pv[~np.asarray(exclude)[pv.sim.values]]
    pv = pv.sort_values(["sim", "t"])

    # global counterparty statistics, seen from the operator's side
    fo = cdr.groupby("caller_msisdn").callee_msisdn.nunique()
    fi = cdr.groupby("callee_msisdn").caller_msisdn.nunique()
    cday = (pd.to_datetime(cdr.start_time) - start).dt.days.astype(np.int16)
    ndays = cday.groupby(cdr.caller_msisdn.values).nunique()
    del cday
    outc = cdr.groupby("caller_msisdn").size()
    meddur = cdr.loc[cdr.answered, ["caller_msisdn", "duration_s"]].groupby("caller_msisdn").duration_s.median()
    sidx = pd.Index(subs.msisdn.values.astype(np.int64))

    # (sim, cp) relationship history
    first_seen = pv.groupby(["sim", "cp"]).day.min().rename("first_seen")
    pday = pv[["sim", "cp", "day"]].drop_duplicates()

    ans = pv[pv.ans]
    long_ = ans[(ans.dur >= min_long_s) & (ans.day >= first_day)]
    cand_keys = long_[["sim", "day"]].drop_duplicates()
    sub = ans.merge(cand_keys, on=["sim", "day"])
    sub["inb"] = (~sub.out).astype(float)
    sd = sub.groupby(["sim", "day", "cp"]).agg(cp_minutes=("dur", "sum"), cp_calls=("dur", "size"),
                                                cp_max=("dur", "max"), inb=("inb", "mean"),
                                                first_t=("t", "min")).reset_index()
    sd["cp_minutes"] /= 60.0
    sd["cp_max_min"] = sd.cp_max / 60.0
    day_tot = sd[sd.cp_max >= min_long_s].groupby(["sim", "day"]).agg(
        long_min_total=("cp_minutes", "sum"), n_long_cps=("cp", "size"),
        first_long_hour=("first_t", "min")).reset_index()
    day_tot["first_long_hour"] = (day_tot.first_long_hour % DAY) // 3600
    dom = sd.sort_values("cp_minutes", ascending=False).drop_duplicates(["sim", "day"])
    dom = dom.merge(day_tot, on=["sim", "day"])
    dom = dom.join(first_seen, on=["sim", "cp"])
    dom["cp_first_seen_ago"] = dom.day - dom.first_seen

    # prior interaction days and streak of long-call days with this counterparty
    pd_ = pday.merge(dom[["sim", "cp", "day"]].rename(columns={"day": "d0"}), on=["sim", "cp"])
    dom = dom.merge(pd_[pd_.day < pd_.d0].groupby(["sim", "cp", "d0"]).size().rename("cp_prior_days"),
                    left_on=["sim", "cp", "day"], right_index=True, how="left")
    long_days = ans[ans.dur >= min_long_s][["sim", "cp", "day"]].drop_duplicates()
    ld = set(zip(long_days.sim.values, long_days.cp.values, long_days.day.values))
    streak = []
    for s_, c_, d_ in zip(dom.sim.values, dom.cp.values, dom.day.values):
        k = 0
        while (s_, c_, d_ - 1 - k) in ld:
            k += 1
        streak.append(k)
    dom["cp_streak_days"] = streak

    # counterparty profile
    cpi = sidx.get_indexer(dom.cp.values)
    dom["cp_onnet"] = (cpi >= 0).astype(int)
    dom["cp_sim_age"] = np.where(cpi >= 0, dom.day.values - act_day[np.maximum(cpi, 0)], -1)
    dom["cp_fanout_out"] = dom.cp.map(fo).fillna(0).values
    dom["cp_fanout_in"] = dom.cp.map(fi).fillna(0).values
    dom["cp_out_per_day"] = (dom.cp.map(outc).fillna(0) / dom.cp.map(ndays).fillna(1).clip(lower=1)).values
    dom["cp_median_dur"] = dom.cp.map(meddur).fillna(0).values
    cpd = pv[pv.cp.isin(dom.cp.unique())][["cp", "day", "sim"]].drop_duplicates().groupby(
        ["cp", "day"]).size().rename("cp_partners_today").reset_index()
    dom = dom.merge(cpd, on=["cp", "day"], how="left")
    dom["cp_partners_today"] = dom.cp_partners_today.fillna(0)

    # isolation: calls with established contacts today vs the subscriber's own baseline
    keep = pv.sim.isin(dom.sim.unique())
    pv2 = pv.loc[keep, ["sim", "cp", "day", "out", "ans"]].join(first_seen, on=["sim", "cp"])
    est = pv2[(pv2.day - pv2.first_seen) >= 3]
    del pv2
    est_out = est[est.out].groupby(["sim", "day"]).size()
    base = est_out.groupby("sim").mean()
    today = est_out.reindex(pd.MultiIndex.from_frame(dom[["sim", "day"]])).fillna(0).values
    dom["isolation_ratio"] = today / (dom.sim.map(base).fillna(0).values + 0.5)
    est_in = est[~est.out]
    una = (~est_in.ans).groupby([est_in.sim, est_in.day]).mean()
    dom["contacts_unanswered_frac"] = una.reindex(pd.MultiIndex.from_frame(dom[["sim", "day"]])).fillna(0).values
    dom["n_parties_today"] = pv[["sim", "day", "cp"]].drop_duplicates().groupby(["sim", "day"]).size().reindex(
        pd.MultiIndex.from_frame(dom[["sim", "day"]])).fillna(0).values

    dom["sim_age_days"] = dom.day.values - act_day[dom.sim.values]
    dom["segment_business"] = (subs.segment.values[dom.sim.values] != "personal").astype(int)
    dom["cp_inbound_share"] = dom.inb
    dom["cp_prior_days"] = dom.cp_prior_days.fillna(0)
    dom["sim_idx"] = subs.sim_idx.values[dom.sim.values] if "sim_idx" in subs else dom.sim.values
    dom["cp_msisdn"] = dom.cp.values
    return dom[["sim_idx", "cp_msisdn", "day"] + VICTIM_FEATURES].reset_index(drop=True)
