"""Ring discovery: group flagged SIMs into farms so a whole ring is actioned together.

Edges between flagged SIMs (any one is enough):
  call     >= 2 calls between two high-fan-out SIMs (coordination / "officer hand-over");
           targets that scammers call repeatedly are NOT linked this way
  handset  seen on the same IMEI
  retailer same KYC retailer, activated within 3 days of each other
  block    numbers within 100 of each other, activated within 7 days
  leads    Jaccard overlap of called numbers >= 0.05 (shared lead list)
A pair is linked by any strong edge (call / handset / leads) or by both weak
provenance edges together (retailer AND block), because a compromised retailer
also serves ordinary customers. Connected components with >= 2 SIMs are reported
as candidate rings.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def discover(cdr, subs, flagged_msisdn, lead_thr=0.05):
    flagged = np.unique(np.asarray(flagged_msisdn, np.int64))
    if len(flagged) < 2:
        return pd.DataFrame(columns=["msisdn", "cluster"]), pd.DataFrame(columns=["a", "b", "edge"])
    pos = {m: i for i, m in enumerate(flagged)}
    edges = []

    fan = cdr[cdr.caller_msisdn.isin(flagged)].groupby("caller_msisdn").callee_msisdn.nunique()
    hub = set(fan[fan >= 60].index)
    c = cdr[cdr.caller_msisdn.isin(hub) & cdr.callee_msisdn.isin(hub)]
    if len(c):
        pair = pd.DataFrame({"a": np.minimum(c.caller_msisdn, c.callee_msisdn),
                             "b": np.maximum(c.caller_msisdn, c.callee_msisdn)})
        cnt = pair.value_counts().reset_index(name="n")
        for a, b in cnt[cnt.n >= 2][["a", "b"]].values:
            edges.append((a, b, "call"))

    im = pd.concat([
        cdr.loc[cdr.caller_msisdn.isin(flagged), ["caller_msisdn", "caller_imei"]].set_axis(["m", "imei"], axis=1),
        cdr.loc[cdr.callee_msisdn.isin(flagged), ["callee_msisdn", "callee_imei"]].set_axis(["m", "imei"], axis=1),
    ]).drop_duplicates()
    for _, g in im[im.imei >= 0].groupby("imei"):
        ms = np.sort(g.m.unique())
        for i in range(len(ms) - 1):          # chain is enough for connectivity
            edges.append((ms[i], ms[i + 1], "handset"))

    s = subs[subs.msisdn.isin(flagged)].copy()
    start = pd.Timestamp(cdr.start_time.min()).normalize()
    s["act"] = (pd.to_datetime(s.activation_date) - start).dt.days
    for _, g in s.groupby("pos_agent_id"):
        g = g.sort_values("act")
        v = g[["msisdn", "act"]].values
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                if v[j][1] - v[i][1] > 3:
                    break
                edges.append((v[i][0], v[j][0], "retailer"))
    v = s.sort_values("msisdn")[["msisdn", "act"]].values
    for i in range(len(v)):
        for j in range(i + 1, len(v)):
            if v[j][0] - v[i][0] > 100:
                break
            if abs(v[j][1] - v[i][1]) <= 7:
                edges.append((v[i][0], v[j][0], "block"))

    o = cdr.loc[cdr.caller_msisdn.isin(flagged), ["caller_msisdn", "callee_msisdn"]].drop_duplicates()
    sets = o.groupby("caller_msisdn").callee_msisdn.apply(set).to_dict()
    keys = [k for k in sets if len(sets[k]) >= 20]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = sets[keys[i]], sets[keys[j]]
            inter = len(a & b)
            if inter and inter / (len(a) + len(b) - inter) >= lead_thr:
                edges.append((keys[i], keys[j], "leads"))

    E = pd.DataFrame(edges, columns=["a", "b", "edge"]).drop_duplicates()
    if len(E):
        E[["a", "b"]] = np.sort(E[["a", "b"]].values, axis=1)
        E = E.drop_duplicates()
        kinds = E.groupby(["a", "b"]).edge.agg(set)
        keep = [k for k, v in kinds.items() if v & {"call", "handset", "leads"} or {"retailer", "block"} <= v]
        E = E.set_index(["a", "b"]).loc[keep].reset_index() if keep else E.iloc[0:0]
    n = len(flagged)
    if len(E):
        r = E.a.map(pos).values
        k = E.b.map(pos).values
        A = coo_matrix((np.ones(len(E)), (r, k)), shape=(n, n))
        _, lab = connected_components(A, directed=False)
    else:
        lab = np.arange(n)
    cl = pd.DataFrame({"msisdn": flagged, "cluster": lab})
    size = cl.cluster.map(cl.cluster.value_counts())
    cl.loc[size < 2, "cluster"] = -1
    return cl, E


def evaluate(clusters, labels):
    """Purity of discovered clusters and how many true rings land mostly in one cluster."""
    d = clusters.merge(labels[["msisdn", "ring_id", "label_scam"]], on="msisdn")
    d = d[d.cluster >= 0]
    if d.empty:
        return {}
    pur = d.groupby("cluster").ring_id.agg(lambda x: x.value_counts().iloc[0] / len(x))
    sizes = d.groupby("cluster").size()
    scam = labels[labels.label_scam == 1]
    rec = []
    for rid, g in d[d.ring_id >= 0].groupby("ring_id"):
        total = int((scam.ring_id == rid).sum())
        rec.append(g.cluster.value_counts().iloc[0] / total)
    return {
        "n_clusters": int(d.cluster.nunique()),
        "weighted_purity": float((pur * sizes).sum() / sizes.sum()),
        "legit_sims_in_clusters": int((d.label_scam == 0).sum()),
        "rings_found": len(rec),
        "mean_ring_coverage_by_one_cluster": float(np.mean(rec)) if rec else 0.0,
    }
