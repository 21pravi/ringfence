"""Build the free *static* Hugging Face Space: one self-contained index.html dashboard.

Hugging Face hosts static Spaces for free; Python (Gradio) Spaces need PRO. This page
shows the same console as app/app.py with every result precomputed:
  - scam-SIM console (test split): tiers, likely type, reasons, per-SIM detail
  - ring explorer: discovered farms as interactive graphs
  - victim alerts: alert list + per-subscriber timelines
  - unseen network: the full pipeline run on an independent network (never seen in training)
Live scoring of your own CDR still runs locally:  python release/hf_space/app.py

    python -m scripts.build_static_space          # writes release/hf_space_static/
"""
import json
import os
import re
import time

import networkx as nx
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SP = os.path.join(ROOT, "release", "hf_space")
ART = os.path.join(SP, "artifacts")
OUT = os.path.join(ROOT, "release", "hf_space_static")
DETAIL = ["out_per_day", "reciprocity", "new_callee_frac", "uniq_callees_per_day", "ans_rate_out", "med_dur_out",
          "sim_age_days", "imei_sim_degree_max", "lead_overlap_max", "agent_same_week", "block_cohort",
          "data_mb_per_day"]


def mask(m):
    s = str(int(m))
    return s[:2] + "xxxx" + s[-4:]


def r(x, d=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)


def sims_block():
    S = pd.read_parquet(os.path.join(ART, "console_sims.parquet"))
    legit = S[S.label_scam == 0]
    med = {k: r(legit[k].median(), 3) for k in DETAIL}
    F = S[S.tier != "none"].sort_values("score", ascending=False)
    rows = []
    for _, d in F.iterrows():
        rows.append({"n": mask(d.msisdn), "risk": r(100 * d.score, 1), "tier": d.tier, "seg": d.segment,
                     "type": d.pred_type_any, "group": d.conformal_group, "why": d.reasons,
                     "scam": int(d.label_scam), "stype": d.scam_type, "ev": bool(d.evasive), "arch": d.archetype,
                     "sig": [r(d[k], 4) for k in DETAIL]})
    return rows, med, S


def rings_block(S):
    cl = pd.read_parquet(os.path.join(ART, "test_rings.parquet"))
    E = pd.read_parquet(os.path.join(ART, "test_ring_edges.parquet"))
    info = S.set_index("msisdn")
    out = []
    for cid, g in cl[cl.cluster >= 0].groupby("cluster"):
        ms = list(g.msisdn)
        e = E[E.a.isin(ms) & E.b.isin(ms)]
        G = nx.Graph()
        G.add_nodes_from(ms)
        kinds = {}
        for a, b, k in e[["a", "b", "edge"]].values:
            G.add_edge(a, b)
            kinds.setdefault(a, set()).add(k)
            kinds.setdefault(b, set()).add(k)
        pos = nx.spring_layout(G, seed=3)
        idx = {m: i for i, m in enumerate(ms)}
        nodes = []
        for m in ms:
            d = info.loc[m]
            nodes.append({"n": mask(m), "x": r(pos[m][0], 3), "y": r(pos[m][1], 3), "tier": d.tier,
                          "type": d.pred_type_any, "why": str(d.reasons).split(" | ")[0], "scam": int(d.label_scam),
                          "links": ", ".join(sorted(kinds.get(m, [])))})
        t = pd.Series([n["type"] for n in nodes]).mode().iat[0]
        out.append({"id": int(cid), "size": len(ms), "type": t, "nodes": nodes,
                    "edges": [[idx[a], idx[b]] for a, b in G.edges()]})
    return sorted(out, key=lambda x: -x["size"])


def victims_block():
    V = pd.read_parquet(os.path.join(ART, "console_victim_alerts.parquet"))
    TL = pd.read_parquet(os.path.join(ART, "victim_timelines.parquet"))
    out = []
    for _, d in V.iterrows():
        t = TL[TL.sim_idx == d.sim_idx].set_index("day").reindex(range(28)).fillna(0)
        out.append({"n": mask(d.msisdn), "day": int(d.day), "score": r(d.score, 2), "min": r(d.cp_minutes, 0),
                    "fan": int(d.cp_fanout_out), "cprisk": r(d.cp_risk, 3), "iso": r(d.isolation_ratio, 2),
                    "vt": d.victim_type if isinstance(d.victim_type, str) else None,
                    "tl_min": [r(x, 0) for x in t.minutes_unknown_long.values],
                    "tl_calls": [int(x) for x in t.calls_to_contacts.values]})
    return out


def sample_block():
    import sys
    sys.path.insert(0, SP)
    from ringfence.inference import RingFence
    sw = os.path.join(SP, "sample_world")
    cdr = pd.read_parquet(os.path.join(sw, "cdr.parquet"))
    subs = pd.read_parquet(os.path.join(sw, "subscribers.parquet"))
    du = pd.read_parquet(os.path.join(sw, "daily_usage.parquet"))
    cells = pd.read_parquet(os.path.join(sw, "cells.parquet"))
    key = pd.read_parquet(os.path.join(sw, "_answer_key_labels.parquet"))
    rf = RingFence(ART)
    t0 = time.time()
    s = rf.score_sims(cdr, subs, du, cells)
    cl, _ = rf.rings(cdr, subs, s)
    va = rf.victim_alerts(cdr[["start_time", "caller_msisdn", "callee_msisdn", "duration_s", "answered"]], subs, s)
    secs = time.time() - t0
    k = s.merge(key[["msisdn", "label_scam", "scam_type", "evasive", "archetype"]], on="msisdn")
    flag = k.tier.isin(["suspend_and_reverify", "reverify"])
    fl = k[flag].sort_values("risk", ascending=False)
    al = va[va.alert]
    victims = set(key[key.is_victim == 1].msisdn) if "is_victim" in key else set()
    return {
        "sims": int(len(s)), "calls": int(len(cdr)), "secs": round(secs, 1), "flagged": int(flag.sum()),
        "suspend": int((k.tier == "suspend_and_reverify").sum()), "rings": int(cl[cl.cluster >= 0].cluster.nunique()),
        "alerts": int(len(al)), "alert_subs": int(al.msisdn.nunique()),
        "alerts_true": int(al.msisdn.isin(victims).sum()), "victims": len(victims),
        "victims_alerted": int(al[al.msisdn.isin(victims)].msisdn.nunique()),
        "n_scam": int(k.label_scam.sum()), "recall": r(flag[k.label_scam == 1].mean(), 4),
        "fpr": r(flag[k.label_scam == 0].mean(), 4),
        "rows": [{"n": mask(d.msisdn), "risk": r(100 * d.risk, 1), "tier": d.tier, "type": d.likely_type,
                  "why": d.reasons, "scam": int(d.label_scam), "stype": d.scam_type, "arch": d.archetype}
                 for _, d in fl.iterrows()],
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    M = json.load(open(os.path.join(ART, "metrics.json"), encoding="utf-8"))
    links = json.load(open(os.path.join(SP, "links.json"), encoding="utf-8"))
    about = open(os.path.join(SP, "ABOUT.md"), encoding="utf-8").read()
    rows, med, S = sims_block()
    a, b = M["task_a_scam_sim"], M["task_b_victim_alert"]
    rv = a["conformal"]["segment_x_calling_profile"]["tiers"]["reverify"]
    data = {
        "kpi": {"test_scam": a["n_test_scam"], "recall": rv["recall_all"], "recall_ev": rv["recall_evasive"],
                "fpr": rv["fpr_all_legit"], "da_day1": b.get("digital_arrest_caught_on_first_day", 0)},
        "detail_keys": DETAIL, "legit_median": med, "sims": rows, "rings": rings_block(S),
        "victims": victims_block(), "sample": sample_block(), "links": links, "about": about,
    }
    html = open(os.path.join(ROOT, "templates", "static_space.html"), encoding="utf-8").read()
    html = html.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(html)
    readme = open(os.path.join(SP, "README.md"), encoding="utf-8").read()
    readme = re.sub(r"sdk: gradio\n", "sdk: static\n", readme)
    readme = re.sub(r"sdk_version: .*\n", "", readme)
    readme = re.sub(r'python_version: .*\n', "", readme)
    readme = readme.replace("app_file: app.py", "app_file: index.html")
    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write(readme)
    kb = os.path.getsize(os.path.join(OUT, "index.html")) / 1024
    print(f"static Space written to {OUT} ({kb:.0f} KB)")


if __name__ == "__main__":
    main()
