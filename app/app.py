"""RingFence operator console (Hugging Face Space).

Tabs
  1. Scam-SIM console     - test-split SIMs with risk, action tier, likely scam type, reasons
  2. Ring explorer        - flagged SIMs grouped into farms
  3. Victim alerts        - subscribers who look like they are on a scam call right now
  4. Score a network      - run the full pipeline on the bundled sample network or your own CDR
  5. How it works

All data is synthetic (RingFence-CDR-IN). No real subscriber data is used.
"""
import json
import os
import sys
import time

import gradio as gr
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ringfence.inference import RingFence  # noqa: E402

ART = os.path.join(HERE, "artifacts")
SAMPLE = os.path.join(HERE, "sample_world")
LINKS = json.load(open(os.path.join(HERE, "links.json"), encoding="utf-8")) if os.path.exists(os.path.join(HERE, "links.json")) else {}

RF = RingFence(ART)
M = json.load(open(os.path.join(ART, "metrics.json"), encoding="utf-8"))
SIM = pd.read_parquet(os.path.join(ART, "console_sims.parquet"))
RINGS = pd.read_parquet(os.path.join(ART, "test_rings.parquet"))
EDGES = pd.read_parquet(os.path.join(ART, "test_ring_edges.parquet"))
VICT = pd.read_parquet(os.path.join(ART, "console_victim_alerts.parquet"))
TL = pd.read_parquet(os.path.join(ART, "victim_timelines.parquet"))

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
TIER_ORDER = ["suspend_and_reverify", "reverify", "watchlist", "none"]
TIER_LABEL = {"suspend_and_reverify": "Suspend + re-verify", "reverify": "Re-verify",
              "watchlist": "Watchlist", "none": "No action"}


def mask(m):
    s = str(int(m))
    return s[:2] + "xxxx" + s[-4:]


# ----------------------------------------------------------------------------- tab 1
def _filtered(tier, segment):
    d = SIM
    if tier != "All flagged (re-verify or above)":
        d = d[d.tier == {v: k for k, v in TIER_LABEL.items()}[tier]]
    else:
        d = d[d.tier.isin(["suspend_and_reverify", "reverify"])]
    if segment != "All":
        d = d[d.segment == segment]
    return d.sort_values("score", ascending=False, kind="stable").head(300)


def sim_table(tier, segment, truth):
    d = _filtered(tier, segment)
    out = pd.DataFrame({
        "Number": d.msisdn.map(mask), "Risk (0-100)": (100 * d.score).round(1), "Action": d.tier.map(TIER_LABEL),
        "Likely type": d.pred_type_any.str.replace("_", " "), "Calibration group": d.conformal_group,
        "Why": d.reasons,
    })
    if truth:
        out["Answer key"] = np.where(d.label_scam == 1, "SCAM: " + d.scam_type.str.replace("_", " ") +
                                     np.where(d.evasive, " (evasive)", ""), "legit: " + d.archetype.str.replace("_", " "))
    return out


def sim_detail(evt: gr.SelectData, tier, segment, truth):
    if evt is None or evt.index is None:
        return ""
    d = _filtered(tier, segment).iloc[evt.index[0]]
    row = {"Number": mask(d.msisdn), "Action": TIER_LABEL[d.tier]}
    legit = SIM[SIM.label_scam == 0]
    keys = ["out_per_day", "reciprocity", "new_callee_frac", "uniq_callees_per_day", "ans_rate_out",
            "med_dur_out", "sim_age_days", "imei_sim_degree_max", "lead_overlap_max", "agent_same_week",
            "block_cohort", "data_mb_per_day"]
    lines = [f"### {row['Number']}  -  {row['Action']}",
             f"**Risk** {d.score:.4f} | **Likely type** {d.pred_type_any.replace('_', ' ')} | "
             f"**Group** `{d.conformal_group}`", "", "**Top reasons**"]
    if truth:
        lines.insert(2, f"**Answer key:** {'SCAM - ' + d.scam_type.replace('_', ' ') if d.label_scam else 'legit - ' + d.archetype.replace('_', ' ')}")
    lines += [f"- {r}" for r in str(d.reasons).split(" | ") if r]
    lines += ["", "| Signal | This SIM | Typical legit user |", "|---|---|---|"]
    for k in keys:
        lines.append(f"| {k.replace('_', ' ')} | {d[k]:.3g} | {legit[k].median():.3g} |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- tab 2
def ring_choices():
    c = RINGS[RINGS.cluster >= 0].merge(SIM[["msisdn", "pred_type_any"]], on="msisdn", how="left")
    out = []
    for cid, g in c.groupby("cluster"):
        t = g.pred_type_any.mode()
        out.append((f"Ring {cid}  -  {len(g)} SIMs  -  likely {t.iat[0].replace('_', ' ') if len(t) else '?'}", int(cid)))
    sizes = c.groupby("cluster").size()
    return sorted(out, key=lambda x: -sizes[x[1]])


def ring_view(cid, truth):
    if cid is None:
        return None, None
    ms = set(RINGS[RINGS.cluster == cid].msisdn)
    e = EDGES[EDGES.a.isin(ms) & EDGES.b.isin(ms)]
    G = nx.Graph()
    G.add_nodes_from(ms)
    for a, b, k in e[["a", "b", "edge"]].values:
        G.add_edge(a, b, kind=k)
    pos = nx.spring_layout(G, seed=3)
    fig = go.Figure()
    ex, ey = [], []
    for a, b in G.edges():
        ex += [pos[a][0], pos[b][0], None]
        ey += [pos[a][1], pos[b][1], None]
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#c8c8c8", width=1), hoverinfo="skip"))
    info = SIM.set_index("msisdn")
    nodes = list(G.nodes())
    TYPE_COL = {"digital_arrest": BLUE, "investment_task": "#00b894", "kyc_robocall": "#6a4ce2",
                "simbox_bypass": "#f2a600"}
    if truth:
        col = [BLUE if info.loc[n].label_scam == 1 else ORANGE for n in nodes]
    else:
        col = [TYPE_COL.get(info.loc[n].pred_type_any, GREY) for n in nodes]
    txt = [f"{mask(n)}<br>{TIER_LABEL.get(info.loc[n].tier, '')}<br>{info.loc[n].reasons.split(' | ')[0]}" for n in nodes]
    fig.add_trace(go.Scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers",
                             marker=dict(size=13, color=col, line=dict(color="white", width=2)),
                             text=txt, hoverinfo="text"))
    fig.update_layout(showlegend=False, height=460, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis=dict(visible=False), yaxis=dict(visible=False), plot_bgcolor="white",
                      title=("Answer key: blue = scam SIM, orange = legit SIM swept in" if truth else
                             "Colour = likely scam type (blue digital arrest, green investment, violet KYC robocall, "
                             "yellow SIM-box). Hover a node for its tier and top reason."))
    members = info.loc[nodes]
    tab = pd.DataFrame({"Number": [mask(n) for n in nodes], "Action": members.tier.map(TIER_LABEL).values,
                        "Likely type": members.pred_type_any.str.replace("_", " ").values,
                        "Links": [", ".join(sorted({d["kind"] for _, _, d in G.edges(n, data=True)})) for n in nodes]})
    if truth:
        tab["Answer key"] = np.where(members.label_scam.values == 1, members.scam_type.values, "legit")
    return fig, tab


# ----------------------------------------------------------------------------- tab 3
def victim_table(truth):
    d = VICT.copy()
    out = pd.DataFrame({"Subscriber": d.msisdn.map(mask), "Day": d.day, "Score": d.score.round(2),
                        "Minutes with counterparty": d.cp_minutes.round(0),
                        "Counterparty called N people": d.cp_fanout_out.astype(int),
                        "Counterparty risk": d.cp_risk.round(3),
                        "Calls to own contacts vs usual": d.isolation_ratio.round(2)})
    if truth:
        out["Answer key"] = d.victim_type.fillna("not a victim").str.replace("_", " ")
    return out


def victim_plot(evt: gr.SelectData, truth):
    if evt is None or evt.index is None:
        return None
    d = VICT.iloc[evt.index[0]]
    t = TL[TL.sim_idx == d.sim_idx].set_index("day").reindex(range(28)).fillna(0)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=("Minutes on long calls with new numbers", "Calls placed to known contacts"))
    fig.add_trace(go.Bar(x=t.index, y=t.minutes_unknown_long, marker_color=ORANGE, name="minutes"), 1, 1)
    fig.add_trace(go.Scatter(x=t.index, y=t.calls_to_contacts, mode="lines+markers",
                             line=dict(color=BLUE, width=2), name="calls"), 2, 1)
    for r in (1, 2):
        fig.add_vline(x=int(d.day), line_dash="dash", line_color=GREY, row=r, col=1)
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white", showlegend=False)
    fig.update_yaxes(gridcolor="#e7e7e7")
    fig.update_xaxes(title_text="day (dashed line = alert)", row=2, col=1)
    return fig


# ----------------------------------------------------------------------------- tab 4
def _read(f):
    if f is None:
        return None
    p = f if isinstance(f, str) else f.name
    return pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)


def score_network(use_sample, cdr_f, subs_f, du_f, cells_f):
    t0 = time.time()
    if use_sample:
        cdr = pd.read_parquet(os.path.join(SAMPLE, "cdr.parquet"))
        subs = pd.read_parquet(os.path.join(SAMPLE, "subscribers.parquet"))
        du = pd.read_parquet(os.path.join(SAMPLE, "daily_usage.parquet"))
        cells = pd.read_parquet(os.path.join(SAMPLE, "cells.parquet"))
    else:
        cdr, subs, du, cells = _read(cdr_f), _read(subs_f), _read(du_f), _read(cells_f)
        if cdr is None or subs is None:
            return "Upload at least a CDR file and a subscriber file (schemas below).", None, None
        cdr["start_time"] = pd.to_datetime(cdr.start_time)
    s = RF.score_sims(cdr, subs, du, cells)
    cl, _ = RF.rings(cdr, subs, s)
    va = RF.victim_alerts(cdr[["start_time", "caller_msisdn", "callee_msisdn", "duration_s", "answered"]], subs, s)
    al = va[va.alert]
    flagged = s[s.tier.isin(["suspend_and_reverify", "reverify"])].sort_values("risk", ascending=False)
    msg = [f"Scored **{len(s):,} SIMs** and **{len(cdr):,} calls** in {time.time() - t0:.1f}s.",
           f"- Flagged for action: **{len(flagged)}** ({(s.tier == 'suspend_and_reverify').sum()} suspend + re-verify)",
           f"- Candidate rings: **{cl[cl.cluster >= 0].cluster.nunique()}**",
           f"- Victim alerts: **{len(al)}** subscriber-days on **{al.msisdn.nunique()}** subscribers"]
    if use_sample:
        key = pd.read_parquet(os.path.join(SAMPLE, "_answer_key_labels.parquet"))
        k = s.merge(key, on="msisdn")
        f = k.tier.isin(["suspend_and_reverify", "reverify"])
        msg.append(f"- Answer key: caught **{f[k.label_scam == 1].mean():.0%}** of {int(k.label_scam.sum())} scam SIMs; "
                   f"false actions on **{f[k.label_scam == 0].mean():.2%}** of legit SIMs")
    t1 = pd.DataFrame({"Number": flagged.msisdn.map(mask), "Risk (0-100)": (100 * flagged.risk).round(1),
                       "Action": flagged.tier.map(TIER_LABEL), "Likely type": flagged.likely_type,
                       "Why": flagged.reasons})
    t2 = pd.DataFrame({"Subscriber": al.msisdn.map(mask), "Day": al.day, "Score": al.score.round(2),
                       "Minutes": al.cp_minutes.round(0), "Counterparty fan-out": al.cp_fanout_out.astype(int)})
    return "\n".join(msg), t1, t2


# ----------------------------------------------------------------------------- layout
a = M["task_a_scam_sim"]
rv = a["conformal"]["segment_x_calling_profile"]["tiers"]["reverify"]
b = M["task_b_victim_alert"]
HEAD = f"""
# RingFence
**Catching scam-calling SIMs - and the people they are calling - from telecom metadata alone.**
No call audio, no SMS text: only who called whom, when, for how long, from which cell and handset.

| Unseen test rings | Scam SIMs caught | Low-and-slow rings caught | Legit users actioned | Digital-arrest victims alerted on day 1 |
|---|---|---|---|---|
| {a['n_test_scam']} SIMs | **{rv['recall_all']:.0%}** | **{rv['recall_evasive']:.0%}** | **{rv['fpr_all_legit']:.1%}** (about 1% in every group) | **{b.get('digital_arrest_caught_on_first_day', 0):.0%}** |

<sub>Synthetic data (RingFence-CDR-IN). {' | '.join(f'[{k}]({v})' for k, v in LINKS.items())}</sub>
"""

ABOUT = open(os.path.join(HERE, "ABOUT.md"), encoding="utf-8").read() if os.path.exists(os.path.join(HERE, "ABOUT.md")) else ""

with gr.Blocks(title="RingFence - scam-SIM & victim detection") as demo:
    gr.Markdown(HEAD)
    truth = gr.Checkbox(label="Show answer key (synthetic ground truth)", value=False)
    with gr.Tabs():
        with gr.Tab("Scam-SIM console"):
            with gr.Row():
                tier = gr.Dropdown(["All flagged (re-verify or above)"] + [TIER_LABEL[t] for t in TIER_ORDER[:3]],
                                   value="All flagged (re-verify or above)", label="Action tier")
                seg = gr.Dropdown(["All", "personal", "business", "enterprise"], value="All", label="Segment")
            tbl = gr.Dataframe(value=sim_table("All flagged (re-verify or above)", "All", False), wrap=True,
                               interactive=False, max_height=520,
                               column_widths=["11%", "8%", "11%", "11%", "14%", "45%"])
            gr.Markdown("Click a row for the full explanation.")
            det = gr.Markdown()
            for c in (tier, seg, truth):
                c.change(sim_table, [tier, seg, truth], tbl)
            tbl.select(sim_detail, [tier, seg, truth], det)
        with gr.Tab("Ring explorer"):
            ch = ring_choices()
            rsel = gr.Dropdown(ch, value=ch[0][1] if ch else None, label="Candidate ring")
            rplot = gr.Plot()
            rtab = gr.Dataframe(interactive=False)
            rsel.change(ring_view, [rsel, truth], [rplot, rtab])
            truth.change(ring_view, [rsel, truth], [rplot, rtab])
            demo.load(ring_view, [rsel, truth], [rplot, rtab])
        with gr.Tab("Victim alerts"):
            gr.Markdown("Subscriber-days where someone looks like they are being held on a scam call. "
                        "Budget: 1 alert per 1,000 subscriber-days. Click a row for the timeline.")
            vt = gr.Dataframe(value=victim_table(False), interactive=False)
            vplot = gr.Plot()
            truth.change(victim_table, truth, vt)
            vt.select(victim_plot, truth, vplot)
        with gr.Tab("Score a network"):
            gr.Markdown("Run the whole pipeline (features -> risk -> tiers -> rings -> victim alerts). "
                        "The sample is an independent network the models never saw (different seed and size).")
            use_sample = gr.Checkbox(value=True, label="Use the bundled sample network (4,929 SIMs, 2.1M calls, never seen in training)")
            with gr.Row():
                f1 = gr.File(label="cdr (.csv / .parquet)")
                f2 = gr.File(label="subscribers")
                f3 = gr.File(label="daily_usage (optional)")
                f4 = gr.File(label="cells (optional)")
            go_btn = gr.Button("Score network", variant="primary")
            summary = gr.Markdown()
            o1 = gr.Dataframe(label="Flagged SIMs", interactive=False, wrap=True, max_height=520,
                              column_widths=["12%", "8%", "13%", "13%", "54%"])
            o2 = gr.Dataframe(label="Victim alerts", interactive=False)
            go_btn.click(score_network, [use_sample, f1, f2, f3, f4], [summary, o1, o2])
            gr.Markdown("""**Schemas** - `cdr`: start_time, caller_msisdn, callee_msisdn, duration_s, answered,
caller_cell, callee_cell, caller_imei, callee_imei (-1 where unknown / other operator).
`subscribers`: sim_idx, msisdn, activation_date, plan, segment (personal/business/enterprise), region,
pos_agent_id, registered_telemarketer. Population-level features (retailer bursts, number blocks,
lead overlaps) need the whole network, not a slice of it.""")
        with gr.Tab("How it works"):
            gr.Markdown(ABOUT)

if __name__ == "__main__":
    demo.launch()
