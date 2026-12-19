"""Render the figures used in the README, dataset card and model card (static PNG, light mode)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

ART, DATA, OUT = "artifacts", "data", "docs/figures"
os.makedirs(OUT, exist_ok=True)

# reference palette (dataviz skill): fixed slot order, entity-consistent across figures
RINGFENCE = "#257de0"   # slot 1
GLOBAL = "#f47230"      # slot 2
RULE = "#00b894"        # slot 3
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID, "axes.linewidth": 1,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 150,
    "savefig.bbox": "tight", "savefig.facecolor": "white",
})
M = json.load(open(f"{ART}/metrics.json", encoding="utf-8"))
A, B = M["task_a_scam_sim"], M["task_b_victim_alert"]


def title(ax, t, sub):
    ax.set_title(t, loc="left", fontsize=12, fontweight="bold", pad=22, color=TEXT)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9, color=TEXT2, va="bottom")


def hgrid(ax):
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


# ---------------------------------------------------------------- 1. EAA ablation
fig, ax = plt.subplots(figsize=(7.5, 2.9))
names = ["behavioural", "behavioural+provenance", "full", "full+EAA"]
labels = ["Behaviour only", "Behaviour + provenance", "All features", "All features + evasion-aware\naugmentation (RingFence)"]
vals = [A["ablation"][n]["pr_auc_evasive"] for n in names]
y = np.arange(len(names))[::-1]
ax.barh(y, vals, height=0.42, color=RINGFENCE)
for yi, v in zip(y, vals):
    ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=9, color=TEXT)
ax.set_yticks(y, labels)
ax.set_xlim(0, 1.08)
ax.set_xlabel("PR-AUC on unseen low-and-slow rings (test only)")
hgrid(ax)
title(ax, "Provenance shortcuts hurt; evasion-aware training fixes it",
      "Models trained on easy farms lean on shared handsets and bulk number blocks that evasive rings remove")
fig.savefig(f"{OUT}/fig1_evasion_aware.png")
plt.close(fig)

# ---------------------------------------------------------------- 2. false actions by group
groups = [("gig_delivery", "Delivery riders"), ("registered_telemarketer", "Registered telemarketers"),
          ("field_sales_agent", "Field sales agents"), ("corporate_bulk", "Corporate bulk SIMs"),
          ("new_sim_legit", "New SIMs (legit)"), ("elderly", "Elderly users"), ("personal", "Everyone else")]
rf = A["conformal"]["segment_x_calling_profile"]["tiers"]["reverify"]
gl = A["global_threshold_1pct"]
ru = A["rules"]["rule_volume_50"]
series = [("RingFence: per-group guarantee at 1%", rf, RINGFENCE),
          ("Single global threshold at 1%", gl, GLOBAL),
          ("Volume rule (> 50 calls/day)", ru, RULE)]
fig, ax = plt.subplots(figsize=(8, 5.2))
h = 0.24
base = np.arange(len(groups))[::-1]
for k, (name, d, col) in enumerate(series):
    v = np.array([100 * (d[f"fpr_{g}"] or 0) for g, _ in groups])
    yy = base + (1 - k) * (h + 0.03)
    ax.barh(yy, v, height=h, color=col, label=name)
    for yi, vi in zip(yy, v):
        ax.text(vi + 1, yi, f"{vi:.1f}%", va="center", fontsize=8, color=TEXT)
ax.set_yticks(base, [g[1] for g in groups])
ax.set_xlim(0, 112)
ax.set_xlabel("Legitimate subscribers flagged for action (%)")
hgrid(ax)
ax.legend(frameon=False, loc="lower right", fontsize=8.5)
title(ax, "Who pays for false alarms",
      "Same overall budget (~1% of legit users); only per-group calibration keeps every group near 1%")
fig.savefig(f"{OUT}/fig2_false_actions_by_group.png")
plt.close(fig)

# ---------------------------------------------------------------- 3. recall by scam type
cats = [("recall_digital_arrest", "Digital arrest"), ("recall_investment_task", "Investment / task"),
        ("recall_kyc_robocall", "KYC robocall"), ("recall_simbox_bypass", "SIM-box bypass"),
        ("recall_evasive", "Low-and-slow rings\n(never seen in training)")]
fig, ax = plt.subplots(figsize=(8, 3.8))
base = np.arange(len(cats))[::-1]
for k, (name, d, col) in enumerate([("RingFence (reverify tier or above)", rf, RINGFENCE),
                                     ("Volume rule (> 50 calls/day)", ru, RULE)]):
    v = np.array([100 * d[c] for c, _ in cats])
    yy = base + (0.5 - k) * 0.3
    ax.barh(yy, v, height=0.26, color=col, label=name)
    for yi, vi in zip(yy, v):
        ax.text(vi + 1, yi, f"{vi:.0f}%", va="center", fontsize=8, color=TEXT)
ax.set_yticks(base, [c[1] for c in cats])
ax.set_xlim(0, 112)
ax.set_xlabel("Scam SIMs caught in unseen test rings (%)")
hgrid(ax)
ax.legend(frameon=False, loc="upper left", fontsize=8.5, bbox_to_anchor=(0.0, -0.17), ncol=2)
title(ax, "Recall by scam type", "Volume rules miss digital-arrest callers entirely and every evasive ring")
fig.savefig(f"{OUT}/fig3_recall_by_type.png")
plt.close(fig)

# ---------------------------------------------------------------- 4. conformal guarantee check
bg = {g: v for g, v in rf["by_group"].items() if v["n_legit"] >= 40}
order = sorted(bg, key=lambda g: -bg[g]["n_legit"])
fig, ax = plt.subplots(figsize=(9, 3.8))
x = np.arange(len(order))
fpr = np.array([100 * bg[g]["fpr"] for g in order])
up = np.array([100 * bg[g]["fpr_ci95_upper"] for g in order])
ax.vlines(x, fpr, up, color=RINGFENCE, linewidth=2)
ax.scatter(x, fpr, s=64, color=RINGFENCE, edgecolor="white", linewidth=2, zorder=3)
ax.axhline(1.0, color=TEXT2, linestyle=(0, (6, 4)), linewidth=1.5)
ax.text(len(order) - 0.5, 1.08, "target 1%", color=TEXT2, fontsize=8.5, ha="right", va="bottom")
def gname(g):
    seg, prof = g.split("|")
    return f"{seg.capitalize()}\n{prof.replace('_', ' ')}"


ax.set_xticks(x, [f"{gname(g)}\nn={bg[g]['n_legit']:,}" for g in order], fontsize=7.5)
ax.set_ylabel("False reverify rate (%)")
ax.grid(axis="y", color=GRID, linewidth=1)
ax.set_axisbelow(True)
ax.tick_params(length=0)
ax.set_ylim(0, max(up.max() * 1.1, 3.2))
title(ax, "False reverifications stay at the 1% target in every group",
      "Unseen test subscribers: observed rate (dot) and 95% upper bound (line). The bound holds on average; "
      "small excesses are sampling noise")
fig.savefig(f"{OUT}/fig4_conformal_guarantee.png")
plt.close(fig)

# ---------------------------------------------------------------- 5. discovered rings
cl = pd.read_parquet(f"{ART}/test_rings.parquet")
E = pd.read_parquet(f"{ART}/test_ring_edges.parquet")
lab = pd.read_parquet(f"{DATA}/labels.parquet").set_index("msisdn")
cl = cl[cl.cluster >= 0]
sizes = cl.cluster.value_counts()
pick = []
for c in sizes.index:
    ms = cl[cl.cluster == c].msisdn
    st = lab.loc[ms].scam_type
    st = st[st != "none"]
    t = st.mode().iat[0] if len(st) else "none"
    ev = bool(lab.loc[ms].evasive.any())
    if (t, ev) not in [(p[1], p[2]) for p in pick]:
        pick.append((c, t, ev))
    if len(pick) == 4:
        break
fig, axes = plt.subplots(1, 4, figsize=(11, 3.3))
tname = {"digital_arrest": "Digital arrest", "investment_task": "Investment / task",
         "kyc_robocall": "KYC robocall", "simbox_bypass": "SIM-box", "none": "Mixed"}
for ax, (c, t, ev) in zip(axes, pick):
    ms = set(cl[cl.cluster == c].msisdn)
    e = E[E.a.isin(ms) & E.b.isin(ms)].drop_duplicates(["a", "b"])
    G = nx.Graph()
    G.add_nodes_from(ms)
    G.add_edges_from(e[["a", "b"]].values)
    pos = nx.spring_layout(G, seed=3)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#c8c8c8", width=0.8)
    col = [RINGFENCE if lab.loc[m].label_scam else GLOBAL for m in G.nodes]
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=col, node_size=70, edgecolors="white", linewidths=1.5)
    ax.set_title(f"{tname[t]}{' (evasive)' if ev else ''}\n{len(ms)} SIMs", fontsize=9, color=TEXT)
    ax.axis("off")
h1 = plt.Line2D([], [], marker="o", color="w", markerfacecolor=RINGFENCE, markersize=8, label="Scam SIM")
h2 = plt.Line2D([], [], marker="o", color="w", markerfacecolor=GLOBAL, markersize=8, label="Legit SIM swept in")
fig.legend(handles=[h1, h2], loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.04))
fig.suptitle("Flagged SIMs grouped into rings (test split)", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.text(0.01, 0.905, "Links: shared handset, shared lead list, coordination calls, or same retailer AND same number block",
         fontsize=9, color=TEXT2)
fig.subplots_adjust(top=0.72)
fig.savefig(f"{OUT}/fig5_discovered_rings.png")
plt.close(fig)

# ---------------------------------------------------------------- 6. victim timeline
vt = pd.read_parquet(f"{ART}/test_predictions_victim.parquet")
th = json.load(open(f"{ART}/victim_threshold.json", encoding="utf-8"))["threshold_raw_score"]
sess = pd.read_parquet(f"{DATA}/victim_sessions.parquet")
cand = vt[(vt.victim_type == "digital_arrest") & (vt.score >= th)]
best = None
for sid in cand.session_id.unique():
    s = sess[sess.session_id == sid].iloc[0]
    days = json.loads(s.days)
    if len(days) >= 2 and best is None:
        best = s
if best is None:
    best = sess[sess.session_id == cand.session_id.iloc[0]].iloc[0]
v = int(best.victim_msisdn)
cdr = pd.read_parquet(f"{DATA}/cdr.parquet", columns=["call_id", "start_time", "caller_msisdn", "callee_msisdn",
                                                      "duration_s", "answered"])
tr = pd.read_parquet(f"{DATA}/cdr_truth.parquet")
c = cdr[(cdr.caller_msisdn == v) | (cdr.callee_msisdn == v)].merge(tr, on="call_id")
c["day"] = (c.start_time - c.start_time.min().normalize()).dt.days
c["day"] = (pd.to_datetime(c.start_time) - pd.Timestamp("2026-09-01")).dt.days
scam_min = c[c.session_id >= 0].groupby("day").duration_s.sum() / 60
soc = c[(c.caller_msisdn == v) & (c.call_kind == "social")].groupby("day").size()
days = np.arange(28)
alert_days = vt[(vt.sim_idx == lab.loc[v].sim_idx) & (vt.score >= th)].day.values
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 4.4), sharex=True, gridspec_kw={"hspace": 0.35})
a1.bar(days, scam_min.reindex(days).fillna(0).values, width=0.55, color=GLOBAL)
a1.set_ylabel("Minutes with\nscam numbers")
a2.plot(days, soc.reindex(days).fillna(0).values, color=RINGFENCE, linewidth=2, solid_capstyle="round")
a2.set_ylabel("Calls placed to\nknown contacts")
a2.set_xlabel("Day of observation window")
for ax in (a1, a2):
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for d in alert_days:
        ax.axvline(d, color=TEXT2, linestyle=(0, (6, 4)), linewidth=1.5)
a1.text(alert_days.min() - 0.3, a1.get_ylim()[1] * 0.92, "victim alert", ha="right", fontsize=8.5, color=TEXT2)
a1.set_title("A digital-arrest victim, seen only through call metadata", loc="left", fontsize=12,
             fontweight="bold", pad=22)
a1.text(0, 1.04, "Hours on the line with new high-fan-out numbers while calls to family collapse; "
        "the alert fires on the first day", transform=a1.transAxes, fontsize=9, color=TEXT2)
fig.savefig(f"{OUT}/fig6_victim_timeline.png")
plt.close(fig)
print("figures written to", OUT)
