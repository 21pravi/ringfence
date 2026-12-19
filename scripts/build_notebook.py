"""Build (and optionally execute) the self-contained Kaggle notebook."""
import argparse
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/notebooks/ringfence_kaggle.ipynb"

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# RingFence: catching scam-calling SIMs and their victims from call metadata

Indians reported about **Rs 19,800 crore** lost to cyber fraud in 2025. Investment scams caused 77% of it and "digital arrest" scams 8%, and both run on mobile SIMs. This notebook trains and evaluates the RingFence models end to end on the **RingFence-CDR-IN** dataset: synthetic Indian telecom CDRs with scam rings, evasive tactics, hard-negative legit users, and victim-day labels.

It covers four things:
1. why volume rules fail (they hurt delivery riders and telemarketers, and miss digital-arrest callers),
2. **evasion-aware augmentation**: a fix for shortcut learning that otherwise breaks detection of unseen "low-and-slow" rings,
3. **per-group conformal tiers**: a guaranteed cap on false actions for every user group,
4. a **victim-in-session alert** that flags people while they are still on a scam call.

Code, simulator, models and live demo: see the dataset page for links. Everything here runs on CPU in about a minute.
""")
code("""
import glob, json, os, math
import numpy as np, pandas as pd, lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import GroupKFold

hits = glob.glob('/kaggle/input/**/features_sim.parquet', recursive=True) + glob.glob('../data/features_sim.parquet') + glob.glob('data/features_sim.parquet')
DATA = os.path.dirname(hits[0])
print('data folder:', DATA)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#e7e7e7', 'xtick.color': '#666666', 'ytick.color': '#666666',
                     'axes.labelcolor': '#666666'})
BLUE, ORANGE, AQUA, GREY = '#257de0', '#f47230', '#00b894', '#9c9c9c'
""")
md("## 1. The data")
code("""
X = pd.read_parquet(f'{DATA}/features_sim.parquet')
lab = pd.read_parquet(f'{DATA}/labels.parquet')
subs = pd.read_parquet(f'{DATA}/subscribers.parquet')[['sim_idx', 'segment']]
df = X.merge(lab.drop(columns='msisdn'), on='sim_idx').merge(subs, on='sim_idx')
print(json.load(open(f'{DATA}/meta.json')))
pd.crosstab(df.archetype, df.split)
""")
code("""
cols = ['out_per_day', 'reciprocity', 'new_callee_frac', 'sim_age_days', 'imei_sim_degree_max', 'block_cohort', 'lead_overlap_max']
df.groupby(['archetype', 'evasive'])[cols].median().round(2)
""")
md("""
Hard negatives sit right next to scam SIMs on the obvious axes. Delivery riders and field sales agents call many strangers, and few of those people call back. That is what investment-scam SIMs do too.
""")
code("""
fig, ax = plt.subplots(figsize=(8, 4.5))
groups = [('legit: personal / elderly', df.archetype.isin(['personal', 'elderly']), GREY, 4),
          ('legit: riders, sales agents, telemarketers', df.archetype.isin(['gig_delivery', 'field_sales_agent', 'registered_telemarketer']), ORANGE, 10),
          ('scam SIMs', df.label_scam == 1, BLUE, 12)]
for name, m, c, s in groups:
    d = df[m].sample(min(m.sum(), 3000), random_state=0)
    ax.scatter(d.out_per_day, d.reciprocity, s=s, color=c, alpha=0.6, label=name, edgecolor='white', linewidth=0.3)
ax.set_xscale('log'); ax.set_xlabel('outgoing calls per active day (log)'); ax.set_ylabel('share of callees who ever call back')
ax.legend(frameon=False, fontsize=8); ax.set_title('Volume and reciprocity alone do not separate scam SIMs from busy legit users', loc='left', fontsize=10)
plt.show()
""")
md("## 2. Baseline: a volume rule")
code("""
te = df[df.split == 'test'].copy()
def rates(flag, d):
    out = {f'fpr_{g}': flag[(d.archetype == g).values].mean() for g in ['personal', 'elderly', 'new_sim_legit', 'field_sales_agent', 'gig_delivery', 'registered_telemarketer', 'corporate_bulk']}
    s = d.label_scam.values == 1
    out.update(recall_all=flag[s].mean(), recall_evasive=flag[s & d.evasive.values].mean(),
               recall_digital_arrest=flag[(d.scam_type == 'digital_arrest').values].mean(), fpr_all=flag[~s].mean())
    return pd.Series(out).round(4)
rule = (te.out_per_day > 50).values
rates(rule, te)
""")
md("""
The rule flags every registered telemarketer and about one rider in eight. It catches **no** digital-arrest callers, who make few but very long calls, and **no** evasive ring.

## 3. Risk model and the shortcut problem
""")
code("""
spec_cols = [c for c in X.columns if c != 'sim_idx']
PROVENANCE = ['agent_acts_180d', 'agent_burst_7d', 'agent_new_share', 'agent_same_week', 'block_cohort', 'n_imei', 'imei_sim_degree_max']
GRAPH = ['lead_overlap_max', 'lead_overlap_n', 'onnet_partners', 'nbr_out_per_day', 'nbr_sim_age', 'nbr_lead_overlap', 'nbr_imei_degree', 'ring_density']
BEHAVIOURAL = [c for c in spec_cols if c not in PROVENANCE + GRAPH]
SCRUBBABLE = PROVENANCE + ['nbr_imei_degree', 'sim_age_days']
P = dict(objective='binary', learning_rate=0.05, num_leaves=15, min_data_in_leaf=20, feature_fraction=0.7,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, scale_pos_weight=5.0, verbose=-1, seed=7, deterministic=True)

def eaa(tr, feats, copies=2, seed=7):
    # evasion-aware augmentation: scam SIMs re-drawn with a legit SIM's scrubbable provenance
    rng = np.random.default_rng(seed); scam, legit = tr[tr.label_scam == 1], tr[tr.label_scam == 0]
    cols = [c for c in SCRUBBABLE if c in feats]; aug = []
    for _ in range(copies):
        a = scam.copy(); a[cols] = legit.sample(len(a), replace=True, random_state=int(rng.integers(1 << 31)))[cols].values; aug.append(a)
    out = pd.concat([tr] + aug, ignore_index=True)
    return out, np.r_[np.ones(len(tr)), np.full(len(out) - len(tr), 1 / copies)]

def fit(d, feats, augment=False):
    w = None
    if augment: d, w = eaa(d, feats)
    return lgb.train(P, lgb.Dataset(d[feats], d.label_scam, weight=w), 400)

tr = df[df.split == 'train']
y, ev = te.label_scam.values, te.evasive.values
sub_ev = (y == 0) | ev
models, rows = {}, []
for name, feats, aug in [('behaviour only', BEHAVIOURAL, False), ('all features', spec_cols, False), ('all features + EAA', spec_cols, True)]:
    m = fit(tr, feats, aug); s = m.predict(te[feats]); models[name] = (m, feats, s)
    rows.append(dict(model=name, pr_auc=average_precision_score(y, s), pr_auc_evasive=average_precision_score(y[sub_ev], s[sub_ev])))
pd.DataFrame(rows).round(3)
""")
code("""
fig, ax = plt.subplots(figsize=(6.5, 4))
for (name, (m, feats, s)), c in zip(models.items(), [GREY, ORANGE, BLUE]):
    p, r, _ = precision_recall_curve(y[sub_ev], s[sub_ev]); ax.plot(r, p, color=c, lw=2, label=name)
ax.set_xlabel('recall on unseen low-and-slow rings'); ax.set_ylabel('precision'); ax.legend(frameon=False)
ax.set_title('Evasion-aware augmentation removes the provenance shortcut', loc='left', fontsize=10); plt.show()
""")
md("""
Adding provenance features (shared handsets, bulk number blocks, retailer bursts) makes the model **worse** on evasive rings. These features separate the training farms perfectly, so the model stops learning behaviour. EAA trains on scam SIMs with those artefacts scrubbed, which restores behavioural learning while keeping provenance for the farms that do show it.

## 4. Action tiers with a per-group guarantee
""")
code("""
risk, feats, score = models['all features + EAA']
te['score'] = score
cal = df[(df.split == 'calib') & (df.label_scam == 0)].copy()
cal['score'] = risk.predict(cal[feats])

def group_key(d):
    cold = (d.out_per_day >= 15) & (d.new_callee_frac >= 0.5)
    prof = np.where(cold, 'cold_caller', np.where(d.sim_age_days < 90, 'new_sim', np.where(d.out_per_day < 3, 'low_volume', 'regular')))
    return d.segment.values + '|' + prof

def threshold(s, alpha):
    s = np.sort(s); k = math.ceil((len(s) + 1) * (1 - alpha))
    return np.inf if k > len(s) else s[k - 1]

alpha = 0.01
cal['g'], te['g'] = group_key(cal), group_key(te)
th = {g: threshold(cal[cal.g == g].score.values, alpha) for g in cal.g.unique()}
mondrian = te.score.values > te.g.map(th).fillna(np.inf).values
glob_flag = te.score.values > threshold(cal.score.values, alpha)
pd.DataFrame({'volume rule': rates(rule, te), 'single global threshold (1%)': rates(glob_flag, te),
              'per-group conformal (1%)': rates(mondrian, te)})
""")
md("""
At the same overall budget, a single global threshold puts almost all the false re-verifications on minority profiles: registered telemarketers and field sales agents, while ordinary users see almost none. Calibrating per group keeps every group near alpha = 1% and still catches every scam SIM, evasive rings included.

## 5. Victim-in-session alert
""")
code("""
V = pd.read_parquet(f'{DATA}/features_victim_day.parquet')
pos = pd.read_parquet(f'{DATA}/labels_victim_day.parquet')
V = V.merge(lab[['sim_idx', 'split', 'label_scam']], on='sim_idx')
V = V[V.label_scam == 0].merge(pos, on=['sim_idx', 'day'], how='left')
V['y'] = V.victim_type.notna().astype(int)

# counterparty risk without leakage: out-of-fold (ring-grouped) scores for train SIMs, final model for the rest
trr = tr.reset_index(drop=True)
grp = np.where(trr.ring_id >= 0, trr.ring_id, 100000 + trr.sim_idx)
oof = np.zeros(len(trr))
for a, b in GroupKFold(5).split(trr, groups=grp):
    oof[b] = fit(trr.iloc[a], feats, True).predict(trr.iloc[b][feats])
rest = df[df.split != 'train']
rs = pd.concat([pd.Series(oof, index=trr.sim_idx), pd.Series(risk.predict(rest[feats]), index=rest.sim_idx)])
msisdn_risk = pd.Series(rs.values, index=lab.set_index('sim_idx').loc[rs.index].msisdn.values)
V['cp_risk'] = V.cp_msisdn.map(msisdn_risk).fillna(-1.0)

VF = [c for c in V.columns if c not in ['sim_idx', 'cp_msisdn', 'day', 'split', 'label_scam', 'victim_type', 'session_id', 'y']]
VP = dict(objective='binary', learning_rate=0.03, num_leaves=7, min_data_in_leaf=50, feature_fraction=0.8,
          bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=7, deterministic=True)
vtr, vte = V[V.split != 'test'], V[V.split == 'test'].copy()
vm = lgb.train(VP, lgb.Dataset(vtr[VF], vtr.y), 400)
vte['score'] = vm.predict(vte[VF])
budget = int(round((lab[(lab.split == 'test') & (lab.label_scam == 0)].shape[0]) * 21 / 1000))   # 1 alert per 1,000 subscriber-days
thr = np.sort(vte.score.values)[::-1][budget - 1]; a = vte.score >= thr
da = vte[(vte.y == 1) & (vte.victim_type == 'digital_arrest')].sort_values('day').drop_duplicates('session_id')
print(f'PR-AUC {average_precision_score(vte.y, vte.score):.3f}')
print(f'{a.sum()} alerts: precision {vte.y[a].mean():.2f}, recall {a[vte.y == 1].mean():.2f}')
print(f'digital-arrest sessions alerted on their first day: {(da.score >= thr).mean():.0%}')
""")
code("""
imp = pd.Series(vm.feature_importance('gain'), index=VF).sort_values()
imp.div(imp.sum()).tail(10).plot.barh(color=BLUE, figsize=(6, 3.5), title='Victim alert: top signals (gain share)'); plt.show()
""")
md("""
The strongest victim-side signal is the **counterparty's own risk score** from the SIM model, so the two models reinforce each other. After that come the counterparty's fan-out and call pattern, the minutes spent on the line, and isolation (calls to known contacts drop).

## Takeaways

- Telecom metadata alone is enough to catch scam farms and to see victims while they are still on the call. No content is read.
- Models trained on today's farms learn shortcuts. **Evasion-aware augmentation** removes them.
- Fairness can be **guaranteed per group** with conformal calibration, instead of hoping one global threshold is fair to everyone.
- The data is synthetic. The pipeline reads a standard CDR schema, so an operator can retrain on its own records without code changes.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                               "language": "python"}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if a.execute:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": ROOT}}).execute()
    nbf.write(nb, OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
