"""Render docs from metrics and assemble upload-ready folders for Hugging Face and Kaggle.

    python -m scripts.prepare_release --hf-user <hf> --kaggle-user <kaggle> --github-user <gh>

Writes
  README.md, docs/IDEA.md                         (rendered from templates/ with real numbers)
  release/hf_dataset/   -> huggingface.co/datasets/<hf>/ringfence-cdr-in
  release/hf_model/     -> huggingface.co/<hf>/ringfence-scam-sim-detector
  release/hf_space/     -> huggingface.co/spaces/<hf>/ringfence-console
  release/kaggle_dataset/   -> kaggle.com/datasets/<kaggle>/ringfence-cdr-in
  release/kaggle_notebook/  -> kaggle.com/code/<kaggle>/ringfence-scam-sim-and-victim-detection
"""
import argparse
import json
import os
import re
import shutil

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_ID, MODEL_ID, SPACE_ID, NOTEBOOK_ID = ("ringfence-cdr-in", "ringfence-scam-sim-detector",
                                               "ringfence-console", "ringfence-scam-sim-and-victim-detection")
DATA_FILES = ["cdr.parquet", "cdr_truth.parquet", "subscribers.parquet", "labels.parquet", "daily_usage.parquet",
              "cells.parquet", "victim_sessions.parquet", "features_sim.parquet", "features_victim_day.parquet",
              "labels_victim_day.parquet", "meta.json"]
MODEL_FILES = ["risk_model.txt", "risk_model_no_eaa.txt", "risk_model_behavioural_only.txt", "type_model.txt",
               "victim_model.txt", "conformal_thresholds.json", "victim_threshold.json", "feature_spec.json",
               "metrics.json", "transfer_metrics.json"]


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def tokens(hf, kg, gh):
    M = json.load(open(f"{ROOT}/artifacts/metrics.json", encoding="utf-8"))
    meta = json.load(open(f"{ROOT}/data/meta.json", encoding="utf-8"))
    tr = json.load(open(f"{ROOT}/artifacts/transfer_metrics.json", encoding="utf-8"))
    a, b, rg = M["task_a_scam_sim"], M["task_b_victim_alert"], M["ring_discovery"]
    ab = a["ablation"]
    cx = a["conformal"]["segment_x_calling_profile"]["tiers"]
    rv, su = cx["reverify"], cx["suspend_and_reverify"]
    ru, gl = a["rules"]["rule_volume_50"], a["global_threshold_1pct"]
    op = b["operating_points"]["budget_1_per_1000_subscriber_days"]
    same = b["operating_points"]["same_alerts_as_rule"]
    t = {
        "HF_USER": hf, "KAGGLE_USER": kg, "GITHUB_USER": gh,
        "DATASET_ID": DATASET_ID, "MODEL_ID": MODEL_ID, "SPACE_ID": SPACE_ID, "NOTEBOOK_ID": NOTEBOOK_ID,
        "HF_DATASET_URL": f"https://huggingface.co/datasets/{hf}/{DATASET_ID}",
        "HF_MODEL_URL": f"https://huggingface.co/{hf}/{MODEL_ID}",
        "HF_SPACE_URL": f"https://huggingface.co/spaces/{hf}/{SPACE_ID}",
        "KAGGLE_DATASET_URL": f"https://www.kaggle.com/datasets/{kg}/{DATASET_ID}",
        "KAGGLE_NOTEBOOK_URL": f"https://www.kaggle.com/code/{kg}/{NOTEBOOK_ID}",
        "GITHUB_URL": f"https://github.com/{gh}/ringfence",
        "N_SIMS": f"{meta['n_sims']:,}", "N_SCAM": f"{meta['n_scam_sims']:,}", "N_RINGS": str(meta["n_rings"]),
        "N_EVASIVE_RINGS": str(meta["n_evasive_rings"]), "N_CALLS": f"{meta['n_calls'] / 1e6:.1f}M",
        "N_CALLS_FULL": f"{meta['n_calls']:,}", "N_VICTIM_SESSIONS": str(meta["n_victim_sessions"]),
        "N_ONNET_VICTIMS": str(meta["n_onnet_victims"]), "N_DAYS": str(meta["n_days"]),
        "N_TEST": f"{a['n_test']:,}", "N_TEST_SCAM": str(a["n_test_scam"]), "N_TEST_EVASIVE": str(a["n_test_evasive"]),
        "N_TRAIN": f"{a['n_train']:,}", "N_CALIB": f"{a['n_calib']:,}",
        "PR_AUC": f"{ab['full+EAA']['pr_auc']:.3f}", "ROC_AUC": f"{ab['full+EAA']['roc_auc']:.4f}",
        "PR_AUC_EV": f"{ab['full+EAA']['pr_auc_evasive']:.2f}",
        "PR_AUC_EV_NOEAA": f"{ab['full']['pr_auc_evasive']:.2f}",
        "PR_AUC_EV_BEHAV": f"{ab['behavioural']['pr_auc_evasive']:.2f}",
        "PR_AUC_EV_PROV": f"{ab['behavioural+provenance']['pr_auc_evasive']:.2f}",
        "PR_AUC_NOEAA": f"{ab['full']['pr_auc']:.3f}", "PR_AUC_BEHAV": f"{ab['behavioural']['pr_auc']:.3f}",
        "R01": pct(ab["full+EAA"]["recall_at_fpr_0p1pct"]), "R01_NOEAA": pct(ab["full"]["recall_at_fpr_0p1pct"]),
        "R01_BEHAV": pct(ab["behavioural"]["recall_at_fpr_0p1pct"]),
        "R1": pct(ab["full+EAA"]["recall_at_fpr_1pct"]), "R1_EV": pct(ab["full+EAA"]["recall_evasive_at_fpr_1pct"]),
        "RV_RECALL": pct(rv["recall_all"]), "RV_RECALL_DA": pct(rv["recall_digital_arrest"]), "RV_RECALL_EV": pct(rv["recall_evasive"]), "RV_FPR": pct(rv["fpr_all_legit"], 2),
        "SU_RECALL": pct(su["recall_all"]), "SU_FPR": pct(su["fpr_all_legit"], 2),
        "RULE_RECALL": pct(ru["recall_all"]), "RULE_RECALL_DA": pct(ru["recall_digital_arrest"]),
        "RULE_RECALL_EV": pct(ru["recall_evasive"]), "RULE_FPR": pct(ru["fpr_all_legit"], 1),
        "RULE_FPR_GIG": pct(ru["fpr_gig_delivery"], 1), "RULE_FPR_TM": pct(ru["fpr_registered_telemarketer"]),
        "GL_FPR_TM": pct(gl["fpr_registered_telemarketer"]), "GL_FPR_FS": pct(gl["fpr_field_sales_agent"], 1),
        "RF_FPR_TM": pct(rv["fpr_registered_telemarketer"], 1), "RF_FPR_FS": pct(rv["fpr_field_sales_agent"], 1),
        "RF_FPR_GIG": pct(rv["fpr_gig_delivery"], 1), "RF_FPR_ELD": pct(rv["fpr_elderly"], 1),
        "RF_FPR_NEW": pct(rv["fpr_new_sim_legit"], 1), "RF_FPR_CORP": pct(rv["fpr_corporate_bulk"], 1),
        "SEG_FPR_FS": pct(a["conformal"]["segment"]["tiers"]["reverify"]["fpr_field_sales_agent"], 1),
        "TYPE_ACC": pct(a["type_model"]["accuracy"]), "TYPE_F1": f"{a['type_model']['macro_f1']:.2f}",
        "TYPE_ACC_EV": pct(a["type_model"]["accuracy_evasive"]),
        "V_PR_AUC": f"{b['pr_auc']:.2f}", "V_PR_AUC_NOCP": f"{b['pr_auc_without_cp_risk']:.2f}",
        "V_PREC": pct(op["precision"]), "V_REC": pct(op["recall"]),
        "V_REC_DA": pct(op["recall_by_type"].get("digital_arrest", 0)),
        "V_REC_INV": pct(op["recall_by_type"].get("investment_task", 0)),
        "V_DA_DAY1": pct(b.get("digital_arrest_caught_on_first_day", 0)),
        "V_DA_ANY": pct(b.get("digital_arrest_sessions_caught_any_day", 0)),
        "V_ALERTS": str(op["alerts"]), "V_SUBDAYS": f"{b['n_test_subscriber_days']:,}",
        "V_RULE_PREC": pct(b["rule_long_new_number"]["precision"]), "V_RULE_REC": pct(b["rule_long_new_number"]["recall"]),
        "V_RULE_ALERTS": str(b["rule_long_new_number"]["alerts"]),
        "V_SAME_PREC": pct(same["precision"]), "V_SAME_REC": pct(same["recall"]),
        "V_FILTER_REC": pct(b["candidate_filter_recall"]), "V_CAND": f"{b['candidate_rows']:,}",
        "RING_N": str(rg["n_clusters"]), "RING_PURITY": pct(rg["weighted_purity"]),
        "RING_FOUND": str(rg["rings_found"]), "RING_LEGIT": str(rg["legit_sims_in_clusters"]),
        "RING_EV_FOUND": str(rg["evasive_rings_found"]), "RING_EV_TOTAL": str(rg["evasive_rings_total"]),
        "TR_SIMS": f"{tr['n_sims']:,}", "TR_SCAM": str(tr["n_scam"]), "TR_PR_AUC": f"{tr['pr_auc']:.3f}",
        "TR_RECALL": pct(tr["reverify_or_above"]["recall"]), "TR_FPR": pct(tr["reverify_or_above"]["fpr_legit"], 2),
        "TR_VICTIMS": str(tr["victim_alerts"]["victims"]), "TR_VICTIMS_ALERTED": str(tr["victim_alerts"]["victims_alerted"]),
    }
    return t


def render(src, dst, t):
    s = open(src, encoding="utf-8").read()
    s = re.sub(r"\{\{(\w+)\}\}", lambda m: t[m.group(1)], s)
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    open(dst, "w", encoding="utf-8").write(s)


def victim_labels_table():
    from ringfence.train import victim_labels
    pos = victim_labels(f"{ROOT}/data")
    pos.to_parquet(f"{ROOT}/data/labels_victim_day.parquet", index=False)


def console_tables(space_art):
    te = pd.read_parquet(f"{ROOT}/artifacts/test_predictions_sim.parquet")
    te.to_parquet(f"{space_art}/console_sims.parquet", index=False)
    vt = pd.read_parquet(f"{ROOT}/artifacts/test_predictions_victim.parquet")
    th = json.load(open(f"{ROOT}/artifacts/victim_threshold.json", encoding="utf-8"))["threshold_raw_score"]
    lab = pd.read_parquet(f"{ROOT}/data/labels.parquet")[["sim_idx", "msisdn"]]
    al = vt[vt.score >= th].merge(lab, on="sim_idx").sort_values("score", ascending=False)
    al.to_parquet(f"{space_art}/console_victim_alerts.parquet", index=False)
    # per-day timelines for alerted subscribers (minutes on long calls with new numbers vs calls to contacts)
    sims = set(al.sim_idx)
    nums = set(lab[lab.sim_idx.isin(sims)].msisdn)
    cdr = pd.read_parquet(f"{ROOT}/data/cdr.parquet", columns=["start_time", "caller_msisdn", "callee_msisdn",
                                                               "duration_s", "answered"])
    cdr = cdr[cdr.caller_msisdn.isin(nums) | cdr.callee_msisdn.isin(nums)]
    rows = []
    for side, other, out in (("caller_msisdn", "callee_msisdn", True), ("callee_msisdn", "caller_msisdn", False)):
        d = cdr[cdr[side].isin(nums)]
        rows.append(pd.DataFrame({"m": d[side].values, "cp": d[other].values, "out": out,
                                  "day": (d.start_time - pd.Timestamp("2026-09-01")).dt.days.values,
                                  "dur": d.duration_s.values, "ans": d.answered.values}))
    p = pd.concat(rows)
    first = p.groupby(["m", "cp"]).day.min().rename("first")
    p = p.join(first, on=["m", "cp"])
    est = (p.day - p["first"]) >= 3
    lng = p[p.ans & (p.dur >= 480) & ~est].groupby(["m", "day"]).dur.sum().div(60).rename("minutes_unknown_long")
    cc = p[p.out & est].groupby(["m", "day"]).size().rename("calls_to_contacts")
    tl = pd.concat([lng, cc], axis=1).fillna(0).reset_index().rename(columns={"m": "msisdn"})
    tl = tl.merge(lab, on="msisdn")
    tl.to_parquet(f"{space_art}/victim_timelines.parquet", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-user", default="YOUR_HF_USERNAME")
    ap.add_argument("--kaggle-user", default="YOUR_KAGGLE_USERNAME")
    ap.add_argument("--github-user", default="21pravi")
    ap.add_argument("--skip-data", action="store_true", help="do not copy the large parquet files")
    a = ap.parse_args()
    t = tokens(a.hf_user, a.kaggle_user, a.github_user)
    T = f"{ROOT}/templates"
    R = f"{ROOT}/release"

    # ---- repo docs
    render(f"{T}/README.md", f"{ROOT}/README.md", t)
    render(f"{T}/IDEA.md", f"{ROOT}/docs/IDEA.md", t)
    json.dump({k: t[k] for k in ["GITHUB_URL", "HF_DATASET_URL", "HF_MODEL_URL", "HF_SPACE_URL",
                                 "KAGGLE_DATASET_URL", "KAGGLE_NOTEBOOK_URL"]},
              open(f"{ROOT}/release_links.json", "w", encoding="utf-8"), indent=2)

    if not os.path.exists(f"{ROOT}/data/labels_victim_day.parquet"):
        victim_labels_table()
    shutil.rmtree(R, ignore_errors=True)

    # ---- HF dataset
    d = f"{R}/hf_dataset"
    os.makedirs(f"{d}/data", exist_ok=True)
    render(f"{T}/hf_dataset_card.md", f"{d}/README.md", t)
    shutil.copytree(f"{ROOT}/docs/figures", f"{d}/figures")
    shutil.copy(f"{ROOT}/docs/DATASHEET.md", f"{d}/DATASHEET.md")
    if not a.skip_data:
        for f in DATA_FILES:
            shutil.copy(f"{ROOT}/data/{f}", f"{d}/data/{f}")

    # ---- HF model
    m = f"{R}/hf_model"
    os.makedirs(m, exist_ok=True)
    render(f"{T}/hf_model_card.md", f"{m}/README.md", t)
    for f in MODEL_FILES:
        shutil.copy(f"{ROOT}/artifacts/{f}", f"{m}/{f}")
    shutil.copytree(f"{ROOT}/ringfence", f"{m}/ringfence", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(f"{ROOT}/docs/figures", f"{m}/figures")
    shutil.copy(f"{ROOT}/templates/model_example.py", f"{m}/example.py")

    # ---- HF space
    s = f"{R}/hf_space"
    os.makedirs(f"{s}/artifacts", exist_ok=True)
    render(f"{T}/space_README.md", f"{s}/README.md", t)
    render(f"{T}/space_ABOUT.md", f"{s}/ABOUT.md", t)
    shutil.copy(f"{ROOT}/app/app.py", f"{s}/app.py")
    shutil.copy(f"{ROOT}/app/requirements.txt", f"{s}/requirements.txt")
    shutil.copytree(f"{ROOT}/ringfence", f"{s}/ringfence", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(f"{ROOT}/app/sample_world", f"{s}/sample_world")
    for f in ["risk_model.txt", "type_model.txt", "victim_model.txt", "conformal_thresholds.json",
              "victim_threshold.json", "metrics.json", "test_rings.parquet", "test_ring_edges.parquet"]:
        shutil.copy(f"{ROOT}/artifacts/{f}", f"{s}/artifacts/{f}")
    console_tables(f"{s}/artifacts")
    json.dump({"GitHub": t["GITHUB_URL"], "Dataset": t["HF_DATASET_URL"], "Model": t["HF_MODEL_URL"],
               "Kaggle": t["KAGGLE_NOTEBOOK_URL"]}, open(f"{s}/links.json", "w", encoding="utf-8"), indent=2)

    # ---- Kaggle dataset
    k = f"{R}/kaggle_dataset"
    os.makedirs(k, exist_ok=True)
    desc = open(f"{T}/kaggle_dataset_description.md", encoding="utf-8").read()
    desc = re.sub(r"\{\{(\w+)\}\}", lambda x: t[x.group(1)], desc)
    json.dump({
        "title": "RingFence-CDR-IN: Telecom Scam-SIM & Victim Data",
        "subtitle": "Synthetic Indian telecom CDRs: scam rings, evasive tactics and victims",
        "id": f"{a.kaggle_user}/{DATASET_ID}", "licenses": [{"name": "CC-BY-SA-4.0"}],
        "keywords": ["telecommunications", "tabular", "graph", "classification", "india", "fraud detection"],
        "description": desc,
    }, open(f"{k}/dataset-metadata.json", "w", encoding="utf-8"), indent=2)
    if not a.skip_data:
        for f in DATA_FILES:
            shutil.copy(f"{ROOT}/data/{f}", f"{k}/{f}")

    # ---- Kaggle notebook
    n = f"{R}/kaggle_notebook"
    os.makedirs(n, exist_ok=True)
    shutil.copy(f"{ROOT}/notebooks/ringfence_kaggle.ipynb", f"{n}/{NOTEBOOK_ID}.ipynb")
    json.dump({
        "id": f"{a.kaggle_user}/{NOTEBOOK_ID}", "title": "RingFence: Scam-SIM and Victim Detection",
        "code_file": f"{NOTEBOOK_ID}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": False, "enable_gpu": False, "enable_internet": False,
        "dataset_sources": [f"{a.kaggle_user}/{DATASET_ID}"], "competition_sources": [], "kernel_sources": [],
    }, open(f"{n}/kernel-metadata.json", "w", encoding="utf-8"), indent=2)
    print("release/ assembled for", a.hf_user, a.kaggle_user, a.github_user)


if __name__ == "__main__":
    main()
