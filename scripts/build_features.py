"""Build feature tables from the raw dataset (each task in its own process to keep memory low)."""
import argparse
import subprocess
import sys
import time

import pandas as pd


def sim(data):
    from ringfence import features as F
    cdr, subs, du, cells = F.load(data)
    X = F.build_sim_features(cdr, subs, du, cells)
    X.to_parquet(f"{data}/features_sim.parquet", index=False)
    print("features_sim", X.shape)


def victim(data):
    from ringfence import features as F
    cdr = pd.read_parquet(f"{data}/cdr.parquet", columns=[
        "start_time", "caller_msisdn", "callee_msisdn", "duration_s", "answered"])
    subs = pd.read_parquet(f"{data}/subscribers.parquet")
    V = F.build_victim_features(cdr, subs)
    V.to_parquet(f"{data}/features_victim_day.parquet", index=False)
    print("features_victim_day", V.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--task", choices=["sim", "victim", "all"], default="all")
    a = ap.parse_args()
    if a.task == "all":
        for t in ("sim", "victim"):
            t0 = time.time()
            subprocess.run([sys.executable, "-m", "scripts.build_features", "--data", a.data, "--task", t], check=True)
            print(f"  {t} done in {time.time() - t0:.0f}s")
    else:
        {"sim": sim, "victim": victim}[a.task](a.data)
