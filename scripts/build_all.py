"""One command, any OS (Windows / Mac / Linux): build data + models, then assemble the release.

    python -m scripts.build_all --hf-user <hf> --kaggle-user <kaggle>

Same as `make all` + `prepare_release`. Takes about 2-4 minutes.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(*args):
    print(">", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", *args], cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-user", default="YOUR_HF_USERNAME")
    ap.add_argument("--kaggle-user", default="YOUR_KAGGLE_USERNAME")
    ap.add_argument("--github-user", default="21pravi")
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "artifacts"), exist_ok=True)

    run("ringfence.simulate", "--out", "data")
    run("scripts.build_features", "--data", "data")
    print("> training", flush=True)
    with open(os.path.join(ROOT, "artifacts", "train_log.json"), "w") as f:
        subprocess.run([sys.executable, "-m", "ringfence.train", "--data", "data", "--out", "artifacts"],
                       cwd=ROOT, check=True, stdout=f)
    tmp = tempfile.mkdtemp()
    run("scripts.transfer_test", "--models", "artifacts", "--out", os.path.join(tmp, "transfer"))
    sample = os.path.join(tmp, "sample")
    run("ringfence.simulate", "--out", sample, "--seed", "7", "--scale", "0.25")
    dst = os.path.join(ROOT, "app", "sample_world")
    os.makedirs(dst, exist_ok=True)
    for f in ["cdr", "subscribers", "daily_usage", "cells"]:
        shutil.copy(os.path.join(sample, f"{f}.parquet"), dst)
    shutil.copy(os.path.join(sample, "labels.parquet"), os.path.join(dst, "_answer_key_labels.parquet"))
    subprocess.run([sys.executable, "scripts/make_figures.py"], cwd=ROOT, check=True)
    run("scripts.prepare_release", "--hf-user", a.hf_user, "--kaggle-user", a.kaggle_user,
        "--github-user", a.github_user)
    shutil.rmtree(tmp, ignore_errors=True)
    print("\nDone. README.md and docs/IDEA.md now carry your links; release/ is ready for Hugging Face and Kaggle.")


if __name__ == "__main__":
    main()
