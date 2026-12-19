"""Publish the Kaggle dataset, then the notebook (any OS). Needs `pip install kaggle` and ~/.kaggle/kaggle.json."""
import json
import os
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ds = os.path.join(ROOT, "release", "kaggle_dataset")
nb = os.path.join(ROOT, "release", "kaggle_notebook")
did = json.load(open(os.path.join(ds, "dataset-metadata.json"), encoding="utf-8"))["id"]
exists = subprocess.run(["kaggle", "datasets", "status", did], capture_output=True).returncode == 0
if exists:
    subprocess.run(["kaggle", "datasets", "version", "-p", ds, "-m", "RingFence update", "--dir-mode", "zip"], check=True)
else:
    subprocess.run(["kaggle", "datasets", "create", "-p", ds, "--dir-mode", "zip"], check=True)
print(f"Dataset: https://www.kaggle.com/datasets/{did}\nWaiting 90s for Kaggle to process it...")
time.sleep(90)
subprocess.run(["kaggle", "kernels", "push", "-p", nb], check=True)
print("Notebook pushed. On Kaggle, use Save Version > Save & Run All if it has not run yet.")
