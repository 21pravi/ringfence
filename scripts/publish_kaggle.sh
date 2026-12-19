#!/usr/bin/env bash
# Publish the Kaggle dataset, then the notebook that uses it.
# Needs ~/.kaggle/kaggle.json (Kaggle > Settings > API > Create New Token) and `pip install kaggle`.
# Run `python -m scripts.prepare_release --kaggle-user <you> ...` first.
set -euo pipefail
cd "$(dirname "$0")/../release/kaggle_dataset"
ID=$(python3 -c 'import json; print(json.load(open("dataset-metadata.json"))["id"])')
if kaggle datasets status "$ID" >/dev/null 2>&1; then
  kaggle datasets version -p . -m "RingFence update" --dir-mode zip
else
  kaggle datasets create -p . --dir-mode zip
fi
echo "Dataset: https://www.kaggle.com/datasets/$ID"
echo "Waiting 90s for Kaggle to process the dataset before pushing the notebook..."
sleep 90
cd ../kaggle_notebook
kaggle kernels push -p .
echo "Notebook pushed. Open it on Kaggle, press 'Save Version' > 'Save & Run All' if it has not run yet."
