# Publishing checklist

Works on Windows, Mac and Linux. About 20 minutes; everything except logging in is scripted.

## 0. One-time setup

1. Install Python 3.10+ and Git.
2. In this folder, run:

```bash
pip install -r requirements.txt kaggle
huggingface-cli login            # paste a WRITE token from https://huggingface.co/settings/tokens
```

3. Kaggle: go to Settings > API > Create New Token, then save `kaggle.json` to `~/.kaggle/` (on Windows, `C:\Users\<you>\.kaggle\`).

## 1. Build data, models and upload folders (about 3 minutes)

The 220 MB dataset is not in the zip. This regenerates it exactly, with the same numbers as in the README, and puts your links into every doc:

```bash
python -m scripts.build_all --hf-user <HF_USERNAME> --kaggle-user <KAGGLE_USERNAME>
python -m pytest -q tests        # optional: 14 tests
```

## 2. GitHub

Create an empty repo named `ringfence` at github.com/new. Do not add a README. Then:

```bash
git init
git add .
git commit -m "RingFence: scam-SIM and victim detection from telecom metadata"
git branch -M main
git remote add origin https://github.com/21pravi/ringfence.git
git push -u origin main
```

`.gitignore` keeps the large data files out, which GitHub would reject anyway. Don't use GitHub's drag-and-drop upload after step 1: it ignores `.gitignore` and will try to upload the 180 MB CDR file.

## 3. Hugging Face (dataset, model, live demo)

```bash
python -m scripts.publish_hf --hf-user <HF_USERNAME>
```

The Space is a free static dashboard: the full console with precomputed results, live within a minute. Hugging Face charges for Python (Gradio) Spaces, so the interactive app that scores uploaded CDR files runs locally instead, with `python release/hf_space/app.py`.

## 4. Kaggle (dataset, then notebook)

```bash
python -m scripts.publish_kaggle
```

Open the notebook on Kaggle. If it hasn't run, click **Save Version > Save & Run All**.

## 5. Submit

Paste `docs/IDEA.md` as the idea description. All six links are at the bottom of that file.
