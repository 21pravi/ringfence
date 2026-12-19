"""Publish the dataset, model and Space to Hugging Face.

Needs a write token: run `huggingface-cli login` once, or set HF_TOKEN.
Run `python -m scripts.prepare_release --hf-user <you> ...` first.
"""
import argparse

from huggingface_hub import HfApi

ap = argparse.ArgumentParser()
ap.add_argument("--hf-user", required=True)
ap.add_argument("--only", choices=["dataset", "model", "space"], nargs="*")
ap.add_argument("--private", action="store_true")
a = ap.parse_args()
api = HfApi()
targets = [
    ("dataset", "release/hf_dataset", f"{a.hf_user}/ringfence-cdr-in", {}),
    ("model", "release/hf_model", f"{a.hf_user}/ringfence-scam-sim-detector", {}),
    ("space", "release/hf_space", f"{a.hf_user}/ringfence-console", {"space_sdk": "gradio"}),
]
for kind, folder, repo, extra in targets:
    if a.only and kind not in a.only:
        continue
    api.create_repo(repo, repo_type=kind, exist_ok=True, private=a.private, **extra)
    api.upload_folder(folder_path=folder, repo_id=repo, repo_type=kind,
                      commit_message="RingFence release")
    url = {"dataset": "datasets/", "model": "", "space": "spaces/"}[kind]
    print(f"{kind:8s} https://huggingface.co/{url}{repo}")
