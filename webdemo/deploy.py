"""Assemble (and optionally upload) the Hugging Face Space.

  python webdemo/deploy.py --build-only            # just build ./space_build to inspect/test
  python webdemo/deploy.py --repo YOUR_HF_NAME/speech-assist-ai   # build + upload

Uploading needs your Hugging Face token: run `huggingface-cli login` once (or set HF_TOKEN).
Needs models/stammer_clf_tiny.pkl (see the README, "Getting the audio model").
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {"gui.py", "audio.py", "report.py", "__pycache__"}      # not used by the web demo


def build(out: Path):
    model = ROOT / "models" / "stammer_clf_tiny.pkl"
    if not model.exists():
        sys.exit(f"Missing {model}. Build it first (README: Getting the audio model).")
    if out.exists():
        shutil.rmtree(out)
    (out / "models").mkdir(parents=True)
    shutil.copytree(ROOT / "speech_assist", out / "speech_assist",
                    ignore=lambda d, names: [n for n in names if n in SKIP or n.endswith(".pyc")])
    shutil.copy(model, out / "models" / model.name)
    for name, dest in (("app.py", "app.py"), ("requirements.txt", "requirements.txt"),
                       ("README.md", "README.md")):
        shutil.copy(ROOT / "webdemo" / name, out / dest)
    print("built", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", help="Hugging Face Space id, e.g. yourname/speech-assist-ai")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "space_build"))
    a = ap.parse_args()
    out = Path(a.out)
    build(out)
    if a.build_only:
        return
    if not a.repo:
        sys.exit("Pass --repo yourname/speech-assist-ai (or use --build-only).")
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(a.repo, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.upload_folder(folder_path=str(out), repo_id=a.repo, repo_type="space")
    print("uploaded: https://huggingface.co/spaces/" + a.repo)


if __name__ == "__main__":
    main()
