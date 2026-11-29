"""Turn every clip into a feature vector using Whisper's (pre-trained) audio encoder.

  python evaluation/extract_embeddings.py --model tiny

The encoder sees the raw sound, so unlike the transcript it still "hears" blocks,
prolongations and repeated sounds that Whisper drops from the text. Per clip we keep
the first 3 s of encoder output (150 frames) and summarise it as:
  mean of each second (3 x d) + std over time (d) + max over time (d)  = 5d numbers.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from speech_assist.classifier import clip_features  # noqa: E402
from speech_assist.transcriber import _allow_blocked_av  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=r"D:\datasets\sep28k\subset_manifest.csv")
    ap.add_argument("--model", default="tiny")
    a = ap.parse_args()

    _allow_blocked_av()
    from faster_whisper import WhisperModel
    from faster_whisper.audio import pad_or_trim

    model = WhisperModel(a.model, device="cpu", compute_type="int8")
    fe = model.feature_extractor
    rows = list(csv.DictReader(open(a.manifest, newline="", encoding="utf-8")))
    feats, t0 = [], time.time()
    for i, r in enumerate(rows, 1):
        audio, _ = sf.read(r["file"], dtype="float32")
        mel = pad_or_trim(fe(audio), 3000)              # Whisper expects 30 s of frames
        enc = np.array(model.encode(mel))[0]            # (1500, d)
        feats.append(clip_features(enc))
        if i % 100 == 0 or i == len(rows):
            print(f"  {i}/{len(rows)}  ({(time.time() - t0) / i:.2f}s/clip)", flush=True)
    out = Path(a.manifest).with_name(f"emb_{a.model}.npz")
    np.savez(out, X=np.stack(feats), files=np.array([r["file"] for r in rows]))
    print("saved", out, np.stack(feats).shape)


if __name__ == "__main__":
    main()
