"""Measure the stammer detector against labelled SEP-28k clips.

  python evaluation/evaluate.py --model tiny              # run Whisper once, cache words
  python evaluation/evaluate.py --model tiny --set block_gap_s=0.6 hidden_voiced_min_s=0.1
  python evaluation/evaluate.py --model tiny --limit 100   # quick smoke test

Ground truth: a class is "true" for a clip when >= 2 of the 3 annotators chose it.
Reports precision / recall / F1 per class (plain accuracy is misleading: most clips
are fluent). Transcripts are cached, so re-running with new thresholds is fast.
"""
import argparse
import csv
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from speech_assist.config import Config  # noqa: E402
from speech_assist.stammer import Word, detect  # noqa: E402

CLASSES = ["Prolongation", "Block", "SoundRep", "WordRep", "Interjection"]
# our detector's event kinds -> SEP-28k classes
KIND_TO_CLASS = {"prolongation": "Prolongation", "block": "Block",
                 "sound_repetition": "SoundRep", "hidden_repetition": "SoundRep",
                 "repetition": "WordRep", "filler": "Interjection"}


def load_manifest(path, limit=None):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    return rows[:limit] if limit else rows


def truth(row):
    return {c for c in CLASSES if int(row[c]) >= 2}


def transcribe_all(rows, model, cache_path):
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [r for r in rows if r["file"] not in cache]
    if todo:
        from speech_assist.transcriber import Transcriber
        tr = Transcriber(Config(model_size=model))
        t0 = time.time()
        for i, r in enumerate(todo, 1):
            audio, sr = sf.read(r["file"], dtype="float32")
            t1 = time.time()
            words = tr.transcribe(audio)
            cache[r["file"]] = {"words": [[w.text, w.start, w.end] for w in words],
                                "secs": time.time() - t1}
            if i % 50 == 0 or i == len(todo):
                print(f"  transcribed {i}/{len(todo)}  ({(time.time() - t0) / i:.2f}s/clip)",
                      flush=True)
                cache_path.write_text(json.dumps(cache))
    return cache


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def evaluate(rows, cache, cfg):
    stats = {c: [0, 0, 0] for c in CLASSES + ["ANY stutter (no interjection)",
                                               "ANY disfluency"]}
    n_fluent = fp_fluent = 0
    for r in rows:
        audio, _ = sf.read(r["file"], dtype="float32")
        words = [Word(t, s, e) for t, s, e in cache[r["file"]]["words"]]
        pred = {KIND_TO_CLASS[e.kind] for e in detect(words, cfg, audio)}
        true = truth(r)
        for c in CLASSES:
            s = stats[c]
            s[0] += c in pred and c in true
            s[1] += c in pred and c not in true
            s[2] += c not in pred and c in true
        for name, keep in (("ANY stutter (no interjection)", lambda x: x - {"Interjection"}),
                           ("ANY disfluency", lambda x: x)):
            p_, t_ = bool(keep(pred)), bool(keep(true))
            s = stats[name]
            s[0] += p_ and t_
            s[1] += p_ and not t_
            s[2] += (not p_) and t_
        if not true:
            n_fluent += 1
            fp_fluent += bool(pred - {"Interjection"})
    return stats, n_fluent, fp_fluent


def report(rows, stats, n_fluent, fp_fluent, cache, model):
    lines = [f"Model: whisper-{model}   clips: {len(rows)}   (fluent clips: {n_fluent})", "",
             f"{'class':<32}{'support':>8}{'precision':>11}{'recall':>9}{'F1':>7}"]
    for name, (tp, fp, fn) in stats.items():
        p, r, f = prf(tp, fp, fn)
        lines.append(f"{name:<32}{tp + fn:>8}{p:>11.2f}{r:>9.2f}{f:>7.2f}")
    lines += ["", f"False alarm rate on fluent clips (any non-filler event): "
                  f"{fp_fluent}/{n_fluent} = {fp_fluent / max(n_fluent, 1):.1%}",
              f"Mean Whisper time per 3 s clip: "
              f"{np.mean([cache[r['file']]['secs'] for r in rows]):.2f}s"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=r"D:\datasets\sep28k\subset_manifest.csv")
    ap.add_argument("--model", default="tiny")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override Config thresholds, e.g. block_gap_s=0.6")
    a = ap.parse_args()

    rows = load_manifest(a.manifest, a.limit)
    cache_path = Path(a.manifest).with_name(f"cache_{a.model}.json")
    cache = transcribe_all(rows, a.model, cache_path)

    cfg = Config(model_size=a.model)
    over = {k: type(getattr(cfg, k))(v) for k, v in (s.split("=") for s in a.set)}
    cfg = replace(cfg, **over)
    if over:
        print("overrides:", over)
    stats, n_fluent, fp_fluent = evaluate(rows, cache, cfg)
    text = report(rows, stats, n_fluent, fp_fluent, cache, a.model)
    print("\n" + text)
    if not a.limit:
        Path(a.manifest).with_name(f"results_{a.model}.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
