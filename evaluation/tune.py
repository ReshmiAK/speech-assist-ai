"""Tune detector thresholds on one half of the clips, report on the held-out half.

  python evaluation/tune.py --model tiny

Clips are split BY EPISODE (so no speaker appears in both halves) - 60% tune, 40% test.
Each detector type has its own thresholds, so each is tuned separately by coordinate
descent on its own F1. The held-out numbers are the honest ones.
"""
import argparse
import json
import random
import re
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import soundfile as sf  # noqa: E402

from evaluate import CLASSES, KIND_TO_CLASS, load_manifest, prf, truth  # noqa: E402
from speech_assist.config import Config  # noqa: E402
from speech_assist.stammer import Word, detect  # noqa: E402

ANY = "ANY stutter (no interjection)"

# parameter -> candidate values, grouped by the class they influence
GROUPS = {
    "Block": {"block_gap_s": [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5]},
    "Prolongation": {"prolong_s_per_char": [0.15, 0.2, 0.25, 0.3, 0.35, 0.45, 0.6, 0.9],
                     "prolong_min_s": [0.3, 0.4, 0.5, 0.6, 0.7, 0.9, 1.2, 1.6]},
    "SoundRep": {"hidden_gap_min_s": [0.1, 0.15, 0.2, 0.3, 0.45],
                 "hidden_voiced_min_s": [0.05, 0.09, 0.15, 0.2, 0.3, 0.45],
                 "hidden_edge_head_s": [0.0, 0.05, 0.1, 0.2],
                 "hidden_edge_tail_s": [0.0, 0.05, 0.1, 0.15, 0.25, 0.4],
                 "hidden_energy_threshold": [0.008, 0.012, 0.015, 0.02, 0.03, 0.05]},
    "WordRep": {"repeat_min": [2, 3]},
}
FILLER_SETS = {
    "default": ("um", "uh", "uhm", "umm", "er", "erm", "ah", "hmm"),
    "+mm/hm": ("um", "uh", "uhm", "umm", "er", "erm", "ah", "hmm", "mm", "hm", "mmm", "uhh"),
    "+eh/oh": ("um", "uh", "uhm", "umm", "er", "erm", "ah", "hmm", "eh", "oh", "uh-huh", "uhh"),
    "minimal": ("um", "uh", "uhm", "umm"),
}


def episode_of(path):
    m = re.match(r"(.+)_(\d+)_(\d+)\.wav$", Path(path).name)
    return (m.group(1), m.group(2))


def split(rows, seed=0, frac=0.6):
    eps = sorted({episode_of(r["file"]) for r in rows})
    random.Random(seed).shuffle(eps)
    train_eps = set(eps[:round(len(eps) * frac)])
    tr = [r for r in rows if episode_of(r["file"]) in train_eps]
    te = [r for r in rows if episode_of(r["file"]) not in train_eps]
    return tr, te


class Data:
    """Clips with audio + cached Whisper words loaded once."""

    def __init__(self, rows, cache):
        self.items = []
        for r in rows:
            audio, _ = sf.read(r["file"], dtype="float32")
            words = [Word(t, s, e) for t, s, e in cache[r["file"]]["words"]]
            self.items.append((words, audio, truth(r)))

    def score(self, cfg):
        st = {c: [0, 0, 0] for c in CLASSES + [ANY]}
        fluent = fa = 0
        fp_fluent = {c: 0 for c in CLASSES}
        for words, audio, true in self.items:
            pred = {KIND_TO_CLASS[e.kind] for e in detect(words, cfg, audio)}
            for c in CLASSES:
                st[c][0] += c in pred and c in true
                st[c][1] += c in pred and c not in true
                st[c][2] += c not in pred and c in true
            p_, t_ = bool(pred - {"Interjection"}), bool(true - {"Interjection"})
            st[ANY][0] += p_ and t_
            st[ANY][1] += p_ and not t_
            st[ANY][2] += (not p_) and t_
            if not true:
                fluent += 1
                fa += p_
                for c in pred:
                    fp_fluent[c] += 1
        out = {c: prf(*v) for c, v in st.items()}
        out["_fa"] = fa / max(fluent, 1)
        out["_fp"] = {c: v / max(fluent, 1) for c, v in fp_fluent.items()}
        return out


def objective(sc, cls, fa_cap):
    """F1, minus a heavy penalty once this detector fires on too many fluent clips."""
    over = max(0.0, sc["_fp"][cls] - fa_cap)
    return sc[cls][2] - 5 * over


def tune_group(data, cfg, cls, params, fa_cap, rounds=2):
    best = objective(data.score(cfg), cls, fa_cap)
    for _ in range(rounds):
        changed = False
        for name, values in params.items():
            for v in values:
                trial = replace(cfg, **{name: v})
                f1 = objective(data.score(trial), cls, fa_cap)
                if f1 > best + 1e-9:
                    best, cfg, changed = f1, trial, True
        if not changed:
            break
    return cfg, best


def table(title, sc):
    lines = [title, f"{'class':<32}{'precision':>10}{'recall':>9}{'F1':>7}"]
    for c in CLASSES + [ANY]:
        p, r, f = sc[c]
        lines.append(f"{c:<32}{p:>10.2f}{r:>9.2f}{f:>7.2f}")
    lines.append(f"false-alarm rate on fluent clips: {sc['_fa']:.1%}   "
                 + "per detector: " + ", ".join(f"{c} {v:.0%}" for c, v in sc["_fp"].items()
                                               if c != "Interjection"))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=r"D:\datasets\sep28k\subset_manifest.csv")
    ap.add_argument("--model", default="tiny")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fa-cap", type=float, default=0.04,
                    help="max share of fluent clips each detector may wrongly flag")
    a = ap.parse_args()

    manifest = Path(a.manifest)
    cache = json.loads(manifest.with_name(f"cache_{a.model}.json").read_text())
    rows = load_manifest(manifest)
    train_rows, test_rows = split(rows, a.seed)
    print(f"tune on {len(train_rows)} clips, held-out test {len(test_rows)} clips "
          f"(split by episode)\n")
    train, test = Data(train_rows, cache), Data(test_rows, cache)

    base = Config(model_size=a.model)
    print(table("BEFORE tuning - held-out test", test.score(base)), "\n")

    cfg = base
    for cls, params in GROUPS.items():
        cfg, f1 = tune_group(train, cfg, cls, params, a.fa_cap)
        print(f"tuned {cls:<13} train F1 -> {f1:.2f}")
    # interjection word list
    best_name, best_f1 = "default", train.score(cfg)["Interjection"][2]
    for name, fillers in FILLER_SETS.items():
        f1 = train.score(replace(cfg, fillers=fillers))["Interjection"][2]
        if f1 > best_f1 + 0.03:          # only change the word list for a clear gain
            best_name, best_f1 = name, f1
    cfg = replace(cfg, fillers=FILLER_SETS[best_name])
    print(f"tuned {'Interjection':<13} train F1 -> {best_f1:.2f}  (filler list: {best_name})\n")

    after = test.score(cfg)
    print(table("AFTER tuning - held-out test", after), "\n")

    tuned = {}
    for k in {p for g in GROUPS.values() for p in g} | {"fillers"}:
        v = getattr(cfg, k)
        if v != getattr(base, k):
            tuned[k] = list(v) if isinstance(v, tuple) else v
    print("changed settings:", json.dumps(tuned, indent=2))
    out = manifest.with_name(f"tuned_{a.model}.json")
    out.write_text(json.dumps(tuned, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
