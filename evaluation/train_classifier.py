"""Train a stammer-type classifier on Whisper-encoder features and compare with the rules.

  python evaluation/train_classifier.py --model tiny
  python evaluation/train_classifier.py --model tiny --hybrid     # add the rule outputs
  python evaluation/train_classifier.py --model tiny --save       # fit on everything, save

Honest scoring: 5-fold cross-validation GROUPED BY EPISODE (a speaker never appears in both
train and test). Decision thresholds and regularisation are picked by an inner CV on the
training part only, with a cap on how often a detector may fire on fluent clips.
"""
import argparse
import csv
import json
import pickle
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from evaluate import CLASSES, KIND_TO_CLASS, prf, truth  # noqa: E402
from speech_assist.config import Config  # noqa: E402
from speech_assist.stammer import Word, detect  # noqa: E402
from tune import episode_of  # noqa: E402

warnings.filterwarnings("ignore")
KINDS = list(KIND_TO_CLASS)


def rule_features(words, audio, cfg):
    ev = detect(words, cfg, audio)
    counts = [sum(e.kind == k for e in ev) for k in KINDS]
    gaps = [b.start - a.end for a, b in zip(words, words[1:])] or [0.0]
    durs = [w.end - w.start for w in words] or [0.0]
    return counts + [max(gaps), max(durs), len(words)]


def fit_model(C):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=300))


def pick_threshold(y, p, fluent, cap):
    best, best_t = -1e9, 0.5
    for t in np.unique(np.quantile(p, np.linspace(0.02, 0.98, 49))):
        pred = p >= t
        tp = (pred & (y == 1)).sum()
        fp, fn = (pred & (y == 0)).sum(), ((~pred) & (y == 1)).sum()
        f1 = prf(tp, fp, fn)[2]
        fa = pred[fluent].mean() if fluent.any() else 0.0
        score = f1 - 5 * max(0.0, fa - cap)
        if score > best:
            best, best_t = score, t
    return best_t


def best_C(X, y, groups, Cs):
    """Pick regularisation by inner grouped CV (average precision)."""
    scores = []
    for C in Cs:
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(4).split(X, y, groups):
            oof[te] = fit_model(C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        scores.append(average_precision_score(y, oof))
    return Cs[int(np.argmax(scores))]


def cross_validate(X, Y, groups, fluent, cap, Cs):
    n, k = Y.shape
    oof_p, oof_pred = np.zeros((n, k)), np.zeros((n, k), bool)
    for fold, (tr, te) in enumerate(GroupKFold(5).split(X, groups=groups), 1):
        for j in range(k):
            y = Y[:, j]
            C = best_C(X[tr], y[tr], groups[tr], Cs)
            inner = np.zeros(len(tr))
            for itr, ite in GroupKFold(4).split(X[tr], y[tr], groups[tr]):
                inner[ite] = fit_model(C).fit(X[tr][itr], y[tr][itr]).predict_proba(
                    X[tr][ite])[:, 1]
            thr = pick_threshold(y[tr], inner, fluent[tr], cap)
            p = fit_model(C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            oof_p[te, j], oof_pred[te, j] = p, p >= thr
        print(f"  fold {fold}/5 done", flush=True)
    return oof_p, oof_pred


def summarise(name, Y, pred, p, fluent):
    lines = [f"{name}", f"{'class':<16}{'AUC':>6}{'AP':>6}{'prec':>7}{'recall':>8}{'F1':>6}"]
    f1s = []
    for j, c in enumerate(CLASSES):
        y, pr = Y[:, j], pred[:, j]
        tp, fp, fn = (pr & (y == 1)).sum(), (pr & (y == 0)).sum(), ((~pr) & (y == 1)).sum()
        pp, rr, ff = prf(tp, fp, fn)
        auc = roc_auc_score(y, p[:, j]) if p is not None else float("nan")
        ap = average_precision_score(y, p[:, j]) if p is not None else float("nan")
        f1s.append(ff)
        lines.append(f"{c:<16}{auc:>6.2f}{ap:>6.2f}{pp:>7.2f}{rr:>8.2f}{ff:>6.2f}")
    nm = [j for j, c in enumerate(CLASSES) if c != "Interjection"]
    fa = pred[fluent][:, nm].any(axis=1).mean()
    lines.append(f"macro-F1 {np.mean(f1s):.2f}   false alarms on fluent clips: {fa:.1%}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=r"D:\datasets\sep28k\subset_manifest.csv")
    ap.add_argument("--model", default="tiny")
    ap.add_argument("--hybrid", action="store_true", help="also feed in the rule detector")
    ap.add_argument("--fa-cap", type=float, default=0.04)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()

    m = Path(a.manifest)
    rows = list(csv.DictReader(open(m, newline="", encoding="utf-8")))
    emb = np.load(m.with_name(f"emb_{a.model}.npz"))
    assert list(emb["files"]) == [r["file"] for r in rows], "embedding/manifest mismatch"
    X = emb["X"]
    Y = np.array([[int(c in truth(r)) for c in CLASSES] for r in rows])
    groups = np.array([hash(episode_of(r["file"])) for r in rows])
    fluent = Y.sum(axis=1) == 0
    cfg = Config(model_size=a.model)
    cache = json.loads(m.with_name(f"cache_{a.model}.json").read_text())

    # ---- the existing rules on the same clips (no training involved) ----
    rule_pred = np.zeros_like(Y, dtype=bool)
    rule_feats = []
    for i, r in enumerate(rows):
        audio, _ = sf.read(r["file"], dtype="float32")
        words = [Word(t, s, e) for t, s, e in cache[r["file"]]["words"]]
        for e in detect(words, cfg, audio):
            rule_pred[i, CLASSES.index(KIND_TO_CLASS[e.kind])] = True
        rule_feats.append(rule_features(words, audio, cfg))
    print(summarise("RULES (current app)", Y, rule_pred, None, fluent), "\n")

    if a.hybrid:
        X = np.hstack([X, np.array(rule_feats, dtype="float32")])
    Cs = [0.001, 0.003, 0.01, 0.03]
    print(f"training {'hybrid' if a.hybrid else 'embedding'} classifier "
          f"({X.shape[1]} features, {len(rows)} clips)")
    oof_p, oof_pred = cross_validate(X, Y, groups, fluent, a.fa_cap, Cs)
    name = "CLASSIFIER" + (" + RULES" if a.hybrid else "") + " (5-fold CV by episode)"
    text = summarise(name, Y, oof_pred, oof_p, fluent)
    print("\n" + text)
    m.with_name(f"classifier_{a.model}{'_hybrid' if a.hybrid else ''}.txt").write_text(
        text, encoding="utf-8")

    if a.save:
        models = {}
        for j, c in enumerate(CLASSES):
            C = best_C(X, Y[:, j], groups, Cs)
            inner = np.zeros(len(Y))
            for tr, te in GroupKFold(5).split(X, groups=groups):
                inner[te] = fit_model(C).fit(X[tr], Y[tr, j]).predict_proba(X[te])[:, 1]
            thr = pick_threshold(Y[:, j], inner, fluent, a.fa_cap)
            models[c] = {"model": fit_model(C).fit(X, Y[:, j]), "threshold": float(thr)}
        out = Path(__file__).resolve().parents[1] / "models"
        out.mkdir(exist_ok=True)
        pickle.dump({"models": models, "whisper": a.model, "hybrid": a.hybrid},
                    open(out / f"stammer_clf_{a.model}.pkl", "wb"))
        print("saved", out / f"stammer_clf_{a.model}.pkl")


if __name__ == "__main__":
    main()
