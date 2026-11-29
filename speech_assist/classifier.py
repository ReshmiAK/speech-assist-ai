"""Audio-based detection of prolongations, blocks and sound repetitions.

Whisper's transcript hides these, but its audio encoder still "hears" them. A small
logistic-regression head per type (trained by evaluation/train_classifier.py on SEP-28k
clips) reads the encoder output for each 3 s window of speech.

The classifier only says "this 3 s window contains a block" - to highlight a word we pick
the most plausible one in that window (longest word for a prolongation, the word after
the biggest silence for a block or repeated sound).
"""
import pickle
from pathlib import Path

import numpy as np

from .stammer import StammerEvent, Word, norm

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
SR = 16000
WINDOW = 3 * SR
# SEP-28k class name -> event kind used everywhere else in the app
KINDS = {"Prolongation": "prolongation", "Block": "block", "SoundRep": "sound_repetition"}


def clip_features(enc):
    """enc: (frames, d) Whisper encoder output for 3 s of audio -> 5*d feature vector."""
    enc = enc[:150]
    thirds = [enc[i * 50:(i + 1) * 50].mean(axis=0) for i in range(3)]
    return np.concatenate(thirds + [enc.std(axis=0), enc.max(axis=0)]).astype("float32")


def split_windows(audio):
    """[(start_sample, 3 s chunk)] covering the whole utterance."""
    n = len(audio)
    if n <= WINDOW:
        return [(0, np.pad(audio, (0, WINDOW - n)))]
    starts = list(range(0, n - WINDOW + 1, WINDOW))
    if n - (starts[-1] + WINDOW) >= SR // 2:         # leftover >= 0.5 s: one more window
        starts.append(n - WINDOW)
    return [(s, audio[s:s + WINDOW]) for s in starts]


def attribute(kind, items, t0):
    """Pick the (index, Word) in this window that the detected stammer most likely is."""
    gaps, prev_end = [], t0
    for _, w in items:
        gaps.append(max(0.0, w.start - prev_end))
        prev_end = max(prev_end, w.end)
    if kind == "prolongation":
        return max(items, key=lambda iw: iw[1].end - iw[1].start)
    return items[int(np.argmax(gaps))]              # word after the longest silence


class StammerClassifier:
    def __init__(self, path):
        data = pickle.load(open(path, "rb"))
        self.models = data["models"]
        from .transcriber import _allow_blocked_av
        _allow_blocked_av()
        from faster_whisper import WhisperModel
        self.whisper = WhisperModel(data["whisper"], device="cpu", compute_type="int8")

    @classmethod
    def load_default(cls):
        """Load models/stammer_clf_tiny.pkl, or return None (the app then uses rules only)."""
        path = MODEL_DIR / "stammer_clf_tiny.pkl"
        if not path.exists():
            print("Audio stammer model not found - using rules only "
                  "(train one with evaluation/train_classifier.py --save).")
            return None
        try:
            return cls(path)
        except Exception as e:
            print(f"Could not load audio stammer model ({e}) - using rules only.")
            return None

    def _features(self, window):
        from faster_whisper.audio import pad_or_trim
        mel = pad_or_trim(self.whisper.feature_extractor(window), 3000)
        enc = np.array(self.whisper.encode(mel))[0]
        return clip_features(enc)

    def events(self, audio, words: list[Word]) -> list[StammerEvent]:
        out, seen = [], set()
        for start, chunk in split_windows(np.asarray(audio, dtype="float32")):
            t0, t1 = start / SR, (start + WINDOW) / SR
            items = [(i, w) for i, w in enumerate(words)
                     if w.start < t1 and w.end > t0 and norm(w.text)]
            if not items or float(np.sqrt(np.mean(chunk ** 2))) < 0.003:
                continue
            x = self._features(chunk).reshape(1, -1)
            for cls, kind in KINDS.items():
                m = self.models[cls]
                p = float(m["model"].predict_proba(x)[0, 1])
                if p < m["threshold"]:
                    continue
                i, w = attribute(kind, items, t0)
                if (kind, i) in seen:
                    continue
                seen.add((kind, i))
                out.append(StammerEvent(kind, norm(w.text), f"audio model {p:.2f}", index=i))
        return out
