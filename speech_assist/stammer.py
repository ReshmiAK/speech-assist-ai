"""Rule-based stammer / disfluency detection over word-level timestamps."""
import re
from dataclasses import dataclass

from .config import Config


@dataclass
class Word:
    text: str
    start: float
    end: float


@dataclass
class StammerEvent:
    kind: str        # repetition | sound_repetition | prolongation | block | filler
    word: str
    detail: str = ""
    index: int = -1      # position of the first affected word in the utterance
    length: int = 1      # how many consecutive words it covers ("I I I" = 3)

    def __str__(self):
        return f"{self.kind}: '{self.word}' {self.detail}".strip()


_SOUND_REP = re.compile(r"^([a-z]{1,3})(?:-+\1)+-+[a-z]+", re.I)   # b-b-ball
_PART_REP = re.compile(r"^(?:([a-z]{1,3})-)+$", re.I)               # b-b-


def norm(w: str) -> str:
    return re.sub(r"[^a-z'-]", "", w.lower()).strip("-")


def _voiced_seconds(audio, sr: int, t0: float, t1: float, thresh: float) -> float:
    """Seconds of speech-level sound in audio[t0:t1] (30 ms frames)."""
    import numpy as np
    seg = audio[int(max(t0, 0) * sr):int(t1 * sr)]
    frame = int(sr * 0.03)
    n = len(seg) // frame
    if n == 0:
        return 0.0
    rms = np.sqrt(np.mean(seg[:n * frame].reshape(n, frame) ** 2, axis=1))
    return float((rms > thresh).sum()) * 0.03


def detect_hidden(words: list[Word], audio, cfg: Config) -> list[StammerEvent]:
    """Whisper often deletes stammered repetitions from the text. The sound is still
    in the audio though: speech-level energy in a gap where NO word was transcribed
    means something was said and dropped. Blame the word that follows it."""
    events = []
    prev_end = 0.0
    for i, w in enumerate(words):
        gap = w.start - prev_end
        if gap >= cfg.hidden_gap_min_s:
            # Whisper's word times are off by ~0.1-0.2 s, so ignore the edges of the
            # gap (the neighbouring words' own sound) and look only at its middle.
            t0 = prev_end + (cfg.hidden_edge_head_s if i > 0 else 0.0)
            t1 = w.start - cfg.hidden_edge_tail_s
            voiced = (_voiced_seconds(audio, cfg.sample_rate, t0, t1,
                                      cfg.hidden_energy_threshold)
                      if t1 > t0 else 0.0)
            if voiced >= cfg.hidden_voiced_min_s:
                events.append(StammerEvent("hidden_repetition", norm(w.text),
                                           f"{voiced:.1f}s of untranscribed sound before it",
                                           index=i))
        prev_end = max(prev_end, w.end)
    return events


def detect(words: list[Word], cfg: Config, audio=None) -> list[StammerEvent]:
    events: list[StammerEvent] = []
    prev = None
    run = 1
    rep_ev = None
    for i, w in enumerate(words):
        n = norm(w.text)
        if not n:
            continue
        raw = w.text.strip().lower()

        if n in cfg.fillers:
            events.append(StammerEvent("filler", n, index=i))

        if _SOUND_REP.match(raw) or _PART_REP.match(raw):
            events.append(StammerEvent("sound_repetition", raw, index=i))

        # whole-word repetition ("I I I want")
        if prev is not None and n == prev and n not in cfg.fillers:
            run += 1
            if run == cfg.repeat_min:
                rep_ev = StammerEvent("repetition", n, f"x{run}", index=i - run + 1, length=run)
                events.append(rep_ev)
            elif run > cfg.repeat_min and rep_ev is not None:
                rep_ev.detail, rep_ev.length = f"x{run}", run
        else:
            run = 1
            rep_ev = None
        prev = n

        # prolongation: unusually long word
        dur = w.end - w.start
        limit = max(cfg.prolong_min_s, len(n) * cfg.prolong_s_per_char)
        if dur > limit and n not in cfg.fillers:
            events.append(StammerEvent("prolongation", n, f"{dur:.1f}s", index=i))

        # block: long silent gap before this word (mid-utterance)
        if i > 0:
            gap = w.start - words[i - 1].end
            if gap > cfg.block_gap_s:
                events.append(StammerEvent("block", n, f"{gap:.1f}s pause", index=i))
    if audio is not None and len(words):
        known = {(e.kind, e.word) for e in events}
        for h in detect_hidden(words, audio, cfg):
            # a long pause already reported as a block is not also a hidden repetition
            if ("block", h.word) not in known:
                events.append(h)
    return events
