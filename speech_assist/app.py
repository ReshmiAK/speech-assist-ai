"""Core pipeline: words -> stammer events, keywords, suggestions, device feedback."""
import dataclasses
import threading

from .config import Config
from .keywords import find_keywords
from .predictor import Predictor
from .profile import Profile
from .stammer import Word, detect, norm


class Assistant:
    def __init__(self, cfg: Config, device, profile: Profile | None = None):
        self.base_cfg, self.device = cfg, device
        self._timer = None
        self.rest_state = "G"   # LED shown between alerts: G while listening, O when idle
        self.set_profile(profile or Profile.load("default"))

    def set_profile(self, profile: Profile):
        """Switch user: their sensitivity, personal keywords and vocabulary apply."""
        self.profile = profile
        b = self.base_cfg
        self.cfg = dataclasses.replace(
            b, block_gap_s=profile.block_gap_s,
            prolong_s_per_char=profile.prolong_s_per_char,
            keywords=tuple(b.keywords) + tuple(k.lower() for k in profile.extra_keywords))
        self.predictor = Predictor(profile=profile)

    def stats(self) -> dict:
        p = self.profile
        return {"user": p.name, "session": p.session_fluency(),
                "overall": p.overall_fluency(), "trend": p.trend(),
                "words": p.tricky_words(), "sounds": p.tricky_sounds(),
                "mine": p.my_word_stats(),
                "total": p.stammer_total, "types": dict(p.type_counts)}

    def prompt(self) -> str:
        """Whisper priming text; includes the user's own tricky words so they are heard."""
        extra = ", ".join(self.profile.my_tricky_words)
        return self.base_cfg.initial_prompt + (" " + extra + "." if extra else "")

    def _revert_green(self, delay: float):
        if self._timer:
            self._timer.cancel()
        self._timer = threading.Timer(delay, lambda: self.device.send(self.rest_state))
        self._timer.daemon = True
        self._timer.start()

    def suggest_live(self, words: list[Word], audio=None, n: int = 5) -> list[str]:
        """Suggestions for an in-progress (partial) utterance."""
        clean = [norm(w.text) for w in words if norm(w.text)]
        if not clean:
            return []
        stuck = None
        for e in reversed(detect(words, self.cfg, audio)):
            if e.kind != "filler":
                stuck = e.word
                break
        return self.predictor.suggest(clean, stuck, n)

    def process(self, words: list[Word], audio=None) -> dict:
        text = " ".join(w.text for w in words)
        events = detect(words, self.cfg, audio)
        hits = find_keywords(text, self.cfg.keywords, self.cfg.keyword_fuzzy_cutoff)

        stuck = None
        for e in reversed(events):
            if e.kind in ("sound_repetition", "prolongation", "repetition", "block", "hidden_repetition"):
                stuck = e.word
                break
        clean = [norm(w.text) for w in words if norm(w.text)]
        suggestions = self.predictor.suggest(clean, stuck, 5) if (events or hits) else []

        if hits:
            self.device.send("R")
            self._revert_green(4.0)
        elif events:
            self.device.send("Y")
            self._revert_green(self.cfg.stammer_hold_s)
        # flag exactly the stammered words (by position), not every copy of the word
        stuck_idx = set()
        for e in events:
            if e.index >= 0:
                stuck_idx.update(range(e.index, e.index + e.length))
        flags = []
        for i, w in enumerate(words):
            if find_keywords(w.text, self.cfg.keywords, self.cfg.keyword_fuzzy_cutoff):
                kind = "emergency"
            elif i in stuck_idx:
                kind = "stammer"
            else:
                kind = ""
            flags.append((w.text, kind))

        result = {"text": text, "events": events, "keywords": hits,
                  "suggestions": suggestions, "flags": flags}
        if not events and clean:
            self.predictor.learn(" ".join(clean))  # fluent speech adapts the model
        self.profile.record(result)   # tricky words + fluency stats, saved per user
        return result


def report(r: dict):
    print(f"\n> {r['text']}")
    for e in r["events"]:
        print(f"   ! {e}")
    if r["keywords"]:
        print(f"   *** EMERGENCY KEYWORD: {', '.join(r['keywords'])} ***")
    if r["suggestions"]:
        print(f"   suggest: {' | '.join(r['suggestions'])}")
