"""Per-user profiles: voice tone, detection sensitivity, tricky words, fluency history."""
import csv
import json
import os
import re
from collections import Counter
from datetime import datetime
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

from .stammer import norm

PROFILE_DIR = Path(os.environ.get("SPEECH_ASSIST_PROFILES",
                                  Path(__file__).resolve().parents[1] / "profiles"))

# Short/common words are not useful as "tricky word" suggestions.
STOP = {"the", "and", "you", "are", "was", "for", "but", "not", "can", "his", "her"}
MAX_SENTENCES = 300


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", name.strip()) or "default"


@dataclass
class Profile:
    name: str = "default"

    # --- voice tone used when a suggestion is spoken (pyttsx3) ---
    voice_rate: int = 170          # words per minute
    voice_volume: float = 1.0      # 0..1
    voice_id: str = ""             # "" = system default voice

    # --- per-user detection sensitivity ---
    block_gap_s: float | None = None   # pause that counts as a block; None = app default
    extra_keywords: list = field(default_factory=list)   # personal emergency words

    # --- words the person chose themselves (kept separate from learned ones) ---
    my_tricky_words: list = field(default_factory=list)
    practice: dict = field(default_factory=dict)         # word -> {"said": n, "stuck": n}

    # --- learned from this person's speech ---
    difficult_words: dict = field(default_factory=dict)  # word -> times stuck on it
    difficult_sounds: dict = field(default_factory=dict) # "b" -> times repeated
    sentences: list = field(default_factory=list)        # recent fluent sentences
    history: list = field(default_factory=list)          # [{date, words, flagged}]
    stammer_total: int = 0                               # every stammer ever detected
    type_counts: dict = field(default_factory=dict)      # kind -> count

    # session counters (not saved)
    _s_words: int = 0
    _s_flagged: int = 0

    # ---- storage ------------------------------------------------------
    @staticmethod
    def path_for(name: str) -> Path:
        return PROFILE_DIR / (_safe(name) + ".json")

    @classmethod
    def load(cls, name: str) -> "Profile":
        p = cls.path_for(name)
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__
                     and not k.startswith("_")}
            return cls(**{**known, "name": name})
        prof = cls(name=name)
        prof.save()
        return prof

    def save(self):
        PROFILE_DIR.mkdir(parents=True, exist_ok=True)
        data = {k: v for k, v in asdict(self).items() if not k.startswith("_")}
        self.path_for(self.name).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @staticmethod
    def list_profiles() -> list[str]:
        if not PROFILE_DIR.exists():
            return []
        return sorted(p.stem for p in PROFILE_DIR.glob("*.json"))

    # ---- learning -----------------------------------------------------
    def record(self, result: dict):
        """Update tricky words, fluent sentences and fluency stats from one utterance."""
        flags = result.get("flags", [])
        total = len(flags)
        if "stuck" in result:
            stuck = set(result["stuck"])
        else:                                   # older result dicts without "stuck"
            stuck = {i for i, (_, k) in enumerate(flags) if k}
        flagged = len([i for i in stuck if i < total])
        self._s_words += total
        self._s_flagged += flagged

        today = date.today().isoformat()
        if not self.history or self.history[-1]["date"] != today:
            self.history.append({"date": today, "words": 0, "flagged": 0})
        self.history[-1]["words"] += total
        self.history[-1]["flagged"] += flagged

        mine = set(self.my_tricky_words)
        for i, (word, _) in enumerate(flags):
            flag = i in stuck
            w = norm(word.split("-")[-1])   # "w-w-water" counts as "water"
            if w in mine:
                rec = self.practice.setdefault(w, {"said": 0, "stuck": 0})
                rec["said"] += 1
                rec["stuck"] += 1 if flag else 0

        sentence = " ".join(w for w, _ in flags)
        now = datetime.now().isoformat(timespec="seconds")
        log_rows = []
        for e in result.get("events", []):
            # every detected stammer is counted and logged, whatever its length
            self.stammer_total += 1
            self.type_counts[e.kind] = self.type_counts.get(e.kind, 0) + 1
            log_rows.append({"time": now, "word": e.word, "type": e.kind,
                             "detail": e.detail, "sentence": sentence})

        # per stammered WORD (once per word, however many types hit it)
        counted = set()
        for e in result.get("events", []):
            if e.kind == "filler" or e.index < 0:
                continue
            i = e.index                      # "I I I" is ONE stammer on "I"
            if i in counted or i >= len(flags):
                continue
            counted.add(i)
            parts = flags[i][0].lower().split("-")
            base = norm(parts[-1])
            sound = norm(parts[0]) if e.kind == "sound_repetition" and len(parts) > 1 \
                else base[:1]
            if sound:
                self.difficult_sounds[sound] = self.difficult_sounds.get(sound, 0) + 1
            if base:
                self.difficult_words[base] = self.difficult_words.get(base, 0) + 1
        self._append_log(log_rows)

        if not result.get("events") and total:
            self.sentences.append(" ".join(norm(w) for w, _ in flags if norm(w)))
            del self.sentences[:-MAX_SENTENCES]
        self.save()

    # ---- therapy log / report ------------------------------------------
    def log_path(self) -> Path:
        return PROFILE_DIR / (_safe(self.name) + ".log.jsonl")

    def _append_log(self, rows):
        if not rows:
            return
        PROFILE_DIR.mkdir(parents=True, exist_ok=True)
        with open(self.log_path(), "a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    def read_log(self) -> list[dict]:
        p = self.log_path()
        if not p.exists():
            return []
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]

    def export_csv(self, path=None) -> Path:
        """One row per stammer: time, word, type, detail, sentence (for a therapist)."""
        path = Path(path) if path else PROFILE_DIR / (_safe(self.name) + "_stammers.csv")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, ["time", "word", "type", "detail", "sentence"])
            w.writeheader()
            w.writerows(self.read_log())
        return path

    def export_html(self, path=None) -> Path:
        """Styled, printable report page (open in any browser)."""
        from .report import build_html
        path = Path(path) if path else PROFILE_DIR / (_safe(self.name) + "_report.html")
        PROFILE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(build_html(self), encoding="utf-8")
        return path

    def summary_text(self) -> str:
        pct = lambda v: "n/a" if v is None else str(v) + "%"
        log = self.read_log()
        L = [f"THERAPY / PRACTICE REPORT - {self.name}", "=" * 44,
             f"Overall fluency: {pct(self.overall_fluency())}   (this session: {pct(self.session_fluency())})",
             f"Total stammers detected: {self.stammer_total}", "", "By type:"]
        for k, v in sorted(self.type_counts.items(), key=lambda x: -x[1]):
            L.append(f"  {k:<18}{v}")
        L += ["", "Words stammered on most:"]
        L += [f"  {w:<16}{c}" for w, c in self.tricky_words(10)] or ["  none yet"]
        L += ["", "Sounds that trigger it most:"]
        L += [f"  {s:<16}{c}" for s, c in self.tricky_sounds(8)] or ["  none yet"]
        L += ["", "My practice words (said smoothly):"]
        L += [f"  {w:<16}{'-' if sm is None else str(sm) + '%'}  ({n}x said)"
              for w, n, sm in self.my_word_stats()] or ["  none set"]
        L += ["", "Fluency by day:"]
        L += [f"  {d}  {pct(v)}" for d, v in self.trend()] or ["  no data"]
        L += ["", "Most recent stammers:"]
        for r in log[-10:]:
            L.append(f"  {r['time']}  {r['type']:<16}{r['word']}  | {r['sentence']}")
        return "\n".join(L)

    # ---- stats --------------------------------------------------------
    @staticmethod
    def _pct(words: int, flagged: int):
        return None if not words else round(100 * (1 - flagged / words))

    def session_fluency(self):
        return self._pct(self._s_words, self._s_flagged)

    def overall_fluency(self):
        return self._pct(sum(h["words"] for h in self.history),
                         sum(h["flagged"] for h in self.history))

    def trend(self):
        """Fluency % per day, oldest first."""
        return [(h["date"], self._pct(h["words"], h["flagged"]))
                for h in self.history if h["words"]]

    def set_my_tricky_words(self, words):
        self.my_tricky_words = list(dict.fromkeys(norm(w) for w in words if norm(w)))
        self.save()

    def my_word_stats(self) -> list[tuple[str, int, int]]:
        """[(word, times said, % said smoothly)] for the user's own tricky words."""
        out = []
        for w in self.my_tricky_words:
            r = self.practice.get(w, {"said": 0, "stuck": 0})
            smooth = round(100 * (1 - r["stuck"] / r["said"])) if r["said"] else None
            out.append((w, r["said"], smooth))
        return out

    def type_summary(self) -> str:
        return ", ".join(f"{k} {v}" for k, v in sorted(self.type_counts.items(), key=lambda x: -x[1]))

    def tricky_words(self, n: int = 5) -> list[tuple[str, int]]:
        return sorted(self.difficult_words.items(), key=lambda x: -x[1])[:n]

    def tricky_sounds(self, n: int = 4) -> list[tuple[str, int]]:
        return sorted(self.difficult_sounds.items(), key=lambda x: -x[1])[:n]
