"""Assistive word prediction: bigram next-word + prefix completion."""
import re
from collections import Counter, defaultdict
from pathlib import Path

from .profile import STOP
from .stammer import norm

SEED = """
i want to go home . i need some water . i need help . can you help me please .
i would like to eat . i am feeling pain . please call the doctor . i want to talk to you .
how are you today . my name is . what is your name . thank you very much . i am fine .
i want to go to the bathroom . where is the bus stop . i do not understand . can you repeat that .
good morning . good night . i am hungry . i am thirsty . please wait a moment .
i want to buy a ticket . how much does it cost . i am going to school . i am going to work .
call my mother . call my father . i love you . see you tomorrow . have a nice day .
"""


class Predictor:
    def __init__(self, corpus_file: str | None = None, profile=None):
        self.uni: Counter = Counter()
        self.bi: dict[str, Counter] = defaultdict(Counter)
        self.profile = profile
        self.train(SEED)
        if profile is not None:
            # the user's own fluent sentences count triple, so their vocabulary wins
            for _ in range(3):
                self.train(" . ".join(profile.sentences))
        if corpus_file and Path(corpus_file).exists():
            self.train(Path(corpus_file).read_text(encoding="utf-8"))

    def train(self, text: str):
        for sent in re.split(r"[.!?\n]", text):
            toks = [norm(t) for t in sent.split()]
            toks = [t for t in toks if t]
            for a, b in zip(["<s>"] + toks, toks):
                self.bi[a][b] += 1
            self.uni.update(toks)

    def learn(self, sentence: str):
        """Adapt to the user's own fluent speech."""
        self.train(sentence)

    def complete(self, prefix: str, n: int = 3) -> list[str]:
        prefix = norm(prefix)
        if not prefix:
            return []
        c = [(w, f) for w, f in self.uni.items() if w.startswith(prefix) and w != prefix]
        return [w for w, _ in sorted(c, key=lambda x: -x[1])[:n]]

    def next_words(self, context: list[str], n: int = 3) -> list[str]:
        last = norm(context[-1]) if context else "<s>"
        cands = self.bi.get(last) or self.bi["<s>"]
        return [w for w, _ in cands.most_common(n)]

    def suggest(self, words: list[str], stuck_on: str | None = None, n: int = 3) -> list[str]:
        """If stuck on a partial word, complete it; otherwise predict the next word."""
        if stuck_on:
            piece = norm(stuck_on).split("-")[0]
            # this person's own tricky words come first
            mine = []
            if self.profile is not None and piece:
                ranked = sorted(self.profile.difficult_words.items(), key=lambda x: -x[1])
                chosen = [w for w in self.profile.my_tricky_words
                          if w.startswith(piece) and w != piece]
                mine = chosen + [w for w, _ in ranked if w.startswith(piece) and w != piece
                                 and len(w) >= 3 and w not in STOP]
            out = list(dict.fromkeys(mine + self.complete(piece, n)))[:n]
            if out:
                return out
        return self.next_words(words, n)
