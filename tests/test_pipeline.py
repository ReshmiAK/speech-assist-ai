import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import fake_words  # noqa: E402
from speech_assist.config import Config  # noqa: E402
from speech_assist.keywords import find_keywords  # noqa: E402
from speech_assist.predictor import Predictor  # noqa: E402
from speech_assist.stammer import Word, detect  # noqa: E402

cfg = Config()


def kinds(text):
    return [e.kind for e in detect(fake_words(text), cfg)]


class Pipeline(unittest.TestCase):
    def test_fluent(self):
        self.assertEqual(kinds("I want to go home"), [])

    def test_repetition(self):
        self.assertIn("repetition", kinds("I I I want to go"))

    def test_sound_rep(self):
        self.assertIn("sound_repetition", kinds("I want b-b-ball"))

    def test_filler(self):
        self.assertIn("filler", kinds("I um want water"))

    def test_block(self):
        self.assertIn("block", kinds("I want ... water"))

    def test_prolong(self):
        w = [Word("I", 0, .2), Word("want", .3, 2.5)]
        self.assertIn("prolongation", [e.kind for e in detect(w, cfg)])

    def test_keyword_fuzzy(self):
        self.assertEqual(find_keywords("h-h-help me", cfg.keywords), ["help"])
        self.assertEqual(find_keywords("hello there", cfg.keywords), [])

    def test_predict(self):
        p = Predictor()
        self.assertIn("help", p.complete("he"))
        self.assertTrue(p.next_words(["i"]))


class Personal(unittest.TestCase):
    def test_tricky_words_ranked_first_and_fluency(self):
        import os
        import tempfile
        os.environ["SPEECH_ASSIST_PROFILES"] = tempfile.mkdtemp()
        import importlib
        import speech_assist.profile as prof
        importlib.reload(prof)
        from speech_assist.app import Assistant
        from speech_assist.hardware import MockDevice
        a = Assistant(cfg, MockDevice(), prof.Profile.load("asha"))
        for _ in range(2):
            a.process(fake_words("I want w-w-water"))
        words = fake_words("I want w-w-")
        self.assertEqual(a.suggest_live(words)[0], "water")
        other = Assistant(cfg, MockDevice(), prof.Profile.load("ravi"))
        self.assertNotEqual(other.suggest_live(words)[0], "water")
        self.assertLess(a.stats()["session"], 100)


class Hidden(unittest.TestCase):
    """Whisper dropped the stammer from the text; the audio still shows it."""

    def audio(self, voiced_before_word):
        import numpy as np
        sr = cfg.sample_rate
        a = np.zeros(int(sr * 3), dtype="float32")
        rng = np.random.default_rng(0)
        if voiced_before_word:   # 0.6 s of untranscribed sound at 0.2-0.8 s
            a[int(sr * .2):int(sr * .8)] = rng.normal(0, .1, int(sr * .6))
        a[int(sr * 1.0):int(sr * 1.6)] = rng.normal(0, .1, int(sr * .6))  # the word
        return a

    def test_hidden_repetition_found(self):
        words = [Word("water", 1.0, 1.6)]
        ev = detect(words, cfg, self.audio(True))
        self.assertEqual([(e.kind, e.word) for e in ev], [("hidden_repetition", "water")])

    def test_clean_audio_not_flagged(self):
        words = [Word("water", 1.0, 1.6)]
        self.assertEqual(detect(words, cfg, self.audio(False)), [])


class MyWords(unittest.TestCase):
    def test_my_words_first_and_practice_tracked(self):
        import os
        import tempfile
        os.environ["SPEECH_ASSIST_PROFILES"] = tempfile.mkdtemp()
        import importlib
        import speech_assist.profile as prof
        importlib.reload(prof)
        from speech_assist.app import Assistant
        from speech_assist.hardware import MockDevice
        p = prof.Profile.load("kiran")
        p.set_my_tricky_words(["Wednesday", "water"])
        a = Assistant(cfg, MockDevice(), p)
        self.assertEqual(a.suggest_live(fake_words("see you w-w-"))[:2],
                         ["wednesday", "water"])
        a.process(fake_words("I like water"))          # said smoothly
        a.process(fake_words("I need w-w-water"))      # stuck
        self.assertEqual(a.stats()["mine"][1], ("water", 2, 50))
        self.assertIn("water", a.prompt())


class Counting(unittest.TestCase):
    def setUp(self):
        import os
        import tempfile
        os.environ["SPEECH_ASSIST_PROFILES"] = tempfile.mkdtemp()
        import importlib
        import speech_assist.profile as prof
        importlib.reload(prof)
        from speech_assist.app import Assistant
        from speech_assist.hardware import MockDevice
        self.prof = prof
        self.a = Assistant(cfg, MockDevice(), prof.Profile.load("t"))

    def test_fluent_emergency_word_does_not_hurt_fluency(self):
        r = self.a.process(fake_words("please call the doctor now"))
        self.assertEqual(r["keywords"], ["doctor"])
        self.assertIn(("doctor", "emergency"), r["flags"])     # still highlighted
        self.assertEqual(r["stuck"], [])
        self.assertEqual(self.a.stats()["session"], 100)       # but fluency stays 100%

    def test_stammered_emergency_word_counts_as_stammer(self):
        r = self.a.process(fake_words("please h-h-help me"))
        self.assertEqual(r["stuck"], [1])
        self.assertLess(self.a.stats()["session"], 100)

    def test_demo_mode_saves_and_learns_nothing(self):
        from speech_assist.app import Assistant
        from speech_assist.hardware import NullDevice
        a = Assistant(cfg, NullDevice(), persist=False)
        a.process(fake_words("I I I want w-w-water"))
        self.assertEqual(self.prof.Profile.list_profiles(), ["t"])   # no "demo"/"default" file
        self.assertEqual(a.profile.stammer_total, 0)

    def test_short_words_are_counted(self):
        self.a.process(fake_words("I I I want to go"))
        self.assertEqual(self.a.profile.difficult_words.get("i"), 1)
        self.assertEqual(self.a.profile.stammer_total, 1)

    def test_only_stammered_copy_is_flagged(self):
        r = self.a.process(fake_words("I I I want it and I go"))
        flagged = [k for _, k in r["flags"]]
        self.assertEqual(flagged, ["stammer"] * 3 + [""] * 5)   # the later "I" is fluent

    def test_every_type_counted_and_logged(self):
        self.a.process(fake_words("I um want b-b-ball ... now"))
        p = self.a.profile
        self.assertEqual(p.type_counts, {"filler": 1, "sound_repetition": 1, "block": 1})
        self.assertEqual(p.stammer_total, 3)
        self.assertEqual(len(p.read_log()), 3)
        self.assertEqual(p.difficult_sounds.get("b"), 1)

    def test_html_report(self):
        self.a.profile.set_my_tricky_words(["water"])
        self.a.process(fake_words("I want w-w-water <script>"))
        html = self.a.profile.export_html().read_text(encoding="utf-8")
        self.assertIn("Therapy &amp; practice report", html)
        self.assertIn("water", html)
        self.assertNotIn("<script>", html)          # user text is escaped

    def test_report_and_csv(self):
        self.a.process(fake_words("I want w-w-water"))
        txt = self.a.profile.summary_text()
        self.assertIn("Total stammers detected: 1", txt)
        csv_path = self.a.profile.export_csv()
        self.assertEqual(len(csv_path.read_text().strip().splitlines()), 2)  # header + 1


class _Stub:
    def __init__(self, p):
        self.p = p

    def predict_proba(self, x):
        import numpy as np
        return np.array([[1 - self.p, self.p]])


def fake_classifier(**probs):
    """A StammerClassifier whose model outputs fixed probabilities (no Whisper needed)."""
    import numpy as np
    from speech_assist.classifier import StammerClassifier
    c = StammerClassifier.__new__(StammerClassifier)
    c.models = {k: {"model": _Stub(probs.get(k, 0.0)), "threshold": 0.5}
                for k in ("Prolongation", "Block", "SoundRep")}
    c._features = lambda chunk: np.zeros(8, dtype="float32")
    return c


class AudioModel(unittest.TestCase):
    words = [Word("I", 0.0, 0.3), Word("want", 0.4, 2.0), Word("water", 2.4, 2.8)]

    def audio(self):
        import numpy as np
        return np.random.default_rng(1).normal(0, 0.1, 16000 * 3).astype("float32")

    def test_prolongation_goes_to_longest_word(self):
        ev = fake_classifier(Prolongation=0.9).events(self.audio(), self.words)
        self.assertEqual([(e.kind, e.word, e.index) for e in ev], [("prolongation", "want", 1)])

    def test_block_goes_to_word_after_longest_silence(self):
        ev = fake_classifier(Block=0.9).events(self.audio(), self.words)
        self.assertEqual([(e.kind, e.word) for e in ev], [("block", "water")])

    def test_below_threshold_nothing(self):
        self.assertEqual(fake_classifier(Block=0.2).events(self.audio(), self.words), [])

    def test_long_utterance_uses_several_windows(self):
        import numpy as np
        from speech_assist.classifier import split_windows
        self.assertEqual(len(split_windows(np.zeros(16000 * 7))), 3)   # 0-3, 3-6, last 3 s
        self.assertEqual(len(split_windows(np.zeros(16000 * 2))), 1)   # padded to 3 s

    def test_assistant_mixes_text_rules_and_audio_model(self):
        import os
        import tempfile
        os.environ["SPEECH_ASSIST_PROFILES"] = tempfile.mkdtemp()
        import importlib
        import speech_assist.profile as prof
        importlib.reload(prof)
        from speech_assist.app import Assistant
        from speech_assist.hardware import MockDevice
        words = [Word("I", 0.0, 0.2), Word("I", 0.3, 0.5), Word("want", 0.6, 2.4),
                 Word("water", 2.5, 2.9)]
        a = Assistant(cfg, MockDevice(), prof.Profile.load("m"),
                      classifier=fake_classifier(Prolongation=0.9))
        r = a.process(words, self.audio())
        kinds = sorted(e.kind for e in r["events"])
        self.assertEqual(kinds, ["prolongation", "repetition"])      # text rule + audio model
        a.classifier = None                                          # no model -> rules only
        self.assertIn("repetition", [e.kind for e in a.process(words, self.audio())["events"]])


if __name__ == "__main__":
    unittest.main()
