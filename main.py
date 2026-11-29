"""Speech Assist AI entry point.

  python main.py --gui --model tiny --user asha   window: tap the mic, speak (recommended)
  python main.py                                  console only, live microphone
  python main.py --port COM3                      Arduino on COM3 (default: auto, else mock)
  python main.py --text "I I I w-w-want ... h-h-help"   test the pipeline without a mic
  python main.py --wav file.wav                   a recording (16-bit mono 16 kHz)
  python main.py --report asha                    therapy report for a user + CSV export
  python main.py --rules-only                     skip the audio stammer model
"""
import argparse
import time

from speech_assist.app import Assistant, report
from speech_assist.config import Config
from speech_assist.hardware import open_device
from speech_assist.profile import Profile
from speech_assist.stammer import Word


def fake_words(text: str, gap: float = 0.3) -> list[Word]:
    """Turn typed text into evenly-timed words; a lone '...' marks a long pause."""
    words, t = [], 0.0
    for tok in text.split():
        if tok == "...":
            t += 1.5
            continue
        words.append(Word(tok, t, t + 0.3))
        t += 0.3 + gap
    return words


def attach_classifier(app, cfg):
    if cfg.use_classifier and app.classifier is None and cfg.language == "en":
        from speech_assist.classifier import StammerClassifier
        app.classifier = StammerClassifier.load_default()
        print("Stammer detection:", "audio model + rules" if app.classifier else "rules only")


def run_gui(a, cfg, app):
    from speech_assist.gui import GUI

    def worker(emit, cmds, stop):
        """Runs in a thread. The microphone opens only when the user taps Speak."""
        if a.text:  # demo mode: no mic or model
            emit("ready", None)
            while cmds.get() == "listen":
                time.sleep(0.8)
                emit("partial", "  ... I I I w-w-")
                emit("suggest", ["want", "work", "water"])
                time.sleep(0.8)
                emit("final", app.process(fake_words(a.text)))
                emit("done", None)
            return
        from contextlib import closing

        from speech_assist.audio import utterances
        from speech_assist.transcriber import Transcriber
        tr = Transcriber(cfg)          # pre-trained Whisper model, loaded once
        attach_classifier(app, cfg)
        emit("ready", None)
        while cmds.get() == "listen":
            app.rest_state = "G"
            app.device.send("G")
            try:
                with closing(utterances(cfg, stop, max_wait_s=15)) as stream:
                    for final, audio in stream:
                        words = tr.transcribe(audio, app.prompt())
                        if final:
                            emit("final", app.process(words, audio))
                            break          # one sentence per tap
                        emit("partial", " ".join(w.text for w in words))
                        emit("suggest", app.suggest_live(words, audio))
            except Exception as e:         # e.g. no microphone available
                emit("partial", "[microphone error: " + str(e) + "]")
            app.rest_state = "O"
            if app._timer is None or not app._timer.is_alive():
                app.device.send("O")
            emit("done", None)

    GUI(worker, app).mainloop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="auto")
    ap.add_argument("--model", default="base")
    ap.add_argument("--text")
    ap.add_argument("--wav")
    ap.add_argument("--user", default="default", help="profile name (tone, tricky words, fluency)")
    ap.add_argument("--report", metavar="USER", help="print a therapy report for USER and export CSV")
    ap.add_argument("--rules-only", action="store_true", help="skip the audio stammer model")
    ap.add_argument("--gui", action="store_true", help="open the live transcript window")
    a = ap.parse_args()

    if a.report:
        p = Profile.load(a.report)
        print(p.summary_text())
        print("\nCSV written to", p.export_csv())
        return

    cfg = Config(model_size=a.model, serial_port=a.port, use_classifier=not a.rules_only)
    dev = open_device("mock" if a.text else cfg.serial_port, cfg.baud)
    app = Assistant(cfg, dev, Profile.load(a.user))
    try:
        if a.gui:
            run_gui(a, cfg, app)
            return
        if a.text:
            report(app.process(fake_words(a.text)))
            time.sleep(0.1)
            return
        from speech_assist.transcriber import Transcriber
        tr = Transcriber(cfg)
        attach_classifier(app, cfg)
        if a.wav:
            import wave
            import numpy as np
            with wave.open(a.wav) as f:
                raw = f.readframes(f.getnframes())
            audio = np.frombuffer(raw, np.int16).astype("float32") / 32768
            report(app.process(tr.transcribe(audio, app.prompt()), audio))
            return
        from speech_assist.audio import utterances
        dev.send("G")
        print("Listening... (Ctrl+C to quit)")
        for final, audio in utterances(cfg):
            words = tr.transcribe(audio, app.prompt())
            if not final:
                # live transcript: rewrite the same console line as words arrive
                line = "  ... " + " ".join(w.text for w in words)
                print("\r" + line[:110].ljust(112), end="", flush=True)
            else:
                print("\r" + " " * 112 + "\r", end="")
                report(app.process(words, audio))
    except KeyboardInterrupt:
        pass
    finally:
        dev.close()


if __name__ == "__main__":
    main()
