"""Speech Assist AI - web demo (Gradio). Runs locally or on Hugging Face Spaces.

  python webdemo/app.py          # http://127.0.0.1:7860

Record or upload up to 30 s of speech. The demo transcribes it (pre-trained Whisper tiny),
highlights stammered words, lists what was detected and suggests the next word.
Nothing is saved: no profiles, no learning from visitors, audio files are deleted quickly.
"""
import sys
from math import gcd
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):            # works from the repo (webdemo/) and on a Space (root)
    sys.path.insert(0, str(p))

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402

from speech_assist.app import Assistant  # noqa: E402
from speech_assist.classifier import StammerClassifier  # noqa: E402
from speech_assist.config import Config  # noqa: E402
from speech_assist.hardware import NullDevice  # noqa: E402
from speech_assist.transcriber import Transcriber  # noqa: E402

GITHUB = "https://github.com/ReshmiAK/speech-assist-ai"
MAX_SECONDS = 30
SR = 16000
LABELS = {"repetition": "repeated word", "sound_repetition": "repeated sound",
          "prolongation": "prolongation", "block": "block", "filler": "filler (um/uh)",
          "hidden_repetition": "hidden repetition"}

cfg = Config(model_size="tiny")
_transcriber = Transcriber(cfg)                       # pre-trained Whisper, loaded once
_classifier = StammerClassifier.load_default()        # audio model (None -> rules only)
_assistant = Assistant(cfg, NullDevice(), classifier=_classifier, persist=False)
MODE = "audio model + rules" if _classifier else "rules only"


def to_16k_mono(sr, data):
    x = np.asarray(data)
    if x.dtype.kind in "iu":                          # int16 -> float in [-1, 1]
        x = x.astype("float32") / float(np.iinfo(x.dtype).max)
    x = x.astype("float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly
        g = gcd(SR, int(sr))
        x = resample_poly(x, SR // g, int(sr) // g).astype("float32")
    return x


def analyze(audio):
    empty = ([], "Record something or upload a clip, then press **Analyze**.", "")
    if audio is None:
        return empty
    x = to_16k_mono(*audio)
    note = ""
    if len(x) > MAX_SECONDS * SR:
        x, note = x[:MAX_SECONDS * SR], f"*Only the first {MAX_SECONDS} seconds were analysed.*\n\n"
    if len(x) < SR // 2 or float(np.sqrt(np.mean(x ** 2))) < 0.003:
        return ([], note + "No speech detected. Try again closer to the microphone.", "")

    words = _transcriber.transcribe(x, _assistant.prompt())
    if not words:
        return ([], note + "Could not make out any words.", "")
    r = _assistant.process(words, x)

    transcript = [(w + " ", {"stammer": "stammer", "emergency": "emergency"}.get(k))
                  for w, k in r["flags"]]
    flagged = len(r["stuck"])
    fluency = round(100 * (1 - flagged / len(r["flags"])))

    lines = [note + f"**Fluency of this recording: {fluency}%** "
             f"({flagged} of {len(r['flags'])} words flagged)\n"]
    if r["events"]:
        lines.append("**Detected**\n")
        for e in r["events"]:
            lines.append(f"- {LABELS.get(e.kind, e.kind)}: *{e.word}* {e.detail}".rstrip())
    else:
        lines.append("No stammers detected.")
    if r["keywords"]:
        lines.append("\n**Emergency keyword heard:** " + ", ".join(r["keywords"]) +
                     " (on the real device this lights the red LED and sounds the buzzer)")
    sugg = ("**Suggested next words:** " + "  |  ".join(r["suggestions"])) \
        if r["suggestions"] else ""
    return transcript, "\n".join(lines), sugg


with gr.Blocks(title="Speech Assist AI", delete_cache=(300, 300)) as demo:
    gr.Markdown(
        "# Speech Assist AI: stammer detection demo\n"
        "Record or upload up to 30 s of speech. It is transcribed with pre-trained OpenAI "
        "Whisper, stammered words are highlighted, and likely next words are suggested.\n\n"
        "**Privacy:** audio is processed in memory and not stored or used for learning. "
        "Even so, avoid saying anything sensitive on a public demo.  \n"
        "**Tip:** use a quiet room and speak close to the microphone. Fans, music and "
        "background noise make Whisper mishear words and cause false detections.  \n"
        "**Not a medical device.** Detection is best-effort and can miss or misfire."
    )
    audio = gr.Audio(sources=["microphone", "upload"], type="numpy",
                     label="Your speech (max 30 s)")
    go = gr.Button("Analyze", variant="primary")
    transcript = gr.HighlightedText(
        label="Transcript (amber = stammer, red = emergency word)",
        color_map={"stammer": "#f59e0b", "emergency": "#ef4444"},
        show_legend=False, combine_adjacent=False)
    summary = gr.Markdown()
    suggestions = gr.Markdown()

    ins, outs = [audio], [transcript, summary, suggestions]
    go.click(analyze, ins, outs, concurrency_limit=1)
    audio.stop_recording(analyze, ins, outs, concurrency_limit=1)
    audio.upload(analyze, ins, outs, concurrency_limit=1)

    with gr.Accordion("How it works and how accurate it is", open=False):
        gr.Markdown(
            f"Detection mode: **{MODE}**. Repeated words and fillers come from the transcript; "
            "prolongations, blocks and repeated sounds come from a small classifier on "
            "Whisper's audio features.\n\n"
            "Measured on 1,075 labelled clips from public podcasts, held-out episodes: average "
            "F1 **0.49** (rule-based baseline 0.33); prolongation 0.53, sound repetition 0.47, "
            "word repetition 0.60, interjection 0.67, **block only 0.18**. About 14% of fluent "
            "clips are wrongly flagged. Podcast speech from a few speakers is not "
            "representative of everyone, so treat these as indicative, not clinical.\n\n"
            f"Source code, hardware (Arduino buzzer/LED) and the evaluation: [GitHub]({GITHUB}).\n\n"
            "The audio model was trained on the SEP-28k dataset (Lea et al., Apple, ICASSP 2021; "
            "CC BY-NC 4.0). This demo is for non-commercial use.")

if __name__ == "__main__":
    demo.queue(max_size=8).launch()
