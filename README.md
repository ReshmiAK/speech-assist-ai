# Speech Assist AI

A real-time speech assistant for people who stammer. Tap the microphone, speak, and it shows a
live transcript, highlights the words you stammered on, suggests the word you may be stuck on,
and drives a buzzer and LEDs for feedback and emergency alerts. It keeps a private practice log
for each user, with a printable therapy report.

> **Not a medical device.** The emergency-keyword alert and the stammer detection are
> best-effort and can miss or misfire (see [Accuracy](#measured-accuracy)). Do not rely on this
> alone for anyone's safety. Everything runs locally; no audio is sent anywhere.

## Features

- **Tap-to-speak window.** The mic only listens after you tap it. It stops by itself when you
  finish a sentence (or after 15 s of silence), and shows the transcript live as you talk.
- **Stammer detection**, highlighted word by word: repeated words ("I I I"), repeated sounds
  ("b-b-ball"), prolongations, blocks (stuck silences), and fillers ("um", "uh").
- **Personalised suggestions** while you are stuck: completes a partial word ("w-w-" ->
  *water*) or predicts the next word. Each user's own tricky words and fluent sentences are
  ranked first; click a suggestion to hear it spoken in that user's voice.
- **Per-user profiles:** voice, speed and volume, detection sensitivity, personal emergency
  words, and a hand-picked list of "my tricky words" with a smooth-speech % for each.
- **Fluency tracking and therapy report.** Every stammer is counted and logged (time, word,
  type, sentence). One click opens a styled, printable HTML report and writes a CSV.
- **Emergency keywords** ("help", "doctor", "emergency", ...) are matched fuzzily, so a
  stammered "h-h-help" still counts, and trigger the red LED and buzzer.
- **Hardware feedback** over serial (Arduino/ESP32): green = listening, yellow = stammer,
  red + buzzer = emergency. Without hardware, a mock device prints the actions.

## Web demo

A browser version (record or upload up to 30 s, see the highlighted transcript, detected
stammers and suggestions) lives in `webdemo/`. It is stateless: nothing is saved, and it does
not learn from visitors. It has no Arduino or profiles, since those only make sense on your
own machine.

```
pip install -r requirements-demo.txt
python webdemo/app.py                       # http://127.0.0.1:7860
```

Live demo: *add the link here after deploying* (Hugging Face Spaces, free CPU).

To deploy to Hugging Face Spaces: create a free account, run `huggingface-cli login`, build the
audio model (see [Getting the audio model](#getting-the-audio-model)), then:

```
python webdemo/deploy.py --repo YOUR_HF_NAME/speech-assist-ai
```

`--build-only` just assembles the Space folder (`space_build/`, git-ignored) so you can inspect
it. The demo carries the SEP-28k attribution and is for non-commercial use.

## How it works

```
mic -> energy VAD -> Whisper (word timestamps) -+-> text rules: repeats, fillers, "b-b-ball"
                         |                      +-> audio model: prolongation, block, sound rep.
                         +-> keyword match ----------------------------+
                                                                       v
                          events -> per-user profile (counts, log, fluency)  -> GUI / report
                                 -> suggestions (n-gram + user's tricky words) -> GUI
                                 -> LED / buzzer commands over serial
```

- **Transcription:** pre-trained Whisper through `faster-whisper` (`tiny` is fastest; `base` or
  `small` are more accurate). Nothing is fine-tuned.
- **Text rules** find exact words for repetitions and fillers.
- **Audio model:** Whisper removes most stammers from its transcript, so prolongations, blocks
  and sound repetitions are detected from the sound instead. A small logistic-regression head
  reads Whisper's audio-encoder output for each 3 s window of speech (trained on the public
  SEP-28k dataset, see [Accuracy](#measured-accuracy)). If the model file is missing or fails,
  the app falls back to rules only.
- **Suggestions** come from a small built-in phrase list plus what each user actually says.

## Setup (Windows, Python 3.10+)

```
git clone https://github.com/ReshmiAK/speech-assist-ai.git
cd speech-assist-ai
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

The first run downloads the Whisper model (about 75 MB for `tiny`).

## Run

```
python main.py --gui --model tiny --user asha     # the window (recommended)
python main.py --model tiny                       # console only, live microphone
python main.py --text "I I I w-w-want ... h-h-help"   # try the pipeline without a mic
python main.py --wav recording.wav                # a 16-bit mono 16 kHz recording
python main.py --report asha                      # print therapy report + write CSV
python main.py --gui --rules-only                 # skip the audio model
python main.py --gui --port COM3                  # use a specific serial port
python -m unittest discover -s tests              # run the tests
```

In the window: **User** menu and **New user**; **Voice & settings** (voice, speed, volume,
block sensitivity, your emergency words, your tricky words); **Therapy report**.

## Per-user data and privacy

Profiles live in `profiles/` (override with the `SPEECH_ASSIST_PROFILES` environment variable):

| File | Contents |
|---|---|
| `<name>.json` | settings, tricky words, fluency history, learned sentences |
| `<name>.log.jsonl` | one line per stammer: time, word, type, detail, sentence |
| `<name>_report.html`, `<name>_stammers.csv` | generated report and export |

These contain what people said. `profiles/` is git-ignored; keep it that way, and delete a
person's files to remove their data. Audio itself is never stored.

## Hardware (Arduino Uno/Nano/ESP32)

Flash `firmware/speech_assist/speech_assist.ino`, then wire (each LED through a 220 ohm
resistor to GND, buzzer to GND):

| Part   | Pin | Meaning                   |
|--------|-----|---------------------------|
| Green  | D5  | listening                 |
| Yellow | D6  | stammer detected          |
| Red    | D7  | emergency keyword         |
| Buzzer | D8  | pulses with red for 3 s   |

Serial protocol: one byte at 9600 baud: `G`, `Y`, `R`, `O` (off). `--port auto` (default) tries
the first serial port and falls back to the mock device if it cannot open it.

## Measured accuracy

Evaluated on a 1,075-clip subset of SEP-28k (3 s podcast clips, 16 episodes, 3 shows, 480
fluent clips). A class counts as true when 2 of 3 annotators agree. The audio model's scores
come from 5-fold cross-validation grouped by episode, so a speaker is never in both train and
test. Whisper `tiny`.

| Type | Rules only (F1) | Audio model (precision / recall / F1) |
|---|---|---|
| Prolongation | 0.18 | 0.51 / 0.55 / **0.53** |
| Sound repetition | 0.22 | 0.49 / 0.44 / **0.47** |
| Word repetition | 0.54 | 0.57 / 0.62 / 0.60 |
| Interjection (um/uh) | 0.64 | 0.74 / 0.62 / 0.67 |
| Block | 0.08 | 0.28 / 0.14 / 0.18 |
| **Average F1** | **0.33** | **0.49** |

False alarms on fluent clips: 16% (rules) vs 14% (audio model). In the app, word repetition
and interjection still use the text rules (they point at exact words); the audio model
handles prolongation, block and sound repetition.

**Limitations.** Blocks are still weak. The data is podcast speech from a handful of speakers,
not people using this device, and annotators were trained but not clinicians, so treat these
numbers as indicative, not clinical. Whisper `tiny` is fast but misrecognises words; the audio
model adds about 0.8 s of CPU per 3 s of speech after a sentence ends.

### Getting the audio model

The trained model (`models/stammer_clf_tiny.pkl`) is **not in the repo**: it is derived from
SEP-28k, which is licensed CC BY-NC 4.0 (non-commercial) and whose audio belongs to the
podcasters. Never commit the clips or the model. To build it yourself (about 40 minutes,
roughly 1 GB of temporary downloads, ~100 MB kept):

```
pip install -r requirements-eval.txt
git clone https://github.com/apple/ml-stuttering-events-dataset D:\datasets\sep28k\repo
python evaluation/prepare_sep28k.py                        # downloads and cuts ~1,000 clips
python evaluation/extract_embeddings.py --model tiny       # Whisper-encoder features (~15 min)
python evaluation/train_classifier.py --model tiny --save  # CV scores + writes models/*.pkl
```

Other evaluation scripts: `evaluate.py` (precision/recall/F1 of the rule detector) and
`tune.py` (threshold tuning on one split, scored on held-out episodes). Paths default to
`D:\datasets\sep28k`; change them with `--manifest` / `--out`. Some podcast links in the
dataset are dead, so expect fewer clips than planned.

## Project layout

```
main.py                    entry point (GUI, console, --text, --wav, --report)
speech_assist/
  audio.py                 microphone capture + voice-activity detection
  transcriber.py           faster-whisper with word timestamps
  stammer.py               text/timing rules: repeats, fillers, blocks, prolongations
  classifier.py            audio-based model for prolongation, block, sound repetition
  keywords.py              fuzzy emergency-keyword matching
  predictor.py             word completion and next-word suggestions
  profile.py               per-user settings, tricky words, stammer log, fluency stats
  report.py                HTML therapy report
  app.py                   the pipeline that ties it together
  gui.py                   Tkinter window
  hardware.py              serial device + mock
  config.py                every threshold in one place
webdemo/                   Gradio web demo + Hugging Face Space deploy script
firmware/speech_assist/    Arduino sketch
evaluation/                dataset download, evaluation, tuning, classifier training
tests/                     unit tests (25)
```

## Troubleshooting

- **"DLL load failed ... Application Control policy has blocked this file."** Windows Smart
  App Control sometimes blocks unsigned Python packages (`av`, `scipy`, `ctranslate2`) at
  random. Just run the command again. If it keeps happening, Smart App Control (Windows
  Security -> App & browser control) is the setting to look at. The app already works around
  the `av` package, which it does not need.
- **No microphone / wrong microphone:** the default input device is used; set it in Windows
  Sound settings.
- **Nothing happens at the Arduino:** check the COM port and baud rate, and close the Arduino
  serial monitor. The console says whether it connected or fell back to the mock device.
- **Slow responses:** use `--model tiny`, or `--rules-only` to skip the audio model.
- **Hugging Face symlink warning on Windows:** harmless. Set `HF_HUB_DISABLE_SYMLINKS_WARNING=1`
  to hide it.

## Ideas for later

Whisper `base`/`small` encoder features (may help blocks), a feedback button ("that was
wrong") to adapt thresholds per person, a stronger language model for suggestions, and
fine-tuning Whisper on stammered speech (needs a GPU and a larger dataset).
