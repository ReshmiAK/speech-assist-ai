# Speech Assist AI

Real-time speech assistant for people who stammer: Whisper transcription, stammer
detection, assistive word prediction, and buzzer/LED feedback (emergency keywords).

## Run

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

python main.py --text "I I I w-w-want ... h-h-help"   # no mic/hardware needed
python main.py                                        # live mic, auto-detect Arduino
python main.py --port COM3 --model tiny               # explicit port, faster model
python -m unittest discover -s tests                  # tests
```

If no serial device is found, a mock device prints LED/buzzer actions to the console.

## Hardware (Arduino Uno/Nano/ESP32)

Flash `firmware/speech_assist/speech_assist.ino`, then wire (each LED via 220 ohm to GND):

| Part   | Pin | Meaning                 |
|--------|-----|-------------------------|
| Green  | D5  | listening               |
| Yellow | D6  | stammer detected        |
| Red    | D7  | emergency keyword       |
| Buzzer | D8  | pulses with red (3 s)   |

Serial protocol is one byte at 9600 baud: `G`, `Y`, `R`, `O`.

## Layout

- `speech_assist/audio.py` mic capture + energy VAD
- `speech_assist/transcriber.py` faster-whisper with word timestamps
- `speech_assist/stammer.py` repetitions, sound repetitions, prolongations, blocks, fillers
- `speech_assist/keywords.py` fuzzy emergency keyword match
- `speech_assist/predictor.py` bigram next-word and prefix completion (learns from fluent speech)
- `speech_assist/hardware.py` serial device and mock
- `speech_assist/config.py` all thresholds and the keyword list

## Notes / next steps

- Whisper often removes stutters. The `initial_prompt` helps, but tune it and the
  thresholds in `config.py` with real recordings (SEP-28k / FluencyBank).
- Possible upgrades: a trained classifier for stammer type, an LLM-based predictor,
  and a GUI.

## Measured accuracy (honest numbers)

Evaluated on a 1,075-clip subset of SEP-28k (3-second podcast clips, 16 episodes, 3 shows,
480 fluent clips). A class is "true" when 2 of 3 annotators agree. Scores for the trained
model come from 5-fold cross-validation grouped by episode, so a speaker never appears in
both train and test.

| Type | Rules only (F1) | Audio model (precision / recall / F1) |
|---|---|---|
| Prolongation | 0.18 | 0.51 / 0.55 / **0.53** |
| Sound repetition | 0.22 | 0.49 / 0.44 / **0.47** |
| Word repetition | 0.54 | 0.57 / 0.62 / 0.60 |
| Interjection (um/uh) | 0.64 | 0.74 / 0.62 / 0.67 |
| Block | 0.08 | 0.28 / 0.14 / 0.18 |
| **Average F1** | **0.33** | **0.49** |

False alarms on fluent clips: 16% (rules) vs 14% (audio model).

**How detection works now:** repeated words, "um/uh" and written-out stutters ("b-b-ball")
come from the transcript rules (they point at exact words). Prolongations, blocks and sound
repetitions come from a small classifier on Whisper's audio encoder (`speech_assist/classifier.py`),
because the transcript hides them. Each 3 s window costs about 0.8 s of CPU. Run with
`--rules-only` to disable it. Without `models/stammer_clf_tiny.pkl` the app uses rules only.

Blocks remain weak, and podcast speech from a few speakers is not the same as people using
this device: treat these as indicative, not clinical, accuracy.

Reproduce (SEP-28k labels are CC BY-NC 4.0 and the audio belongs to the podcasters, so the
clips and the trained model are never committed):

```
python evaluation/prepare_sep28k.py                       # ~1,000 clips, ~100 MB
python evaluation/evaluate.py --model tiny                # rule detector, precision/recall/F1
python evaluation/tune.py --model tiny                    # threshold tuning on held-out episodes
python evaluation/extract_embeddings.py --model tiny      # Whisper-encoder features (~15 min)
python evaluation/train_classifier.py --model tiny --save # CV scores + writes models/*.pkl
```
