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
480 fluent clips), Whisper `tiny`, a class counts as true when 2 of 3 annotators agree.
Thresholds were tuned on a 60% split made by episode; the app defaults come from that.

| Type | Precision | Recall | F1 |
|---|---|---|---|
| Word repetition | 0.48 | 0.62 | 0.54 |
| Interjection (um/uh) | 0.65 | 0.63 | 0.64 |
| Sound repetition | 0.25 | 0.19 | 0.22 |
| Prolongation | 0.35 | 0.12 | 0.18 |
| Block | 0.18 | 0.05 | 0.08 |
| Any stammer (no interjection) | 0.74 | 0.51 | 0.61 |

False alarms: 16% of fluent clips get at least one non-filler flag. Whisper `tiny` takes
about 1.2 s per 3 s clip on this laptop's CPU.

**What this means:** repetitions and fillers are detected reasonably; blocks, prolongations
and sound repetitions are weak, because rule-based detection from word timestamps cannot
see them well. Threshold tuning does not fix that. The next step is a classifier trained on
audio embeddings. Podcast speech from a few speakers is not the same as people using this
device, so treat these as indicative, not clinical, accuracy.

Reproduce (SEP-28k labels are CC BY-NC 4.0 and the audio belongs to the podcasters, so the
clips are never committed):

```
python evaluation/prepare_sep28k.py      # ~1,000 clips, ~100 MB, raw audio deleted after cutting
python evaluation/evaluate.py --model tiny
python evaluation/tune.py --model tiny   # tune on one split, report on held-out episodes
```

