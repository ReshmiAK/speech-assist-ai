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
