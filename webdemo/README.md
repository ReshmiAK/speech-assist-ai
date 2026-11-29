---
title: Speech Assist AI
emoji: 🎤
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
short_description: Stammer detection demo with Whisper
---

# Speech Assist AI: stammer detection demo

Record or upload up to 30 s of speech. It is transcribed with pre-trained OpenAI Whisper
(`tiny`), stammered words are highlighted, and likely next words are suggested.

- Source code, Arduino buzzer/LED hardware and evaluation: https://github.com/ReshmiAK/speech-assist-ai
- Not a medical device. Audio is processed in memory and not stored.
- The audio model was trained on SEP-28k (Lea et al., ICASSP 2021, CC BY-NC 4.0).
  Non-commercial use only.
