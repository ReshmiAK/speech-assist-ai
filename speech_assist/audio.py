"""Microphone capture with simple energy-based voice activity detection."""
import queue

import numpy as np

from .config import Config


def utterances(cfg: Config):
    """Yield (is_final, audio) pairs: growing partials while speaking, then the final utterance."""
    import sounddevice as sd

    frame = int(cfg.sample_rate * cfg.frame_ms / 1000)
    q: queue.Queue = queue.Queue()

    def cb(indata, frames, t, status):
        q.put(indata[:, 0].copy())

    buf, silent, speaking, since_partial = [], 0.0, False, 0.0
    with sd.InputStream(samplerate=cfg.sample_rate, channels=1, dtype="float32",
                        blocksize=frame, callback=cb):
        while True:
            chunk = q.get()
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            if rms > cfg.vad_energy_threshold:
                speaking, silent = True, 0.0
                buf.append(chunk)
                since_partial += cfg.frame_ms / 1000
            elif speaking:
                buf.append(chunk)
                silent += cfg.frame_ms / 1000
            dur = len(buf) * cfg.frame_ms / 1000
            if (speaking and since_partial >= cfg.partial_interval_s
                    and q.qsize() < 5 and dur >= cfg.min_utterance_s):
                since_partial = 0.0
                yield False, np.concatenate(buf)
            if speaking and (silent >= cfg.end_silence_s or dur >= cfg.max_utterance_s):
                if dur >= cfg.min_utterance_s:
                    yield True, np.concatenate(buf)
                buf, silent, speaking, since_partial = [], 0.0, False, 0.0
