"""Whisper transcription with word-level timestamps."""
from .config import Config
from .stammer import Word


def _allow_blocked_av():
    """faster-whisper imports PyAV only to decode audio *files*. We always pass raw
    numpy audio, so if a security policy blocks PyAV's DLLs, stub it out."""
    import sys
    import types
    try:
        import av  # noqa: F401
    except ImportError:
        for name in [m for m in sys.modules if m == "av" or m.startswith("av.")]:
            del sys.modules[name]
        sys.modules["av"] = types.ModuleType("av")


class Transcriber:
    def __init__(self, cfg: Config):
        _allow_blocked_av()
        from faster_whisper import WhisperModel
        self.cfg = cfg
        self.model = WhisperModel(cfg.model_size, device=cfg.device,
                                  compute_type=cfg.compute_type)

    def transcribe(self, audio, prompt: str | None = None) -> list[Word]:
        segs, _ = self.model.transcribe(
            audio, language=self.cfg.language, word_timestamps=True,
            initial_prompt=prompt or self.cfg.initial_prompt,
            condition_on_previous_text=False, vad_filter=False,
            beam_size=1, temperature=0.0)
        words = []
        for s in segs:
            for w in (s.words or []):
                words.append(Word(w.word.strip(), w.start, w.end))
        return words
