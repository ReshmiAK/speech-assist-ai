from dataclasses import dataclass


@dataclass
class Config:
    # --- audio / VAD ---
    sample_rate: int = 16000
    frame_ms: int = 30
    vad_energy_threshold: float = 0.015   # RMS level treated as speech
    end_silence_s: float = 0.9            # silence that ends an utterance
    max_utterance_s: float = 8.0
    min_utterance_s: float = 0.4
    partial_interval_s: float = 1.0       # how often the live transcript refreshes

    # --- whisper ---
    model_size: str = "base"              # tiny / base / small
    device: str = "cpu"
    compute_type: str = "int8"
    language: str = "en"
    # Priming text encourages Whisper to keep repetitions and fillers.
    initial_prompt: str = "Um, uh, I-I-I want to, to, to go. B-b-but I, I can't."

    # --- stammer detection ---
    block_gap_s: float = 1.0              # silent gap between words = block
    prolong_s_per_char: float = 0.5       # word longer than len*this ...
    prolong_min_s: float = 1.3            # ... and at least this long
    hidden_gap_min_s: float = 0.2         # gap before a word worth inspecting
    hidden_voiced_min_s: float = 0.2      # untranscribed sound this long = hidden stammer
    hidden_energy_threshold: float = 0.015  # RMS counted as sound when checking gaps
    hidden_edge_head_s: float = 0.0       # ignore start of gap (previous word's tail)
    hidden_edge_tail_s: float = 0.25      # ignore end of gap (next word's late timestamp)
    repeat_min: int = 2                   # same word N times in a row
    fillers: tuple = ("um", "uh", "uhm", "umm", "er", "erm", "ah", "hmm")

    # use the trained audio model (models/stammer_clf_tiny.pkl) for blocks, prolongations
    # and sound repetitions; the text rules still handle repeated words and fillers
    use_classifier: bool = True

    # --- emergency keywords ---
    keywords: tuple = ("help", "emergency", "pain", "doctor", "police",
                       "fire", "ambulance", "hurt", "danger")
    keyword_fuzzy_cutoff: float = 0.8

    # --- hardware ---
    serial_port: str = "auto"             # "auto", "COM3", "/dev/ttyUSB0", or "mock"
    baud: int = 9600
    stammer_hold_s: float = 2.0           # how long the yellow LED stays on
