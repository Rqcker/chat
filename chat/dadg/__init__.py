"""Dyadic Audio Dialogue Generation (paper Sec. 4.1-4.2).

Organises a dialogue into per-speaker, interactive, emotion-aware, time-stamped
audio units (the IAR block). Waveforms are synthesised by
``scripts/x1_tts.py``.
"""

from .organise import active_speaker, build_audio_units, listener
from .plan import plan_audio, run_iar

__all__ = ["plan_audio", "run_iar", "build_audio_units", "active_speaker", "listener"]
