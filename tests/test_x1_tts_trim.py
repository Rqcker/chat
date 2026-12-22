import importlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))


def load(monkeypatch):
    monkeypatch.setenv("COQUI_TOS_AGREED", "1")  # import only; nothing is synthesised
    return importlib.import_module("x1_tts")


def test_trim_bounds_cuts_silence_and_keeps_pad(monkeypatch):
    m = load(monkeypatch)
    sr = m.SR
    w = np.zeros(sr * 2, np.float32)
    w[sr // 2:sr] = 0.5  # 0.5 s of sound between 0.5 s and 1.0 s
    a, b = m.trim_bounds(w)
    pad = int(0.03 * sr)
    assert (a, b) == (sr // 2 - pad, sr + pad)


def test_trim_bounds_silent_and_empty(monkeypatch):
    m = load(monkeypatch)
    assert m.trim_bounds(np.zeros(100, np.float32)) == (0, 100)
    assert m.trim_bounds(np.zeros(0, np.float32)) == (0, 0)
