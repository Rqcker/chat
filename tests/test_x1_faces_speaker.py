"""Unit tests for the choice of two HDTF speakers and for the FID manifest."""
import ast
import os
import re
from pathlib import Path

SOURCE = (Path(__file__).resolve().parents[1] / "scripts" / "x1_faces.py").read_text(encoding="utf-8")


def test_speaker_of_a_clip():
    node = next(n for n in ast.parse(SOURCE).body if isinstance(n, ast.FunctionDef) and n.name == "hdtf_speaker")
    space = {"re": re, "os": os}
    exec(compile(ast.Module([node], []), "x1_faces", "exec"), space)
    who = space["hdtf_speaker"]
    assert who("/a/WXX_SpeakerOne1_000_2997_3077.mp4") == who("/b/WXX_SpeakerOne0_000_3159_3239.mp4") == "WXX_SpeakerOne"
    assert who("WXX_SpeakerOne_000_3807_3887.mp4") != who("WXX_SpeakerTwo_000_4050_4130.mp4")
    assert who("RD_Radio50_000_243_323.mp4") != who("RD_Radio1_000_324_404.mp4")


def test_manifest_without_pairs_is_an_error(tmp_path):
    import types
    source = (Path(__file__).resolve().parents[1] / "scripts" / "fid_paired_gt.py").read_text(encoding="utf-8")
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "cmd_manifest")
    import sys
    space = {"sys": sys, "recover_manifest": lambda *a: {"pairs": {}, "gaps": []}}
    exec(compile(ast.Module([node], []), "fid_paired_gt", "exec"), space)
    out = tmp_path / "m.json"
    try:
        space["cmd_manifest"](types.SimpleNamespace(logs_dir="l", eval_dir="e", clips_dir="c", out=str(out), verify=False))
    except SystemExit as e:
        assert "no pair" in str(e) and not out.exists()
    else:
        raise AssertionError("an empty manifest was accepted")
