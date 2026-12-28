"""Which videos stage 6 joins, and where paired training places the partner window."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from train_rfbg import PairedWindows  # noqa: E402
from x1_compose import choose_pair  # noqa: E402


def _names(pair):
    return [os.path.basename(p) for p in pair]


def test_compose_prefers_the_refined_pair(tmp_path):
    for n in ("video_i", "video_j", "video_refined_i"):
        (tmp_path / f"{n}.mp4").touch()
    assert _names(choose_pair(str(tmp_path))) == ["video_i.mp4", "video_j.mp4"]  # one refined side only
    (tmp_path / "video_refined_j.mp4").touch()
    assert _names(choose_pair(str(tmp_path))) == ["video_refined_i.mp4", "video_refined_j.mp4"]


def test_compose_finds_the_sfbg_pair(tmp_path):
    for n in ("video_i", "video_j", "video_refined_i_sfbg", "video_refined_j_sfbg"):
        (tmp_path / f"{n}.mp4").touch()
    want = ["video_refined_i_sfbg.mp4", "video_refined_j_sfbg.mp4"]
    assert _names(choose_pair(str(tmp_path))) == want
    assert _names(choose_pair(str(tmp_path), "video_refined_{side}_sfbg")) == want


def test_compose_takes_the_later_refinement(tmp_path):
    for t, n in enumerate(("video_refined_{}", "video_refined_{}_sfbg")):
        for s in "ij":
            p = tmp_path / f"{n.format(s)}.mp4"
            p.touch()
            os.utime(p, (1000 + t, 1000 + t))
    assert _names(choose_pair(str(tmp_path)))[0] == "video_refined_i_sfbg.mp4"
    for s in "ij":
        os.utime(tmp_path / f"video_refined_{s}.mp4", (2000, 2000))
    assert _names(choose_pair(str(tmp_path)))[0] == "video_refined_i.mp4"


def test_compose_stops_when_a_video_is_missing(tmp_path):
    with pytest.raises(SystemExit):
        choose_pair(str(tmp_path))
    with pytest.raises(SystemExit):
        choose_pair(str(tmp_path), "video_refined")


def _pair(root, n_expert, n_novice):
    for side, n in (("Expert_video", n_expert), ("Novice_video", n_novice)):
        d = root / "s1" / side
        d.mkdir(parents=True)
        torch.save(torch.arange(n).float().view(n, 1, 1, 1).expand(n, 4, 2, 2).clone(), d / "0.pt")
    return PairedWindows(str(root), frames=16, partner_frames=48, partner_dropout=0.0)


def test_partner_window_is_centred_on_the_target(tmp_path):
    ds = _pair(tmp_path, 250, 250)
    for k in range(200):
        x0, _, partner, _ = ds[k % 2]
        start, p = int(x0[0, 0, 0, 0]), int(partner[0, 0, 0, 0])
        assert partner.shape[0] == 48
        assert p == min(max(start - 16, 0), 250 - 48)


def test_partner_window_stays_inside_a_shorter_side(tmp_path):
    ds = _pair(tmp_path, 250, 100)
    for k in range(100):
        _, _, partner, _ = ds[k % 2]
        assert partner.shape[0] == 48
