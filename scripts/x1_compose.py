"""X1 step 5 (video env): compose the paired dyadic clip + score it.

Places the two talking-head videos side by side, mixes both speakers' tracks into
one stereo-ish mono mix, writes dyadic.mp4, and reports CSIM for each side against
its identity portrait.

Usage:
  python scripts/x1_compose.py --out x1_out --insightface-root ~/.insightface
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_ROOT = os.path.dirname(HERE)
sys.path.insert(0, CODE_ROOT)


def speech_rms(x: np.ndarray, sr: int) -> float:
    """RMS over the 50 ms windows that hold speech. Over the whole track, the speaker who talks
    less would count as quieter and be turned up."""
    hop = sr // 20
    if len(x) < hop:
        return float(np.sqrt(np.mean(x**2)) + 1e-9)
    power = np.mean(x[: len(x) // hop * hop].reshape(-1, hop) ** 2, axis=1)
    return float(np.sqrt(np.mean(power[power >= (0.15**2) * power.max()])) + 1e-9)


def choose_pair(out: str, name: str = "") -> "tuple[str, str]":
    """Paths of the two videos to join. Both sides come from one name, so that a refined side is
    never joined with an unrefined one. ``{side}`` in the name marks where i or j goes."""
    def paths(n: str) -> "tuple[str, str]":
        n = n if "{side}" in n else n + "_{side}"
        return tuple(os.path.join(out, n.replace("{side}", s) + ".mp4") for s in "ij")

    names = [name] if name else ["video_refined", "video_refined_{side}_sfbg", "video_sr", "video"]
    found = [p for p in map(paths, names) if all(map(os.path.isfile, p))]
    refined = [p for p in found if "video_refined" in os.path.basename(p[0])]
    if refined:  # with and without SFBG in one folder: take the later run
        return max(refined, key=lambda p: os.path.getmtime(p[0]))
    if found:
        return found[0]
    raise SystemExit(f"missing {' or '.join(paths(names[-1]))}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--insightface-root", required=True)
    ap.add_argument("--frames-per-video", type=int, default=16)
    ap.add_argument("--video-name", default=None,
                    help="videos to use, e.g. video_refined for video_refined_i.mp4 and video_refined_j.mp4, "
                         "or 'video_refined_{side}_sfbg' (default: the "
                         "latest refined pair, else video_sr, else video)")
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    import soundfile as sf
    from moviepy.editor import AudioFileClip, VideoFileClip, clips_array

    videos = dict(zip("ij", choose_pair(out, args.video_name or "")))

    def pick_track(side: str) -> str:
        hq = os.path.join(out, f"track_{side}_24k.wav")  # prefer the native-rate mix track
        return hq if os.path.isfile(hq) else os.path.join(out, f"track_{side}.wav")

    # stereo mix: speaker i panned left, j panned right; RMS-balanced, peak-limited
    wi, sr_i = sf.read(pick_track("i"), dtype="float32")
    wj, sr_j = sf.read(pick_track("j"), dtype="float32")
    assert sr_i == sr_j, f"track rates differ: {sr_i} vs {sr_j}"
    n = max(len(wi), len(wj))
    wi = np.pad(wi, (0, n - len(wi)))
    wj = np.pad(wj, (0, n - len(wj)))
    li, lj = speech_rms(wi, sr_i), speech_rms(wj, sr_i)
    if min(li, lj) > 1e-6:  # a side without any sound is left alone
        wi, wj = wi * (max(li, lj) / li), wj * (max(li, lj) / lj)
    stereo = np.stack([0.75 * wi + 0.25 * wj, 0.25 * wi + 0.75 * wj], axis=1)
    peak = float(np.abs(stereo).max())
    if peak > 0.95:
        stereo *= 0.95 / peak
    mix_path = os.path.join(out, "mix_stereo.wav")
    sf.write(mix_path, stereo, sr_i)

    print(f"videos: {videos['i']}, {videos['j']}")
    vi = VideoFileClip(videos["i"])
    vj = VideoFileClip(videos["j"])
    amix = AudioFileClip(mix_path)
    # clamp to the shortest stream minus an epsilon: moviepy raises if audio is
    # read past its decoded duration (video is often a frame or two longer)
    dur = min(vi.duration, vj.duration, amix.duration) - 0.05
    vi, vj = vi.subclip(0, dur), vj.subclip(0, dur)
    dyad = clips_array([[vi, vj]]).set_audio(amix.subclip(0, dur))
    dst = os.path.join(out, "dyadic.mp4")
    dyad.write_videofile(dst, codec="libx264", audio_codec="aac", fps=25,
                         audio_fps=sr_i, logger=None)
    print(f"saved {dst} ({dur:.2f}s, stereo mix @ {sr_i}Hz)")

    # CSIM per side vs its identity portrait
    from PIL import Image

    from chat.eval import identity_similarity
    from chat.eval.extractors import ArcFaceExtractor

    sys.path.insert(0, HERE)
    from csim_video import video_frames_uint8

    ext = ArcFaceExtractor(root=args.insightface_root)
    for side in ("i", "j"):
        ref = ext.embed_frame(np.array(Image.open(os.path.join(out, f"identity_{side}.png")).convert("RGB")))
        frames = video_frames_uint8(videos[side], args.frames_per_video)
        embs, skipped = ext.embed_frames(frames)
        csim = identity_similarity(embs, np.tile(ref, (embs.shape[0], 1)))
        print(f"CSIM speaker {side}: {csim:.4f} ({embs.shape[0]} faces, {skipped} skipped)")


if __name__ == "__main__":
    main()
