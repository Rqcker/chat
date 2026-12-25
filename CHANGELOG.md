# Changelog

Versions follow [semantic versioning](https://semver.org).

## Unreleased

The released weights are unchanged.

Changed

- `x1_faces.py --hdtf-dir` draws the two people of a dyad from two different HDTF speakers. Some seeds therefore give another second person.
- `lse_video.py --speech-only` marks a side without speech with `NO_SPEECH = 1`, and stops when the GPU runs out of memory instead of leaving segments out.
- `fid_paired_gt.py manifest` stops with a message when no pair is found.
- Evaluation and quick-start commands in `DOCS.md` and `README.md` are more explicit.

## v1.1.0 (2026-12-22)

The released weights are unchanged, and the new options are off by default.

Added

- `x1_tts.py --iw-span audio`: a back-channel lasts as long as its own audio instead of 0.5 s.
- `x1_refine.py --bf16`: faster RFBG sampling on CUDA. The output is not bit-identical to fp32.
- `x1_video.py` keeps the full Hallo2 log as `hallo2_{i,j}.full.log`.
- `fvd_video.py --ref-per-video`: cap on the clips taken from each reference video.
- Continuous integration runs the unit tests on CPU.

Changed

- Evaluation scripts print the score only, and report skipped faces and clips.
- Documentation and licence wording updated.

Fixed

- `train_rfbg.py` draws pseudo-partners uniformly; the last clip was drawn too rarely.
- `x1_refine.py --weights raw` works with an SFBG checkpoint, and `ema` stops with a clear message if there is no EMA copy.

## v1.0.0 (2026-09-11)

First public release: the six-stage pipeline from one text prompt to a paired dyadic audio-visual clip, the two IFBR refinement weights (RFBG and SFBG) under `checkpoints/LICENSE`, the training and evaluation scripts documented in `DOCS.md`, and 119 unit tests that need neither a GPU nor a network.
