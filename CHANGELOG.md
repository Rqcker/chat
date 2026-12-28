# Changelog

Versions follow [semantic versioning](https://semver.org).

## v1.1.1 (2026-12-28)

The released weights are unchanged.

Added

- `x1_text.py --iw-seed`, and `IW_SEED` for `x1_gen_core.sh`: seed of the back-channel draw, so that dialogues can differ.
- `x1_compose.py --video-name`: choose which videos are joined. The default is now the refined pair if it exists.

Changed

- `train_rfbg.py` and `train_sfbg.py`: every data-loader worker has its own random generator, a resumed run continues with new draws, and training stops if the loss is not finite.
- `x1_compose.py` matches the loudness of the two speakers on their speech only.
- `x1_refine.py` and `silence_stability.py` count short back-channels as speech.
- `x1_video.py` removes the segments of an earlier run before it starts.
- `fid_paired_gt.py build` asks for a verified manifest, or `--allow-unverified`.

- `x1_faces.py --hdtf-dir` draws the two people of a dyad from two different HDTF speakers. Some seeds therefore give another second person.
- `lse_video.py --speech-only` marks a side without speech with `NO_SPEECH = 1`, and stops when the GPU runs out of memory instead of leaving segments out.
- `fid_paired_gt.py manifest` stops with a message when no pair is found.
- `train_rfbg.py --no-bf16` turns mixed precision off.
- The requirement files name the PyTorch wheel index.
- `DOCS.md`: more differences from the paper listed, what is not included, and what the FID references contain. `README.md`: stage 6 and `CLIP_SECS`.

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
