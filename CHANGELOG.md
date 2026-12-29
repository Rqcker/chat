# Changelog

Versions follow [semantic versioning](https://semver.org).

## v1.1.3 (2026-12-29)

The released weights are unchanged.

Changed

- Stage 1 uses `deepseek-flash` by default, with thinking off. The Gemini default is `gemini-3.5-flash-lite`.
- `requirements/README.md`: running Hallo2 without `xformers`.
- `README.md`: folder layout of the face model, and the face model for Arc2Face.
- `DOCS.md`: SyncNet weights, and the log folder for evaluation.

## v1.1.2 (2026-12-28)

The released weights are unchanged.

Added

- `DOCS.md`: training guide, sound environment and evaluation set.
- `X1_TEXT_ARGS` for `x1_gen_core.sh`: extra arguments for stage 1, such as another language model.

Changed

- `x1_gen_core.sh` generates the faces from the identity descriptors when no HDTF folder is set or found.
- `train_rfbg.py --paired` centres the partner window on the target segment, as `x1_refine.py` does, when the two clips are equally long to within one segment.
- `encode_hdtf_latents.py --preserve-tree` encodes all clips by default, so that pairs stay complete, and warns about video that is not square.

Fixed

- `x1_compose.py` finds the videos of a run with `SFBG=1`.
- `train_rfbg.py --resume` reads the architecture from the checkpoint.
- `lse_video.py` works with SyncNet checkouts whose constructor takes no device.
- The requirement files list the packages that Hallo2, insightface and the metric scripts import.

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
- `DOCS.md`: configuration, evaluation scope and FID references. `README.md`: stage 6 and `CLIP_SECS`.

## v1.1.0 (2026-12-22)

The released weights are unchanged, and the new options are off by default.

Added

- `x1_tts.py --iw-span audio`: silence around a back-channel is trimmed, and its planned span follows its audio instead of a fixed 0.5 s.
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
