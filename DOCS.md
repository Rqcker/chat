# CHAT documentation

Technical reference for the CHAT release (ECCV 2026). Start with the
[`README`](README.md) for installation and a first run; [`CHANGELOG.md`](CHANGELOG.md)
lists what each version changes.

- [Pipeline](#pipeline)
- [Configuration](#configuration)
- [Options](#options)
- [Training](#training)
- [Evaluation](#evaluation)
- [Third-party components](#third-party-components)
- [Data](#data)

## Pipeline

| Stage | Script | Output |
|---|---|---|
| 1. Dialogue script (TDG) | `x1_text.py` | turns, emotions and two identity descriptors |
| 2. Speech (DADG, IAR) | `x1_tts.py` | two speech tracks on one timeline, with back-channels and light room reverb on the mix |
| 3. Identity | `x1_faces.py` | one portrait per speaker |
| 4. Talking face (IFBG) | `x1_video.py` | one video per speaker |
| 5. Refinement (IFBR) | `x1_refine.py` | refined videos: RFBG, optional SFBG, TCR |
| 6. Composition | `x1_compose.py` | the two speakers in one video |

`x1_gen_core.sh` runs stages 1 to 5.

## Configuration

Default settings of this release, next to those in the paper.

| Component | This release | Paper |
|---|---|---|
| Language model | DeepSeek in the pipeline script; Gemini in the package | Gemini |
| Speech emotion | rate, pitch, energy and pauses; the latent encoder in `chat/dadg/iar/encoders.py` is not called by the scripts | IAR latent |
| Sound environment | reverb on the mix | speech synthesiser condition |
| Identity | HDTF frame; identity descriptor if no HDTF folder is set | identity descriptor |
| Talking-face model | Hallo2, frozen, speech input | extends FaceTalk, speech and emotion input |
| Training | RFBG and SFBG separately | joint |
| Training data | RFBG: HDTF, NoXI; SFBG: HDTF | HDTF, REACT 2024 |
| RFBG condition | partner's visual window; audio and emotion inputs are untrained | partner's visual behaviour, audio and emotion |
| RFBG condition scales | native resolution, masked | upsampled to one resolution |
| RFBG context | previous, current and next 16-frame segments | turns k-1 to k+1 |
| RFBG sampling | from the stage 4 video, `--strength 0.5` | from noise |
| SFBG architecture | same block as RFBG | Hallo3 block |
| Refinement order | RFBG, SFBG (optional), TCR | SFBG, RFBG, TCR |
| TCR | W = 4, 16-frame segments | W = 10, 100-frame segments |

RFBG has 1,707,836 parameters and SFBG 1,375,492.

To run stage 1 with Gemini (in `x1_gen_core.sh`, pass the same options through `X1_TEXT_ARGS`):

```bash
python3 scripts/x1_text.py --prompt "..." --out x1_out \
    --provider gemini --api-key-env GEMINI_API_KEY --model gemini-3.5-flash-lite \
    --endpoint https://generativelanguage.googleapis.com/v1beta/models
```

## Options

| Option | Where | Default |
|---|---|---|
| SFBG refinement | `SFBG=1` (`x1_gen_core.sh`), `--sfbg-ckpt` (`x1_refine.py`) | off |
| SFBG strength | `--sfbg-strength`; keep below 1.0 with the released weight | 0.3 |
| Partner guidance | `--guidance` (`x1_refine.py`) | 1.0 (off) |
| bfloat16 sampling | `--bf16` (`x1_refine.py`) | off |
| Lip weight | `--lip-weight` (`x1_video.py`) | 1.5 |
| Back-channel seed | `IW_SEED` (`x1_gen_core.sh`) | fixed |
| Back-channel length | `--iw-span audio` (`x1_tts.py`) follows the audio | `fixed`, 0.5 s |
| Reference voices | `CHAT_VOICE_I`, `CHAT_VOICE_J` | Hallo2 examples |
| Emotion-matched voice | `--emo-ref-dir` with `--emo-map`, or `--emo-route` (`x1_tts.py`) | off |
| QK-normalisation | `--qk-norm` (`train_rfbg.py`); read from the checkpoint at inference | on in the released RFBG |
| Weight averaging | `--ema-decay` (`train_rfbg.py`) | 0.999 |
| Contrastive partner loss | `--contrast-weight` (`train_rfbg.py`) | 0 (off) |

## Training

RFBG (visual condition) and SFBG train on your own copies of HDTF and NoXI. Clips are
square face crops at 25 fps. Name paired clips `<session>/Expert_video/<k>.mp4` and
`<session>/Novice_video/<k>.mp4`, with the same `<k>` for both sides. Run in the `video`
environment:

```bash
python scripts/encode_hdtf_latents.py --clips <hdtf_clips> --vae <sd-vae-ft-mse> --out <hdtf_latents>
python scripts/encode_hdtf_latents.py --clips <noxi_clips> --vae <sd-vae-ft-mse> --out <noxi_latents> --preserve-tree
python scripts/train_rfbg.py --data <hdtf_latents> --out runs/rfbg --qk-norm --steps 20000
python scripts/train_rfbg.py --data <noxi_latents> --out runs/rfbg_ft --paired \
    --resume <runs/rfbg checkpoint> --resume-weights-only
python scripts/train_sfbg.py --data <hdtf_latents> --out runs/sfbg --frames 16
```

`encode_hdtf_latents.py` takes 2000 clips unless `--limit` or `--preserve-tree` is set. The
commands produce new weights, not copies of the released files.

## Evaluation

| Setting | This release | Paper |
|---|---|---|
| Evaluation set | 93 dialogues (186 sides), 10 s each | 1000 dialogues, first 10 s |

Scores depend on the evaluation set, reference set, crop and speech gate. Compare scores only
under the same settings, and report the settings with each number. Name the video files
explicitly: a folder is searched with all its subfolders.

Generate each dialogue into its own folder, with its own identity seed:

```bash
mkdir -p <logs>
bash scripts/x1_gen_core.sh "<prompt>" <eval_dir>/clip_<n> <seed> > <logs>/clip_<n>.log 2>&1
```

**FID.** Use `--face-crop` on both sides. `--files-from` takes a JSON file with
a `files` list, relative to `--clips`; leave out identity and training clips.

```bash
python3 scripts/build_fid_reference.py --clips <real_dir> --out fid_ref.npz --face-crop
python3 scripts/fid_video.py --ref fid_ref.npz --videos <eval_dir>/clip_*/video_refined_[ij].mp4 --face-crop
```

**FID, identity-matched.** The reference holds other HDTF clips of the same recordings.
`<logs>` holds the logs saved above, and `<hdtf_clips>` holds the `.mp4` files directly.

```bash
python scripts/fid_paired_gt.py manifest --eval-dir <eval_dir> \
    --logs-dir <logs> --clips-dir <hdtf_clips> --out paired_gt_manifest.json --verify
python scripts/fid_paired_gt.py build --manifest paired_gt_manifest.json --out fid_ref_heldout.npz \
    --insightface-root "$INSIGHTFACE_ROOT"
python scripts/fid_paired_gt.py score --ref fid_ref_heldout.npz --eval-dir <eval_dir> --stem video_refined
```

**FVD.** `--ref-reframe` applies the identity framing to the reference clips and takes up
to `--ref-per-video` clips (default 3) from each video.

```bash
python3 scripts/fvd_video.py --ref-videos <real_dir> --videos <eval_dir>/clip_*/video_refined_[ij].mp4 [--ref-reframe]
```

**LSE-C and LSE-D.** Needs a SyncNet checkout with the weights that its
`download_model.sh` fetches. Settings: `--crop s3fd --crop-scale 1.4 --crop-vbias 0.1429`,
`--speech-only`, `--vshift 15`. Leave sides marked `NO_SPEECH = 1` out of a speech-only mean.

```bash
python3 scripts/lse_video.py --video <clip>.mp4 --audio <track>.wav --speech-only \
    --syncnet-dir <syncnet_python checkout>
```

**CSIM.** Averaged over frames with a detected face; the skip rate is printed.

```bash
python3 scripts/csim_video.py --ref-image <clip>/identity_i.png --videos <clip>/video_refined_i.mp4 \
    --insightface-root ~/.insightface --frames-per-video 16
```

**Emotion accuracy.** `pairs.json` is a list of `{"audio": ..., "emotion": ...}` with the
intended emotion. The classifier is cached under `$CHAT_SPEECHBRAIN_DIR`; an offline run also
needs `./wav2vec2_checkpoints`.

```bash
python3 scripts/emo_acc.py --pairs pairs.json --out-json emo_acc.json
```

**MCD.** `chat/eval/mcd.py` takes cepstra aligned with a reference recording of the same
sentence. It excludes the zeroth coefficient, which it expects in column 0.

ViSQOL, LPIPS, FRCorr, FRDiv, the baselines, the ablations and the downstream task are
outside the scope of these scripts.

## Third-party components

Install each component from its own source, under its own licence.

| Component | Used by | Source |
|---|---|---|
| Hallo2 | stage 4 | https://github.com/fudan-generative-vision/hallo2 |
| Arc2Face | stage 3 | https://github.com/foivospar/Arc2Face |
| XTTS-v2 | stage 2 | https://github.com/idiap/coqui-ai-TTS (`coqui-tts`), [Coqui Public Model Licence](https://huggingface.co/coqui/XTTS-v2/blob/main/LICENSE.txt) |
| insightface | stages 3 and 6 | https://github.com/deepinsight/insightface |
| Stable Diffusion 1.5 | stage 3, via Arc2Face | https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5 (CreativeML OpenRAIL-M) |
| CLIP ViT-B/32 | stage 3 | https://github.com/openai/CLIP |
| sd-vae-ft-mse | stages 4 and 5 | https://huggingface.co/stabilityai/sd-vae-ft-mse |
| F5-TTS-Emotional-CFG | `--emo-route` | https://github.com/RaduBolbo/F5-TTS-Emotional-CFG |
| Whisper | `--emo-route` | https://github.com/openai/whisper |
| SyncNet | LSE-C, LSE-D | https://github.com/joonson/syncnet_python |
| SpeechBrain wav2vec2 IEMOCAP | emotion accuracy | https://huggingface.co/speechbrain/emotion-recognition-wav2vec2-IEMOCAP |
| pytorch-fid InceptionV3 | FID | https://github.com/mseitzer/pytorch-fid |
| cd-fvd Kinetics-I3D | FVD | https://github.com/songweige/content-debiased-fvd |

Stage 2 runs after you accept the XTTS-v2 licence and set `COQUI_TOS_AGREED=1`.

## Data

- **CHAT-AVD-50k** is being prepared for release, pending compliance and ethics review.
- **HDTF** and **NoXI** are licensed corpora, available from their own sources.
- **REACT 2024** annotations are available from the challenge organisers.
