# CHAT: implementation notes

Implementation notes for the CHAT reference implementation (ECCV 2026). The
default configuration follows the paper's method; the table below records where
the implementation differs from the paper's description, and
everything beyond the paper is off unless you switch it on.

[`CHANGELOG.md`](CHANGELOG.md) records what each version changes.

**Contents**

- [Implementation against the paper](#implementation-against-the-paper)
- [Beyond the paper](#beyond-the-paper)
- [Evaluation](#evaluation)
- [Third-party components](#third-party-components)
- [Not shipped](#not-shipped)

---

## Implementation against the paper

| Paper | This repository | Default |
|---|---|---|
| Talking-face model TF extends FaceTalk | Hallo2, used frozen | on |
| SFBG and RFBG pre-trained on HDTF and REACT 2024 | SFBG on HDTF; RFBG on HDTF cold start, then a NoXI dyadic fine-tune | on |
| TF, SFBG and RFBG jointly optimised end to end | trained separately; no joint stage | on |
| RFBG conditions on the partner's audio and emotion | audio and emotion inputs implemented; the released weight conditions on the partner's visual window | visual window |
| IAR latent `z = TFM-C + TFM-E` conditions the synthesiser | implemented and unit-tested; not called by the default pipeline | available |
| Speech features concatenated with emotion and injected into TF | not applicable: Hallo2 takes speech only | none |
| ID-txt converted to a synthetic face image | implemented (`x1_faces.py --script`); the default path uses an HDTF frame | available |
| IFBR order SFBG → RFBG → TCR | RFBG → SFBG → TCR | SFBG off by default |
| TCR with W = 10 over 100-frame segments | W = 4 over 16-frame segments | on |
| RFBG conditions on the partner from turn k-1 to k+1 | the partner's previous, current and next 16-frame segments | on |
| RFBG samples from noise | starts from the backbone's segment at `--strength 0.5`, the second half of the schedule; `--strength 1` samples from noise | on |
| Emotion conditions the synthesised speech | its rate, pitch and energy controls are applied to XTTS-v2; the category itself is used only with `--emo-route` | on |
| Back-channels drawn at random | drawn from a fixed seed; set `IW_SEED` per dialogue to vary them | fixed seed |
| LLMs in TDG and DADG are Gemini | package default is Gemini; the pipeline script defaults to DeepSeek | on |
| Multi-scale conditions upsampled before injection | native-resolution tokens with a key-padding mask | on |
| Audio and emotion injected at the first denoising step | injected at every step, following the paper's equation | on |

Notes on three of these:

- **Training.** `train_rfbg.py` and `train_sfbg.py` train their modules
  separately. TF is a frozen third-party checkpoint.
- **RFBG conditioning.** `RFBGDenoiser` includes `audio_proj`, `emo_proj` and a
  per-block `aux_attn` for the partner's audio and emotion. The released weight
  conditions on the partner's visual window.
- **Identity.** The default path takes the identity frame from HDTF. For the
  paper's descriptor path, run `x1_faces.py --script script.json --out <dir>` with
  no `--hdtf-dir`; it generates six candidates per speaker and keeps the one with the
  highest suitability score. With `--hdtf-dir` set, `--generate` drives Arc2Face
  from the embedding of a real frame.

Training scale: RFBG holds 1,707,836 trainable parameters and SFBG 1,375,492.

To use the paper's language model, both the provider and the endpoint must be set:

```bash
python3 scripts/x1_text.py --prompt "..." --out x1_out \
    --provider gemini --api-key-env GEMINI_API_KEY --model gemini-2.5-flash \
    --endpoint https://generativelanguage.googleapis.com/v1beta/models
```

## Beyond the paper

| Addition | Flag | Default |
|---|---|---|
| QK-normalisation in the conditioning cross-attention | `qk_norm` | `False` in code, **`True` in the released RFBG weight** |
| Raised lip weight in the talking-face backbone | `--lip-weight` | **on**, 1.5 (Hallo2's own default is 1.0) |
| Weight EMA | `--ema-decay` | **on**, 0.999 |
| Classifier-free guidance on the partner condition | `--guidance` | 1.0, off |
| Contrastive partner objective | `--contrast-weight` | 0, off |
| SFBG at inference | `--sfbg-ckpt` | off |
| SFBG architecture: RFBG's block in place of Hallo3's | not a flag | always |
| Emotion-matched reference cloning | `--emo-ref-dir` | `None`, off |
| Per-class text-to-speech routing | `--emo-route` | off |
| Back-channel spans its own audio instead of 0.5 s | `--iw-span audio` (`x1_tts.py`) | `fixed`, off |
| bfloat16 autocast for RFBG sampling | `--bf16` (`x1_refine.py`) | off |
| Lip-sync post-processing (LatentSync-1.6) | external; no runner ships here | not applied |

Two of these need care:

- The released RFBG checkpoint stores `qk_norm=True` and the loader reads the
  configuration from the file, so the default pipeline with the released weight
  runs with QK-normalisation on. The code default of `False` applies to a model
  built from scratch.
- `--sfbg-strength` defaults to 0.3. Keep it below 1.0 with the released SFBG
  checkpoint, which is run anchored on the RFBG output.

## Evaluation

FID, FVD and lip-sync scores depend on the reference set, the crop and the speech
rule. Report each number together with its settings.

The evaluation set is 93 dyadic clips, 186 sides, generated by
`scripts/x1_gen_core.sh` with a different identity seed per clip, each truncated
to ten seconds (`CLIP_SECS=10`). `video_refined_{i,j}.mp4` is the default subject;
`video_{i,j}.mp4` is the backbone-only stem.

Identity frames are selected for animation: `x1_faces.py` samples up to 30 HDTF
clips per dyad and keeps the first two whose middle frame scores above 0.8 on
detection confidence, frontal pose and a closed mouth (`anim_score`). The FID
reference built by `build_fid_reference.py` shuffles the clips and takes the first
`--n-clips`; pass `--files-from` to build it over a chosen clip list instead.

Other protocol details. CSIM is averaged over frames with a detected face; the
scripts print the skip rate and warn above 5%. `fid_video.py --face-crop` skips a
clip when no face is found in its first frame and lists the skipped clips.
`fvd_video.py --ref-reframe` takes up to three reference clips per video, set with
`--ref-per-video`.

Speech is cloned from one reference clip per side of the dyad. `CHAT_VOICE_I` and
`CHAT_VOICE_J` set your own references.

Name the video files in the commands below. A folder is searched with all its subfolders, so
intermediate videos would enter the score.

**FID**, general reference. `--face-crop` must match on both sides. The script samples from all
clips in the folder; use `--files-from` to leave out identity and training clips.

```bash
python3 scripts/build_fid_reference.py --clips <real_dir> --out fid_ref.npz --face-crop
python3 scripts/fid_video.py --ref fid_ref.npz --videos <eval_dir>/clip_*/video_refined_[ij].mp4 --face-crop
```

**FID**, identity-matched reference. Compare the result with real video scored
under the same protocol. Needs HDTF. `<clips>` is the folder that holds the HDTF `.mp4` files
themselves, and `<logs>` holds the saved output of `x1_gen_core.sh`, one `.log` file per clip.

```bash
python scripts/fid_paired_gt.py manifest --eval-dir <eval_dir> \
    --logs-dir <logs> --clips-dir <clips> --out paired_gt_manifest.json --verify \
    --insightface-root "$INSIGHTFACE_ROOT"
python scripts/fid_paired_gt.py build --manifest paired_gt_manifest.json --out fid_ref_heldout.npz   # other clips of the same recordings
python scripts/fid_paired_gt.py score --ref fid_ref_heldout.npz --eval-dir <eval_dir> --stem video_refined
```

**FVD.** `--ref-reframe` applies the identity-framing transform to the reference
clips so both sides share a framing distribution.

```bash
python3 scripts/fvd_video.py --ref-videos <real_dir> --videos <eval_dir>/clip_*/video_refined_[ij].mp4 [--ref-reframe]
```

**LSE-C and LSE-D.** Needs a SyncNet checkout holding `syncnet_v2.model`, via
`--syncnet-dir` or `$CHAT_SYNCNET_DIR`.

```bash
python3 scripts/lse_video.py --video <clip>.mp4 --audio <track>.wav --speech-only \
    --syncnet-dir <syncnet_python checkout>
```

A side without a stretch of speech of at least 1.2 s is scored as a whole and marked
`NO_SPEECH = 1`. Leave such sides out of a speech-only mean.

Three settings decide the number: the crop (`--crop s3fd --crop-scale 1.4
--crop-vbias 0.1429`, the geometry of the implementation the paper cites), speech
gating (`--speech-only`, an RMS gate at `thresh_frac=0.15` of the 95th-percentile
RMS), and the offset search (`--vshift 15`). `scripts/x1_refine.py` reuses
`lse_video.speech_segments`, so the SFBG split and the lip-sync figures share one
definition of speech.

**CSIM.**

```bash
python3 scripts/csim_video.py --ref-image <clip>/identity_i.png --videos <clip>/video_refined_i.mp4 \
    --insightface-root ~/.insightface --frames-per-video 16
```

**Emotion accuracy.** `pairs.json` is a list of `{"audio": ..., "emotion": ...}`
where the emotion is the intended category from the audio-refinement stage, so the
metric scores the pipeline rather than agreement between two classifiers.

```bash
python3 scripts/emo_acc.py --pairs pairs.json --out-json emo_acc.json
```

The classifier caches under `$CHAT_SPEECHBRAIN_DIR` (default
`~/.cache/speechbrain_emo`). Its `hyperparams.yaml` sets a relative `save_path`, so
`HF_HOME` is ignored for the underlying wav2vec2 config and an offline run needs
`./wav2vec2_checkpoints` in the working directory.

**MCD.** `chat/eval/mcd.py` implements the distortion; alignment and cepstral
extraction are the caller's. Exclude the zeroth coefficient,
following Kominek et al., so a plain loudness difference does not move it.

**Not included.** The baselines, the ablations, the downstream task and LPIPS have no
script here. ViSQOL and MCD need a reference recording of the same sentence. FRCorr and FRDiv use REACT 2024's
25-dimensional per-frame annotation and its speaker-neighbour matrix, distributed
by the challenge organisers under their own licence; request access from them to
run the official protocol.

## Third-party components

None is redistributed here. Install each from its own source, under its own
licence.

| Component | Used by | Source |
|---|---|---|
| Hallo2 | stage 4 | https://github.com/fudan-generative-vision/hallo2 |
| Arc2Face | stage 3 | https://github.com/foivospar/Arc2Face |
| XTTS-v2 | stage 2 | https://github.com/coqui-ai/TTS |
| insightface | stages 3 and 6 | https://github.com/deepinsight/insightface |
| SyncNet | lip-sync evaluation | https://github.com/joonson/syncnet_python |
| F5-TTS-Emotional-CFG | stage 2, only with `--emo-route` | https://github.com/RaduBolbo/F5-TTS-Emotional-CFG |
| Stable Diffusion 1.5 | stage 3, via Arc2Face | https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5 (CreativeML OpenRAIL-M, carries use restrictions) |
| CLIP ViT-B/32 | stage 3, descriptor encoding | https://github.com/openai/CLIP |
| sd-vae-ft-mse | stages 4 and 5 | https://huggingface.co/stabilityai/sd-vae-ft-mse |
| SpeechBrain wav2vec2 IEMOCAP | emotion-accuracy evaluation | https://huggingface.co/speechbrain/emotion-recognition-wav2vec2-IEMOCAP |
| pytorch-fid InceptionV3 | FID evaluation | https://github.com/mseitzer/pytorch-fid |
| cd-fvd Kinetics-I3D | FVD evaluation | https://github.com/songweige/content-debiased-fvd |
| Whisper | `--emo-route` transcription only | https://github.com/openai/whisper |

XTTS-v2 is released under the Coqui Public Model Licence
([text](https://huggingface.co/coqui/XTTS-v2/blob/main/LICENSE.txt)). Stage 2 will
not run until you have read it and set `COQUI_TOS_AGREED=1` yourself. This
repository never sets it for you.

## Not shipped

- **HDTF** and **NoXI** are licensed corpora. Obtain them from their own sources;
  the training scripts document the expected layout.
- **REACT 2024** annotations come from the challenge organisers under their own
  licence.
- **CHAT-AVD-50k** is being prepared for release, pending compliance and ethics review.
- **Third-party weights** are installed from their own sources.
