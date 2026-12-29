<p align="center">
  <img src="assets/logo.png" width="108">
</p>

<h1 align="center">CHAT: Conversational Human Audio-visual Talking Dialogue Generation</h1>

<div align="center">
Junhao Song<sup>1</sup> &emsp;
Lluis Guasch<sup>1</sup> &emsp;
Xilin He<sup>2</sup> &emsp;
Zhongyu Yang<sup>3</sup> &emsp;
Yingfang Yuan<sup>4</sup> &emsp;
Weicheng Xie<sup>5</sup>
</div>
<div align="center">
Linlin Shen<sup>5</sup> &emsp;
Haijun Lin<sup>6</sup> &emsp;
Shizhe Liu<sup>7</sup> &emsp;
Wei Pang<sup>3</sup> &emsp;
Siyang Song<sup>8,&dagger;</sup>
</div>

<br>

<div align="center">
<sup>1</sup>Imperial College London &emsp;
<sup>2</sup>Mohamed bin Zayed University of Artificial Intelligence &emsp;
<sup>3</sup>Heriot-Watt University
</div>
<div align="center">
<sup>4</sup>Northumbria University &emsp;
<sup>5</sup>Shenzhen University &emsp;
<sup>6</sup>Hunan Normal University &emsp;
<sup>7</sup>University of Oxford &emsp;
<sup>8</sup>University of Exeter
</div>

<br>

<div align="center">

[![Springer](https://img.shields.io/badge/Springer-ECCV%202026-0b1a42.svg)](https://link.springer.com/chapter/10.1007/978-3-032-37252-9_33)
[![arXiv](https://img.shields.io/badge/arXiv-2607.02799-b31b1b.svg)](https://arxiv.org/abs/2607.02799)
[![Project Page](https://img.shields.io/badge/Project-Page-1a73e8.svg)](https://junhaosong.com/chat/)
[![Video](https://img.shields.io/badge/YouTube-Video-ff0000.svg)](https://youtu.be/9C436tP0OEA)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Version](https://img.shields.io/badge/release-v1.1.3-0b1a42.svg)](https://github.com/Rqcker/chat/releases/tag/v1.1.3)

</div>

<p align="center">
  <a href="https://youtu.be/9C436tP0OEA"><img src="assets/video.jpg" width="100%" alt="Watch the CHAT film on YouTube (3:47)"></a>
  <br>
  <sub>The paper in under four minutes, narrated with a synthetic voice. The cover faces come from the public CHAT code with HDTF identities.</sub>
</p>

<p align="center">
  <a href="https://junhaosong.com/chat/#results"><img src="assets/samples.jpg" width="100%" alt="Four generated dialogue pairs from CHAT-AVD"></a>
  <br>
  <sub>Preview samples from CHAT-AVD, each generated from one text prompt. Watch them with sound on the <a href="https://junhaosong.com/chat/#results">project page</a>.</sub>
</p>

## Introduction

Collecting dyadic interactive audio-visual dialogue (DIAD) data is slow, expensive
and ethically sensitive, which is why public corpora stay small and
demographically narrow. **CHAT** generates it instead: from one textual prompt it
produces paired, mutually responsive speech-face dialogue clips for two speakers,
where the listener reacts to the speaker inside the same clip.

This is the reference implementation of CHAT. [`DOCS.md`](DOCS.md) covers configuration
(next to the paper's settings), training and evaluation; [`CHANGELOG.md`](CHANGELOG.md) lists what each version changes.

## Framework

<p align="center">
  <img src="assets/framework.png" width="100%">
</p>

Three modules run in sequence. **TDG** turns one prompt into `N` dialogue scripts
of 5–10 turns plus a textual identity descriptor per speaker. **DADG** synthesises
the two speech tracks and lays them on one shared timeline, with **IAR** adding
per-sentence emotion, prosody and interactive back-channels. **IFBG** renders both
faces, and **IFBR** refines them: RFBG conditions each speaker's window on the
partner's, SFBG fills silent segments, and TCR blends segment boundaries. In this
release SFBG is optional (`SFBG=1`).

## Installation

Three environments, because their dependencies conflict. The pinned versions are
the ones this code was tested with.

```bash
conda create -n chat  python=3.11.15 && conda activate chat  && pip install -r requirements/chat.txt
conda create -n tts   python=3.11.15 && conda activate tts   && pip install -r requirements/tts.txt
conda create -n video python=3.10.20 && conda activate video && pip install -r requirements/video.txt
```

Install a `torch` wheel matching your CUDA version rather than taking the pin
literally. `ffmpeg` must be on the path. Third-party checkouts (Hallo2, Arc2Face) are not pip
dependencies; see [`DOCS.md`](DOCS.md#third-party-components) and, for one change to Hallo2,
[`requirements/README.md`](requirements/README.md#pytorch-and-third-party-code).

## Quick start

```bash
export CHAT_ASSETS=/path/to/third-party-checkouts-and-data
export CHAT_HALLO2=/path/to/hallo2
export INSIGHTFACE_ROOT=$HOME/.insightface   # holds the antelopev2 model, stages 3 and 6
export CHAT_CONDA_SH=$HOME/miniconda3/etc/profile.d/conda.sh
export COQUI_TOS_AGREED=1        # only after reading the XTTS-v2 licence
export DEEPSEEK_API_KEY=...      # stage 1 language model; see DOCS.md for Gemini
export CHAT_HDTF_DIR=/path/to/hdtf/clips_extracted
bash scripts/x1_gen_core.sh "Two friends catching up over coffee." out_dir 0
```

`x1_gen_core.sh` runs stages 1 to 5 and cuts each track to `CLIP_SECS` seconds (default 10).
Stage 6 joins the two sides, in the `video` environment:

```bash
python scripts/x1_compose.py --out out_dir --insightface-root "$INSIGHTFACE_ROOT"
```

- **Voices.** Set `CHAT_VOICE_I` and `CHAT_VOICE_J` to one reference clip per speaker. The
  defaults are two example clips from the Hallo2 checkout.
- **Faces.** With `CHAT_HDTF_DIR`, portraits are HDTF frames. To generate them from the
  identity descriptors, as in the paper, leave it unset, keep no `hdtf/clips_extracted` folder
  under `CHAT_ASSETS`, and set `ARC2FACE_REPO` and `SD15_PATH` (default: `arc2face_repo` and
  `sd15` under `CHAT_ASSETS`). Arc2Face needs its own `arcface.onnx` in place of `glintr100.onnx`:
  prepare its `models/antelopev2` folder as its README says, and set `INSIGHTFACE_ROOT` to that
  checkout for `x1_gen_core.sh` only; stage 6 needs `glintr100.onnx`.
- **Face model.** The `.onnx` files of `antelopev2` belong directly in
  `$INSIGHTFACE_ROOT/models/antelopev2/`. The download may unpack into a second `antelopev2`
  folder inside it; move the files up.

## Released weights

| File | What it is |
|---|---|
| `checkpoints/rfbg_qknorm_ft_030500.pt` | RFBG, trained on HDTF and fine-tuned on NoXI pairs |
| `checkpoints/sfbg_pre_020000.pt` | SFBG, trained on HDTF |

Both refine the output of Hallo2, which is installed separately. They were trained for this
release, separately from the paper's models; see
[`checkpoints/README.md`](checkpoints/README.md).

## Responsible use

CHAT is intended to reduce reliance on real dyadic recordings.

**Do not generate speech or facial behaviour attributed to a real person without
that person's consent, and do not present output as a genuine recording.**

HDTF contains real, identifiable people. It is licensed and not redistributed here; the faces
on the film cover were generated from HDTF identities.

CHAT-AVD-50k is being prepared for release, pending compliance and ethics review.

## Licence

The code in this repository is MIT (see [`LICENSE`](LICENSE)).

The two files under `checkpoints/` are **not** covered by that grant. They are
released for non-commercial research use only under
[`checkpoints/LICENSE`](checkpoints/LICENSE), and are derived from HDTF and NoXI,
whose own terms bind any use of them. Third-party components are installed
from their own sources under their own licences and are not redistributed here;
Stable Diffusion 1.5 carries CreativeML OpenRAIL-M use restrictions, and XTTS-v2
carries the Coqui Public Model Licence, which you must read and accept yourself.

## Citation

```bibtex
@inproceedings{song2026chat,
  title     = {Conversational Human Audio-visual Talking Dialogue Generation},
  author    = {Song, Junhao and Guasch, Lluis and He, Xilin and Yang, Zhongyu and
               Yuan, Yingfang and Xie, Weicheng and Shen, Linlin and Lin, Haijun and
               Liu, Shizhe and Pang, Wei and Song, Siyang},
  booktitle = {Computer Vision -- ECCV 2026},
  year      = {2026},
  publisher = {Springer Nature Switzerland},
  address   = {Cham},
  pages     = {597--616},
  doi       = {10.1007/978-3-032-37252-9_33}
}
```
