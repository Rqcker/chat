# Pinned environments

The pipeline runs in three separate environments because their dependencies conflict:
stage 1 needs only the language-model client, stage 2 needs the speech stack, and
stages 3 to 6 need the video stack. Do not merge them into one environment.

Every version was read from a working installation, except where a comment says otherwise. They are tested versions, not a
minimum-supported range.

| file | env | stages | Python |
|---|---|---|---|
| `chat.txt` | `chat` | 1 (`x1_text.py`) | 3.11.15 |
| `tts.txt` | `tts` | 2 (`x1_tts.py`) | 3.11.15 |
| `video.txt` | `video` | 3-6 (`x1_faces`, `x1_video`, `x1_refine`, `x1_compose`) and every metric script under `scripts/` | 3.10.20 |

```bash
conda create -n chat  python=3.11.15 && conda activate chat  && pip install -r requirements/chat.txt
conda create -n tts   python=3.11.15 && conda activate tts   && pip install -r requirements/tts.txt
conda create -n video python=3.10.20 && conda activate video && pip install -r requirements/video.txt
```

`pytest` is not in any of the three files. The unit tests need no network
and no GPU, so install it separately when you want to run them.

## PyTorch and third-party code

`torch` is listed as the `+cu128` build actually used. Install the wheel that matches
your CUDA version from https://pytorch.org rather than taking the pin literally, then
install the rest of the file.

The third-party checkouts (Hallo2, Arc2Face, SyncNet, and optionally
F5-TTS-Emotional-CFG) are not pip dependencies. Clone them from the repositories listed in
[`DOCS.md`](../DOCS.md#third-party-components) and download their weights as each one
describes; each carries its own licence. `video.txt` holds the Python
packages that Hallo2, Arc2Face and SyncNet import here. Hallo2 also imports
`xformers`, which inference does not use. Remove the two import lines from the checkout
(`CHAT_HALLO2` is its path):

```bash
sed -i '/^import xformers/d' "$CHAT_HALLO2/hallo/models/motion_module.py"
```

The XTTS-v2 weights are downloaded by `coqui-tts` after you accept their licence.

## Tested hardware

NVIDIA GPUs with 16 GB of memory, CUDA 12.8.

The seed argument to `x1_gen_core.sh` fixes identity sampling only. Hallo2 (stage 4) sets
its own fixed seed. The language model, XTTS-v2 and stage 5 are not seeded by the script,
so two runs of the same prompt differ; `x1_refine.py --seed` fixes stage 5. Diffusion
sampling is not bit-exact across GPU models.
