# Released weights

Weights for Interactive Facial Behaviour Refinement (stage 5), trained for this release
separately from the paper's models. RFBG is required; SFBG is optional.

| | RFBG | SFBG |
|---|---|---|
| File | `rfbg_qknorm_ft_030500.pt` | `sfbg_pre_020000.pt` |
| Training | HDTF, then paired fine-tuning on NoXI | HDTF, 20,000 steps |
| Condition | partner's visual window; audio and emotion inputs are untrained | neighbouring segments |
| Parameters | 1,707,836 | 1,375,492 |
| Denoising steps | T = 50; the last 25 run at the default strength 0.5 | T = 50; default strength 0.3, keep below 1.0 |
| Weights | raw and EMA (`--weights auto` takes EMA) | raw |
| Size | 13,801,971 bytes | 5,542,293 bytes |

SHA-256, to check with `shasum -a 256 checkpoints/*.pt`:

```
0d328cc8252abf47150530ae5d96636c3eacc97fb0469eb871803585948e4420  checkpoints/rfbg_qknorm_ft_030500.pt
902da86367e652e4eb8ea0325ddb2ac30f66d0cc24dd2e58f505b03ff39261ac  checkpoints/sfbg_pre_020000.pt
```

## Use

`scripts/x1_gen_core.sh` loads RFBG from this directory, and SFBG with `SFBG=1`. Set
`RFBG_CKPT` and `SFBG_CKPT` to use other files. Each file stores its own architecture.

```python
import sys; sys.path.insert(0, "scripts")
from x1_refine import load_rfbg, load_sfbg

rfbg = load_rfbg("checkpoints/rfbg_qknorm_ft_030500.pt", "cuda")
sfbg = load_sfbg("checkpoints/sfbg_pre_020000.pt", "cuda")
```

`--resume` in the training scripts starts from these weights with a new optimiser.

## Licence

Non-commercial research use only; see [`LICENSE`](LICENSE).
