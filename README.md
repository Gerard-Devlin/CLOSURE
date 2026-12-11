# CLOSURE-VLA

[![Project page](https://img.shields.io/badge/Project-Page-2E7D48?style=flat-square)](https://gerard-devlin.github.io/CLOSURE/)
[![arXiv:2612.05230](https://img.shields.io/badge/arXiv-2612.05230-B31B1B?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.05230)
[![Paper license: CC BY 4.0](https://img.shields.io/badge/Paper%20license-CC%20BY%204.0-405B83?style=flat-square)](https://creativecommons.org/licenses/by/4.0/)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?style=flat-square&logo=huggingface&logoColor=FFD21E)](https://huggingface.co/GerardDevlin/CLOSURE-weights)

Youwen Xu<sup>1</sup>, Yunjie Tan<sup>2,†</sup>, Rongxiang Zeng<sup>3,†</sup>, Jing Guo<sup>2</sup>, Zhijian Wu<sup>4</sup>, Zhiyu Zhang<sup>1</sup>, Zhe Wang<sup>1</sup>, Yixian Li<sup>2,*</sup>

<sup>1</sup> East China University of Science and Technology · <sup>2</sup> HHS Robotics · <sup>3</sup> RWTH Aachen University · <sup>4</sup> Westlake University  
† Co-second authors. * Corresponding author.

CLOSURE K64 keeps 64 of the 512 visual positions at full width and evolves the
remaining 448 as learned 128-channel states. The two routes share attention
at the original positions. The full-width route runs the original
feed-forward network. OpenVLA-OFT reads eight actions from the decoder.
The OpenPI action expert reads the mixed-width prefix cache for its
original ten denoising steps.

![CLOSURE-VLA architecture](docs/closure-architecture.png)

## LIBERO results

![LIBERO success across three backbones and success–latency trade-offs on π₀](docs/closure-libero-results.png)

The left panel shows LIBERO success relative to CLOSURE K64 across OpenVLA-OFT,
π₀, and π₀.₅. Red labels give raw success rates. The right panel plots average
success against median decoder-trunk latency on π₀. For CLOSURE, K counts
full-width visual positions.

## 🛠️ Installation

Use separate Linux/CUDA environments for the two runtimes.

| Backbone | Setup and evaluation |
| --- | --- |
| OpenVLA-OFT | [OFT reproducibility](docs/reproducibility.md) |
| π₀ and π₀.₅ | [OpenPI reproducibility](docs/openpi.md) |

## 📦 Checkpoints

The [Hugging Face release](https://huggingface.co/GerardDevlin/CLOSURE-weights/tree/34f9f8c6002fc82f6e55814ce60d8c4665d38e02)
organizes checkpoints by backbone, wide-token budget, and LIBERO suite.

| Backbone | Checkpoint directories |
| --- | --- |
| OpenVLA-OFT | `oft/k64/` |
| π₀ | `pi0/k32/`, `pi0/k64/`, `pi0/k128/` |
| π₀.₅ | `pi05/k64/` |

Each budget includes `libero_spatial`, `libero_object`, `libero_goal`, and
`libero_10` (Long). Set `WEIGHTS` and `RUNS` to absolute directories outside
this checkout.

```bash
hf download GerardDevlin/CLOSURE-weights \
  --revision 34f9f8c6002fc82f6e55814ce60d8c4665d38e02 \
  --include 'oft/k64/*' 'pi0/k*/*' 'pi05/k64/*' 'SHA256SUMS' \
  --local-dir "$WEIGHTS"
(cd "$WEIGHTS" && sha256sum -c SHA256SUMS)
```

For OFT, generate the local weight manifest from the downloaded report.
For example, use `libero_spatial` for the Spatial run.

```bash
mkdir -p "$RUNS"
export CLOSURE_WEIGHTS="$RUNS/oft-spatial-weights.json"
python -m closure_vla.export_weights \
  --report "$WEIGHTS/oft/k64/libero_spatial/report.json" --output "$CLOSURE_WEIGHTS"
```

For OpenPI, set `PI_CLOSURE_WEIGHTS` to the suite's `closure.pt`, for example
`$WEIGHTS/pi0/k32/libero_spatial/closure.pt`. The installation guides above
identify the frozen base weights for each backbone.

## 🚀 Quickstart

Set `OFT_SRC`, `LIBERO_SRC`, `OFT_CHECKPOINT`, `CLOSURE_WEIGHTS` and
`RUNS` to absolute paths as in [the guide](docs/reproducibility.md).
Run one Spatial episode with the default accelerated implementation:

```bash
python -m closure_vla.evaluate \
  --runtime "$OFT_SRC" --libero "$LIBERO_SRC" --checkpoint "$OFT_CHECKPOINT" \
  --suite libero_spatial --weights "$CLOSURE_WEIGHTS" \
  --smoke --output "$RUNS/spatial-smoke"
```

Use `--backend eager` for the reference implementation. Add `--shadow`
on the default backend to check the reference against every action chunk on
the same observation. To evaluate the 500 official states, omit `--smoke`.
See [evaluation and latency](docs/reproducibility.md#evaluation-and-latency)
for the four LIBERO suites and the CLOSURE latency benchmark.

For OpenPI, run a Spatial episode with the corresponding base checkpoint
and suite weights. Set `PI_CHECKPOINT` and `PI_CLOSURE_WEIGHTS` as described
in the [OpenPI guide](docs/openpi.md).

```bash
python -m closure_vla.openpi.evaluate --backbone pi0 \
  --libero "$LIBERO_SRC" --base-checkpoint "$PI_CHECKPOINT" \
  --weights "$PI_CLOSURE_WEIGHTS" --suite libero_spatial --modes closure \
  --smoke --output "$RUNS/pi0-spatial-smoke"
```

## 🧪 Training

[The OFT training guide](docs/training.md) covers RLDS preparation, teacher state
caching, fitting the rank-128 readouts, residual training, and selection of
the deployment checkpoint. The [OpenPI guide](docs/openpi.md#training)
covers demonstration preparation, rank-128 fitting, and residual training.

## 🧰 Baselines

The [baseline guide](docs/baselines.md) covers FastV, DivPrune, SpecPrune-VLA,
and VLA-ADP on both runtimes. External author sources are pinned by revision
and file hash. Evaluation logs record the realized visual-token counts.

## 📁 Code layout

- `src/closure_vla/` contains the OpenVLA-OFT implementation.
- `src/closure_vla/openpi/` contains the shared π₀ and π₀.₅ implementation.
- `src/closure_vla/baselines/` contains the pruning adapters and their entry points.
- `tests/` contains numerical tests.

Keep model weights, datasets, demonstration caches, and all run outputs
outside this checkout.

See [third-party notices](THIRD_PARTY_NOTICES.md) for upstream code,
dependencies, datasets, and checkpoints.
