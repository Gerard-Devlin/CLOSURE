# Reproducibility

## Installation

Use Linux x86_64, Python 3.10, a supported NVIDIA driver for CUDA 12.1 and
an EGL-enabled LIBERO host. Building FlashAttention from source also requires
a CUDA toolkit and a C++ compiler. From the project root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
export PIP_CONSTRAINT="$(pwd)/constraints-linux-cu121.txt"
python -m pip install setuptools==80.10.2 wheel==0.48.0
python -m pip install --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0
```

Choose a writable directory outside the repository for dependencies and runs:

```bash
export REPRO_ROOT="$(realpath "$HOME")/closure-repro"
export RUNS="$REPRO_ROOT/runs"
export OFT_SRC="$REPRO_ROOT/VLA-ADP"
export LIBERO_SRC="$REPRO_ROOT/LIBERO"
mkdir -p "$RUNS"
git clone https://github.com/chen7086/VLA-ADP.git "$OFT_SRC"
git -C "$OFT_SRC" checkout --detach d7094b09a4996847772c1fa975f09d863e1b759a
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_SRC"
git -C "$LIBERO_SRC" checkout --detach 8f1084e3132a39270c3a13ebe37270a43ece2a01
python -m pip install --no-deps \
  'transformers @ git+https://github.com/moojink/transformers-openvla-oft.git@bc339d9ad707454c0c115970db43c260067c61ab' \
  'dlimp @ git+https://github.com/moojink/dlimp_openvla.git@040105d256bd28866cc6620621a3d5f7b6b91b46'
python -m pip install -r requirements.lock.txt
python -m pip install --no-build-isolation flash-attn==2.5.5
python -m pip install --no-deps .
```

Use the fork of Transformers. The PyPI package with the same version does not
have the same attention code. Supply the LIBERO BDDL files, init states and
simulation assets from the pinned LIBERO release. The command below checks
the imports and OFT source hashes; when given an OFT checkpoint it also
streams its parameter files through SHA-256.

```bash
python -m closure_vla.check --runtime "$OFT_SRC" --libero "$LIBERO_SRC" \
  --suite libero_spatial --checkpoint "$OFT_CHECKPOINT" --output "$RUNS/runtime-check"
```

## Checkpoints

Use the [checkpoint lock](../src/closure_vla/checkpoints.lock.json) to get
the OFT Hugging Face repository and revision for the chosen suite. Download
the snapshot to an external folder and point `OFT_CHECKPOINT` to it. Use
the OFT weights, tokenizer, stats, action head and proprio projector from
that same snapshot. The runner creates a private metadata view and reuses
the original tensor files.

CLOSURE K64 checkpoints for all four OFT suites are in the public
[Hugging Face release](https://huggingface.co/GerardDevlin/CLOSURE-weights/tree/34f9f8c6002fc82f6e55814ce60d8c4665d38e02/oft/k64).
Each suite contains `static_coefficients.pt`, `residual_updates.pt`, and
`report.json`. Set `WEIGHTS` to an absolute directory outside the checkout.
Download the chosen suite and generate its local deployment manifest.

```bash
SUITE=libero_spatial
hf download GerardDevlin/CLOSURE-weights \
  --revision 34f9f8c6002fc82f6e55814ce60d8c4665d38e02 \
  --include "oft/k64/$SUITE/*" --local-dir "$WEIGHTS"
export CLOSURE_WEIGHTS="$RUNS/oft-$SUITE-weights.json"
python -m closure_vla.export_weights \
  --report "$WEIGHTS/oft/k64/$SUITE/report.json" --output "$CLOSURE_WEIGHTS"
```

The manifest contains the suite, paths and SHA-256 of all three files. Each
suite uses its own official OFT base checkpoint and CLOSURE weights. Use the
[training guide](training.md#export-weights) to export a locally trained checkpoint.

## Evaluation and latency

Use `libero_spatial`, `libero_object`, `libero_goal` or `libero_10` and its
corresponding checkpoints. Set `CUDA_DEVICE_ORDER=PCI_BUS_ID`,
`CUDA_VISIBLE_DEVICES` and `MUJOCO_EGL_DEVICE_ID` for the physical device.
The normal evaluation uses seed 7, native resets and initial states,
10 settling steps, dual images, proprio, BF16, center crop and the original
action horizon. The default is 10 tasks × 50 states. For a paired subset,
pass `--plan` with JSON fields `suite`, `seed` and ordered
`episodes: [{"task": 0, "state": 0}, ...]`. Add `--record-inputs` to keep the
actual observations for that comparison. Dense is `--method dense`.

Use `python -m closure_vla.benchmark --help` to replay fixed observations
and measure CLOSURE latency on an otherwise idle GPU. The benchmark checks
that accelerated and eager CLOSURE produce the same selected positions,
action hidden states and processed actions. It warms up each inference
path before timing the decoder and the full policy query separately. The
full query includes image preprocessing and action postprocessing.

All requested outputs go to a new directory. Keep outputs, weights,
datasets and caches outside the repository.
