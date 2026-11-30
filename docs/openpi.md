# OpenPI reproducibility

Use a separate Python 3.12 environment for π₀ and π₀.₅. The evaluated
OpenPI commit is `215abfb217dbac7d5f1273282331b9b1866c0479`.
The evaluated stack uses PyTorch 2.7.1 with CUDA 12.6, Transformers 4.53.2
with OpenPI's replacement files, JAX 0.5.3 on CPU, MuJoCo 3.3.2 and
robosuite 1.4.0. The LIBERO source, task initial states, and assets are
provided through an external checkout.

## Setup

From the repository root, set `CLOSURE_SRC` to the absolute path of this
checkout. Set `OPENPI_SRC`, `LIBERO_SRC`, `OPENPI_DATA_HOME`, and `RUNS` to
external paths. Use the LIBERO revision listed in the
[OFT guide](reproducibility.md#installation).

```bash
git clone https://github.com/Physical-Intelligence/openpi.git "$OPENPI_SRC"
git -C "$OPENPI_SRC" checkout --detach 215abfb217dbac7d5f1273282331b9b1866c0479
cd "$OPENPI_SRC"
GIT_LFS_SKIP_SMUDGE=1 uv sync --python 3.12
. .venv/bin/activate
uv pip install --python .venv/bin/python 'mujoco==3.3.2' 'robosuite==1.4.0' \
  'bddl==1.0.1' 'robomimic==0.2.0'
TRANSFORMERS_SRC="$(python -c 'import pathlib,transformers; print(pathlib.Path(transformers.__file__).parent)')"
cp -R src/openpi/models_pytorch/transformers_replace/. "$TRANSFORMERS_SRC/"
uv pip install --no-deps "$CLOSURE_SRC"
export JAX_PLATFORMS=cpu MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
mkdir -p "$RUNS"
```

The LIBERO runtime also needs its simulation dependencies and assets. See the
[pinned OpenPI LIBERO example](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero)
for the external environment requirements. Install the LIBERO Python package
only if needed for its dependencies. The runner takes its source and resources
from `--libero`.

## Checkpoints and evaluation

Use the official `pi0_libero` and `pi05_libero` policies, converted to the
native PyTorch layout if needed. The external checkpoint directory contains
`model.safetensors` and `assets/physical-intelligence/libero` with the
normalization statistics. Follow the
[pinned conversion instructions](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/README.md#converting-jax-models-to-pytorch).
The tokenizer cache can be populated by OpenPI on first use. Keep it under
`OPENPI_DATA_HOME`.

Set `PI_CHECKPOINT` to the corresponding base directory. The public
[Hugging Face release](https://huggingface.co/GerardDevlin/CLOSURE-weights/tree/1f8b0779cd435ec2922a7eb52a431261cca3cdc0)
provides K32, K64, and K128 for π₀ and K64 for π₀.₅, with four suites per
budget. The runner reads the wide-token budget from `closure.pt` and defaults
to K64 for legacy checkpoints. Set `WEIGHTS` to an absolute directory
outside the checkout.

```bash
PI_BACKBONE=pi0
PI_BUDGET=k32
SUITE=libero_spatial
hf download GerardDevlin/CLOSURE-weights \
  "$PI_BACKBONE/$PI_BUDGET/$SUITE/closure.pt" \
  --revision 1f8b0779cd435ec2922a7eb52a431261cca3cdc0 --local-dir "$WEIGHTS"
export PI_CLOSURE_WEIGHTS="$WEIGHTS/$PI_BACKBONE/$PI_BUDGET/$SUITE/closure.pt"
python -m closure_vla.openpi.evaluate \
  --backbone "$PI_BACKBONE" --base-checkpoint "$PI_CHECKPOINT" --libero "$LIBERO_SRC" \
  --weights "$PI_CLOSURE_WEIGHTS" --suite "$SUITE" \
  --modes dense closure hard hard128 --smoke --output "$RUNS/$PI_BACKBONE-$PI_BUDGET-$SUITE-smoke"
```

Set `PI_BACKBONE=pi05`, `PI_BUDGET=k64`, and the π₀.₅ base checkpoint for π₀.₅. The runner uses
50 or 10 predicted actions respectively, executes the first five, and
keeps ten Euler steps for both. The method names `hard` and `hard128`
refer to the PCA Hard K64 and K128 controls. Dense-only and hard-pruning
runs accept a base checkpoint alone.

Omit `--smoke` for the 500 official starts in a suite. Switch the suite flag
between `libero_spatial`, `libero_object`, `libero_goal`, and `libero_10`.
Partition across independent GPU processes with `--shard I --shards N`,
and use a distinct output directory per worker. `--lanes` controls the
number of parallel simulators per worker. Set `CUDA_VISIBLE_DEVICES` and
`MUJOCO_EGL_DEVICE_ID` to the desired CUDA and physical render devices.

Methods in the same invocation share the first RGB frames, proprioception,
simulator snapshot and keyed flow noise. A run writes canonical first inputs
under its output directory. Pass that directory, or its parent containing
shards, as `--canonical` in later runs to evaluate against the same inputs.

## Training

Use one disjoint training/development episode split per suite. For the
affine fit, the split JSON has a `partitions` object with `train` and
`dev` lists of episodes. Every episode has `id`, `language`, and an
`observations` list with `frame`, `step`, `episode`, and `language`.
The frame path points to an external NumPy archive with `rgb`, `wrist`,
and `state`. Use absolute input paths. To materialize the full pass from
RLDS, the split also needs `suite`, `dataset`, and each episode's
`length` and `episode_index`. The preparer checks the official split
counts.

Run the RLDS preparer in an external CPU environment with Python 3.11,
TensorFlow CPU 2.15.0 and TensorFlow Datasets 4.9.9. Install this package
with `--no-deps` in that environment.

```bash
python -m closure_vla.openpi.prepare_data "$SPLIT" "$RUNS/spatial-frames"
```

Return to the OpenPI CUDA environment for fitting and training.

```bash
python -m closure_vla.openpi.fit --backbone pi05 --base-checkpoint "$PI_CHECKPOINT" \
  --split "$SPLIT" --output "$RUNS/spatial-fit"
torchrun --standalone --nproc_per_node=4 -m closure_vla.openpi.train \
  --backbone pi05 --base-checkpoint "$PI_CHECKPOINT" \
  --data "$RUNS/spatial-frames" --initial "$RUNS/spatial-fit/closure.pt" \
  --batch 12 --output "$RUNS/spatial-trained"
```

Training takes the prepared manifest and the affine initialization,
applies the full single-pass
distillation objective, and selects the last or EMA checkpoint by
development action MAE. Pass `--wide-count 32` or `--wide-count 128` to
`fit` for those π₀ budgets. Training reads the budget from the fit checkpoint.
Set rank count, per-rank batch, and the initial
checkpoint to match the desired training run.
