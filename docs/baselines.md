# Pruning baselines

FastV, DivPrune, SpecPrune-VLA, and VLA-ADP are available through the
OFT and OpenPI adapters. K64 and K128 are total visual positions across
both cameras. SpecPrune-VLA may prune further in later blocks. ADP's
native motion controller also runs dense queries. The evaluation logs
include the actual visual counts.

## OpenVLA-OFT

Use the [OFT environment](reproducibility.md#installation), including the
pinned OFT runtime. For FastV, DivPrune or SpecPrune-VLA, clone the indicated
author source outside this repository. The staging command extracts the
required files at the pinned revisions and verifies their hashes.

| Method flag | Author source |
| --- | --- |
| `fastv` | [FastV](https://github.com/pkunlp-icler/FastV) |
| `divprune` | [DivPrune](https://github.com/vbdi/divprune) |
| `specprune` | [SpecPrune-VLA](https://github.com/alexwhz-sjtu/SpecPrune-VLA) |
| `adp` | [VLA-ADP](https://github.com/chen7086/VLA-ADP), supplied as `OFT_SRC` |

```bash
python -m closure_vla.baselines.oft.sources --method fastv \
  --checkout "$FASTV_SRC" --output "$RUNS/fastv-sources"
python -m closure_vla.baselines.oft.evaluate --method fastv --budget 64 \
  --runtime "$OFT_SRC" --libero "$LIBERO_SRC" --checkpoint "$OFT_CHECKPOINT" \
  --author-sources "$RUNS/fastv-sources" --suite libero_spatial \
  --smoke --output "$RUNS/oft-fastv-k64-smoke"
```

For `specprune`, install `scikit-image==0.22.0` in the OFT environment.
The port uses the corrected score-update schedule and caps the initial
post-block-0 support at the requested budget. For `adp`, omit
`--author-sources`. The native OFT loop owns the gate updates.

## OpenPI

Use the [OpenPI environment](openpi.md#setup). Each method runs the native
action expert with the pruned prefix cache. Use the appropriate `pi0` or
`pi05` base checkpoint. Point `--canonical` to the output of the paired
CLOSURE or Dense runner to share the first input, simulator state, and
denoising noise.

```bash
python -m closure_vla.baselines.openpi.evaluate \
  --backbone pi0 --base-checkpoint "$PI_CHECKPOINT" --libero "$LIBERO_SRC" \
  --method fastv --budget 64 --suite libero_spatial \
  --canonical "$RUNS/pi0-spatial-smoke" --smoke --output "$RUNS/pi0-fastv-k64-smoke"
```

Pass `--adp-source "$OFT_SRC"` for `adp`. This supplies the motion
controller from the pinned author checkout. For the full suite, first
generate the full canonical set and omit `--smoke` from the baseline
command.
