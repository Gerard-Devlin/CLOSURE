# Train CLOSURE

CLOSURE uses one frozen OFT policy and one set of rank-128 states and
updates per suite. The training recipe uses the official
[modified LIBERO RLDS demonstrations](https://huggingface.co/datasets/moojink/modified_libero_rlds).
It makes an episode-disjoint development split per task, samples three
observations per demonstration, and caches the native BF16 teacher states.
The cache can require hundreds of GiB across the four suites.

Run the commands from the installed Python environment. Paths must be
absolute, and new output folders must not already exist.

```bash
export SUITE=libero_spatial
export RLDS="$REPRO_ROOT/modified_libero_rlds"
export RUNS="$REPRO_ROOT/runs"
COMMON=(--suite "$SUITE" --runtime "$OFT_SRC" --libero "$LIBERO_SRC" \
  --checkpoint "$OFT_CHECKPOINT")
python -m closure_vla.prepare_data --suite "$SUITE" --dataset "$RLDS" \
  --output "$RUNS/observations-$SUITE"
MANIFEST="$RUNS/observations-$SUITE/manifest.json"
for SHARD in 0 1; do
  python -m closure_vla.cache "${COMMON[@]}" --manifest "$MANIFEST" \
    --shard "$SHARD" --shards 2 --output "$RUNS/cache-$SUITE-$SHARD"
done
```

The distributed entry point first fits the entrance and static readouts.
Two ranks then train autonomous windows of 1, 4, 8 and 30 layers. The
final stage also supervises the eight-step action output. Only the narrow
updates are trained with gradients. Choose two idle physical GPUs on one
Linux host, shown below as `GPU_A` and `GPU_B`. Use a free master port.

```bash
export MASTER_ADDR=127.0.0.1 MASTER_PORT=29671 WORLD_SIZE=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID NCCL_IB_DISABLE=1
TRAIN=(--manifest "$MANIFEST" --cache "$RUNS/cache-$SUITE-0" "$RUNS/cache-$SUITE-1" \
  --batch 8 --epochs 16 --output "$RUNS/train-$SUITE")
RANK=0 CUDA_VISIBLE_DEVICES="$GPU_A" python -m closure_vla.train "${COMMON[@]}" "${TRAIN[@]}" &
RANK0=$!
RANK=1 CUDA_VISIBLE_DEVICES="$GPU_B" python -m closure_vla.train "${COMMON[@]}" "${TRAIN[@]}" &
RANK1=$!
wait "$RANK0"
wait "$RANK1"
```

For a minimal check of the same training entry point against prepared
caches, use a new output directory, add `--smoke` and set `--batch 2
--epochs 1`. The smoke runs all five stages on a small subset. Each rank
writes a `COMPLETE` marker on success; the development-selected deployment
checkpoint is written by rank 0.

## Export weights

After a full run finishes:

```bash
python -m closure_vla.export_weights \
  --report "$RUNS/train-$SUITE/report.json" --output "$RUNS/$SUITE-weights.json"
export CLOSURE_WEIGHTS="$RUNS/$SUITE-weights.json"
```

Keep the report and both tensor files together. The manifest checks their
hashes on load and can be regenerated after moving the files. No teacher
cache is required when evaluating the resulting policy.
