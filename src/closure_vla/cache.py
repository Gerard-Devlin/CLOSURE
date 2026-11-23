"""Cache native BF16 OFT prefix and omitted-row teacher states once per example."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .model import Positions, native_attention_mask
from .selector import online_support
from .observations import SUITES, capture_dense, fingerprint
from .policy import Policy


@torch.inference_mode()
def cache_case(policy, row, *, teacher):
    core = policy.core
    state = {}
    narrow = []
    # The first input of Block 1 IS the output of Block 0. Copy just the
    # omitted rows on subsequent blocks, keeping native BF16 without rounding.
    def hook(i):
        def capture(_, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            if i == 1:
                pos = torch.arange(h.shape[1], device=h.device)
                ids = Positions.fixed(len(pos), online_support(core.layers[1], h, pos, 64).tolist(), h.device)
                state.update(prefix=h.detach().clone(), ids=ids)
            if teacher:
                narrow.append(h.index_select(1, state["ids"].narrow)[0])
        return capture

    from contextlib import ExitStack
    with ExitStack() as stack:
        for i in (range(1, len(core.layers)) if teacher else (1,)):
            stack.callback(core.layers[i].register_forward_pre_hook(hook(i), with_kwargs=True).remove)
        emb, am, action = capture_dense(policy.rt, policy.cfg, policy.model, policy.head,
                                       policy.proprio, policy.noise, policy.processor, row)
    prefix, ids = state["prefix"], state["ids"]
    mask = native_attention_mask(core, emb, am, ids.native)
    if len(narrow) != (len(core.layers) - 1 if teacher else 0):
        raise RuntimeError("unexpected traversal count in teacher capture")
    return (dict(prefix=prefix[0].cpu(), wide=ids.wide.cpu(), omitted=ids.narrow.cpu(),
                 # Same last-row visibility as the pinned native decoder.
                 last_mask=None if mask is None else mask[0, 0, -1].contiguous().cpu(),
                 target=torch.stack(narrow).cpu() if teacher else None,
                 action=torch.from_numpy(np.asarray(action, dtype=np.float32))),
            dict(sequence=len(ids.native), prefix_sha256=fingerprint(prefix),
                 action_sha256=hashlib.sha256(action.tobytes()).hexdigest()))


def run(a):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(.40)
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "samples").mkdir()
    m = json.loads(a.manifest.read_text())
    if m["suite"] != a.suite:
        raise ValueError("cache suite mismatch")
    rows = [(p, e, r) for p, group in m["partitions"].items()
            for e in group if e["episode_index"] % a.shards == a.shard
            for r in e["observations"]]
    if a.smoke:
        rows = [x for x in rows if x[0] == "train"][:8] + [x for x in rows if x[0] == "dev"][:2]
    started = time.monotonic()
    policy = Policy(a)
    size = 0
    with (a.output / "samples.jsonl").open("x") as records:
        for i, (split, episode, row) in enumerate(rows, 1):
            value, audit = cache_case(policy, row, teacher=split == "train")
            dest = a.output / "samples" / (Path(row["frame"]).stem + ".pt")
            with dest.open("xb") as f:
                torch.save(value, f)
            size += dest.stat().st_size
            records.write(json.dumps(dict(audit, split=split, episode=episode["id"], step=row["step"],
                language=episode["language"], teacher_path=str(dest), observation_path=row["frame"],
                bytes=dest.stat().st_size, input_sha256=row["input_sha256"]), allow_nan=False) + "\n")
            records.flush()
            if i % 32 == 0 or a.smoke or i == len(rows):
                print("CACHED", a.suite, a.shard, i, len(rows), "seconds", round(time.monotonic()-started, 2), flush=True)
    report = dict(suite=a.suite, shard=a.shard, shards=a.shards, samples=len(rows), bytes=size,
                  manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(), smoke=a.smoke,
                  seconds=time.monotonic()-started, peak_gib=torch.cuda.max_memory_allocated()/2**30)
    with (a.output / "report.json").open("x") as f:
        json.dump(report, f, indent=2)
    (a.output / "COMPLETE").touch(exist_ok=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "libero", "checkpoint", "output", "manifest"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--suite", required=True, choices=SUITES)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=2)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    for name, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, name, value.resolve())
    if not 0 <= a.shard < a.shards:
        p.error("invalid shard")
    run(a)

