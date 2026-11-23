"""Make immutable episode-disjoint CLOSURE manifests from the official OFT RLDS."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

SUITES = {"libero_spatial": 432, "libero_object": 454, "libero_goal": 428, "libero_10": 379}


def sha(value):
    return hashlib.sha256(value).hexdigest()


def main(a):
    import tensorflow as tf
    import tensorflow_datasets as tfds

    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    b = tfds.builder_from_directory(str(a.dataset / (a.suite + "_no_noops") / "1.0.0"))
    if b.info.splits["train"].num_examples != SUITES[a.suite]:
        raise ValueError("wrong official dataset version or cardinality")
    dataset = b.as_dataset(split="train", shuffle_files=False,
        read_config=tfds.ReadConfig(add_tfds_id=True),
        decoders={"steps": tfds.decode.SkipDecoding()})
    opt = tf.data.Options()
    opt.threading.private_threadpool_size = 3
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "observations").mkdir()
    episodes = []
    for episode in dataset.with_options(opt).as_numpy_iterator():
        index = len(episodes)
        identity = episode["tfds_id"].decode()
        raw = episode["steps"]
        source = episode["episode_metadata"]["file_path"].decode()
        instructions = set(raw["language_instruction"])
        if len(instructions) != 1 or not next(iter(instructions)):
            raise ValueError(f"inconsistent instruction for {identity}")
        language = next(iter(instructions)).decode()
        n = len(raw["action"])
        if n < 4 or raw["action"].shape != (n, 7) or raw["observation"]["state"].shape != (n, 8):
            raise ValueError(f"unexpected dataset shapes for {identity}")
        if not np.isfinite(raw["action"]).all() or not np.isfinite(raw["observation"]["state"]).all():
            raise ValueError(f"malformed numeric data for {identity}")
        grip = raw["action"][:, 6] > 0
        events = np.flatnonzero(grip[1:] != grip[:-1]) + 1
        mid = round(.5 * (n - 2))
        # Include the approach to one gripper transition, when available, plus
        # early and late observations. Gripper commands are not contact labels.
        if events.size:
            mid = int(events[np.argmin(np.abs(events - mid))]) - 1
        steps = sorted({round(.15 * (n - 2)), mid, round(.85 * (n - 2))})
        for j in (round(.5 * (n - 2)), 0, n - 2):
            if len(steps) == 3:
                break
            steps = sorted(set(steps) | {j})
        if len(steps) != 3:
            raise ValueError(f"could not choose three distinct observations: {identity}")
        rows = []
        for step in steps:
            o = raw["observation"]
            rgb = tf.io.decode_jpeg(o["image"][step], channels=3).numpy()
            wrist = tf.io.decode_jpeg(o["wrist_image"][step], channels=3).numpy()
            state = o["state"][step]
            if rgb.shape != (256, 256, 3) or wrist.shape != rgb.shape:
                raise ValueError("unexpected image dimensions")
            path = a.output / "observations" / f"e{index:04d}-f{step:04d}.npz"
            with path.open("xb") as f:
                np.savez(f, rgb=rgb, wrist=wrist, state=state,
                         metadata_json=np.array([json.dumps(dict(language=language))]))
            rows.append(dict(frame=str(path), episode=identity, step=step, language=language,
                input_sha256={k: sha(v.tobytes()) for k, v in
                    dict(full_image=rgb, wrist_image=wrist, state=state).items()},
                language_sha256=sha(language.encode())))
        episodes.append(dict(id=identity, episode_index=index, source=source, length=n,
                             language=language, observations=rows))
        if len(episodes) % 50 == 0:
            print("EXPORTED", a.suite, len(episodes), "/", SUITES[a.suite], flush=True)
    if len({row["id"] for row in episodes}) != SUITES[a.suite] or len(episodes) != SUITES[a.suite]:
        raise ValueError("official episode identity/cardinality mismatch")
    tasks = defaultdict(list)
    for episode in episodes:
        tasks[episode["language"]].append(episode)
    if len(tasks) != 10:
        raise ValueError("expected ten tasks in official suite")
    partitions = {"train": [], "dev": []}
    for task, group in sorted(tasks.items()):
        group.sort(key=lambda e: sha(f"closure-full-v1/{a.suite}/{e['id']}".encode()))
        n_dev = max(1, round(len(group)*.1))
        for i, episode in enumerate(group):
            partitions["dev" if i < n_dev else "train"].append(episode)
    signatures = {}
    for partition, episodes in partitions.items():
        signatures[partition] = {tuple(sorted(r["input_sha256"].items()))
            for e in episodes for r in e["observations"]}
    if signatures["train"] & signatures["dev"]:
        raise ValueError("identical sampled observation crosses splits")
    counts = {p: dict(episodes=len(e), observations=sum(len(r["observations"]) for r in e))
              for p, e in partitions.items()}
    with (a.output / "manifest.json").open("x") as f:
        json.dump(dict(suite=a.suite, dataset=str(Path(b.data_path)), counts=counts,
                       partitions=partitions, split_seed="closure-full-v1",
                       source="official demonstration RLDS only"), f, indent=2)
    (a.output / "COMPLETE").touch(exist_ok=False)
    print("EXPORTED_ALL", a.suite, counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=SUITES, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.dataset, a.output = a.dataset.resolve(), a.output.resolve()
    main(a)

