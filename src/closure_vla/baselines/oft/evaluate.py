"""Evaluate a pinned pruning baseline through the native OFT LIBERO loop."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

from ...evaluate import array_hash, read_episode_plan

METHODS = ("fastv", "divprune", "specprune", "adp")


def run(args, episodes):
    import numpy as np
    from PIL import Image
    import torch

    from ...benchmark import wrap
    from ...policy import Policy
    from ..adp_controller import CONFIG

    policy = Policy(args)
    rt, cfg, model = policy.rt, policy.cfg, policy.model
    from experiments.robot.openvla_utils import center_crop_image, resize_image_for_policy
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()[args.suite]()
    official_action = rt.get_action
    official_observation = rt._prepare_observation
    adapter = None
    if args.method == "adp":
        for key, value in CONFIG.items():
            setattr(cfg, key, value)
        cfg.qk_keep_split = "0.4,0.6"
        cfg.qk_keep_ratio = args.budget / 512
    elif args.method == "specprune":
        from .specprune import SpecAdapter
        adapter = SpecAdapter(model, args.budget, args.method, args.suite, args.author_sources)
    else:
        from .budget import BudgetAdapter
        adapter = BudgetAdapter(model, args.budget, args.method, args.suite, args.author_sources)

    try:
        with (args.output / "episodes.jsonl").open("x", buffering=1) as episode_log, \
             (args.output / "queries.jsonl").open("x", buffering=1) as query_log:
            for task, state in episodes:
                definition = suite.get_task(task)
                initial = suite.get_task_init_states(task)[state]
                initial_hash = array_hash(np.asarray(initial))
                env, language = rt.get_libero_env(definition, cfg.model_family, resolution=cfg.env_img_res)
                started = time.monotonic()
                count = 0
                settling = 0
                if adapter is not None:
                    adapter.reset()

                def audited(config, model_arg, obs, prompt, **kwargs):
                    nonlocal count
                    keys = ("full_image", "wrist_image", "state")
                    tensors = {key: array_hash(obs[key]) for key in keys}
                    if args.method == "specprune":
                        images = []
                        for key in keys[:2]:
                            image = Image.fromarray(resize_image_for_policy(np.array(obs[key], copy=True), 224))
                            images.append(np.asarray(center_crop_image(image) if cfg.center_crop else image))
                        adapter.prepare(images)
                    actual = []
                    with ExitStack() as context:
                        if args.method == "adp":
                            context.enter_context(wrap(model, "_process_proprio_features",
                                                       before=lambda x, *_a, **_k: actual.append(x.shape[1])))
                        actions = official_action(config, model_arg, dict(obs, state=np.array(obs["state"], copy=True)),
                                                  prompt, **kwargs)
                    if args.method == "adp":
                        target = args.budget if cfg.qk_keep_enabled else 512
                        if actual != [target]:
                            raise RuntimeError(f"ADP selected {actual} instead of {target} visual positions")
                        audit = dict(kept_visual=target, pruned=bool(cfg.qk_keep_enabled))
                    else:
                        audit = adapter.last
                    values = np.asarray(actions)
                    if values.shape != (8, 7) or not np.isfinite(values).all():
                        raise RuntimeError("Invalid OFT action chunk")
                    query_log.write(json.dumps(dict(task=task, state=state, query=count, inputs=tensors,
                                                    action_sha256=array_hash(values), audit=audit)) + "\n")
                    count += 1
                    return actions

                def observed(*args, **kwargs):
                    obs = official_observation(*args, **kwargs)
                    adapter.observe_observation(obs[0])
                    return obs

                old_step = env.step

                def step(action):
                    nonlocal settling
                    result = old_step(action)
                    settling += 1
                    if settling > cfg.num_steps_wait:
                        adapter.observe_action(action)
                    return result

                try:
                    rt.get_action = audited
                    if args.method == "specprune":
                        rt._prepare_observation = observed
                        env.step = step
                    with torch.inference_mode():
                        success = rt._run_one_episode(cfg, env, language, model, rt.get_image_resize_size(cfg),
                                                      policy.processor, policy.head, policy.proprio, policy.noise,
                                                      initial, None)
                finally:
                    rt.get_action = official_action
                    rt._prepare_observation = official_observation
                    env.step = old_step
                    env.close()
                if not count:
                    raise RuntimeError("Episode returned without a policy query")
                record = dict(task=task, state=state, success=bool(success), initial_sha256=initial_hash,
                              query_count=count, seconds=time.monotonic() - started)
                episode_log.write(json.dumps(record) + "\n")
                print("EPISODE", task, state, int(success), count, flush=True)
    finally:
        if adapter is not None:
            adapter.close()
    (args.output / "COMPLETE").touch(exist_ok=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "libero", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--author-sources", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--suite", choices=("libero_spatial", "libero_object", "libero_goal", "libero_10"),
                        required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--budget", choices=(64, 128), type=int, default=64)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.method != "adp" and args.author_sources is None:
        parser.error("--author-sources is required for this method")
    for name in ("runtime", "libero", "checkpoint", "output", "author_sources", "plan"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.resolve())
    _, episodes = read_episode_plan(args.plan, args.suite, not args.plan and not args.smoke)
    if args.smoke:
        episodes = episodes[:1]
    args.output.mkdir(parents=True, exist_ok=False)
    run(args, episodes)


if __name__ == "__main__":
    main()
