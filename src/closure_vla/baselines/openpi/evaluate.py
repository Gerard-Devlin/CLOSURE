"""Run a frozen OpenPI pruning port with the native action expert."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from ..adp_controller import create_controller
from ...openpi.evaluate import external_refs, ref_for, put_ref
from ...openpi.libero import LIMITS, describe, environment, initial_state, observation, policy_input, settle, tasks
from ...openpi.records import to_action, to_input
from ...openpi.runtime import add_runtime_arguments, configure_evaluation, load_base, noise_for
from .policy import PruningPolicy
from .specprune import SpecState

METHODS = ("fastv", "divprune", "specprune", "adp")


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def validate_cache(audit, method, budget, layers, prompt_slots, pruned=False, prune_layers=()):
    assert len(audit) == 10
    counts = audit[0]["visual_kv"]
    assert len(counts) == layers
    if method == "specprune":
        assert counts[:2] == [512, budget]
        floor = min(budget, 118)
        assert all(floor <= count <= budget for count in counts[1:])
        assert all(current <= previous and (current == previous or i in prune_layers)
                   for i, (previous, current) in enumerate(zip(counts[1:], counts[2:]), start=2))
    elif method == "fastv":
        assert counts == [512] + [budget] * (layers - 1)
    else:
        assert counts == [budget if method == "divprune" or pruned else 512] * layers
    expected_lengths = [count + prompt_slots for count in counts]
    for step, entry in enumerate(audit):
        assert entry["flow_step"] == step and entry["visual_kv"] == counts
        assert entry["prefix_cache_lengths"] == expected_lengths and entry["suffix_cache_writes"] == 0
    return counts


@torch.inference_mode()
def run_episode(suite, name, case, canonical, reference, policy, adapter, adp_source):
    task, state = case
    random.seed(7)
    np.random.seed(7)
    definition = suite.get_task(task)
    initial = initial_state(definition, state)
    env = environment(definition)
    started = time.monotonic()
    try:
        raw = settle(env, initial)
        local = observation(raw)
        snapshot = describe(env, local, initial)
        if reference is None:
            common = local
            put_ref(canonical, task, state, snapshot, local)
        else:
            _, directory = reference
            expected_snapshot, common = ref_for(directory, task, state)
            assert expected_snapshot == snapshot and np.array_equal(common[2], local[2]), case

        queries = []
        steps = 0
        success = False
        gate = create_controller(adp_source) if adapter.method == "adp" else None
        spec = SpecState(len(adapter.models[0].layers)) if adapter.method == "specprune" else None
        if spec is not None:
            spec.observe(common)
        while steps < LIMITS[name] and not success:
            frames = common if steps == 0 else observation(raw)
            inputs, obs = to_input(policy, policy_input(frames, definition.language))
            noise, noise_hash = noise_for(name, task, state, len(queries), adapter.model.config.action_horizon,
                                         adapter.model.config.action_dim)
            if gate is not None:
                gate.observe_step(raw["robot0_eef_pos"], raw["robot0_eef_quat"])
                adapter.pruned = bool(gate.get_current_state())
            prediction = adapter.sample("cuda", obs, noise=torch.as_tensor(noise, device="cuda")[None], spec=spec)
            commands = to_action(policy, inputs, prediction)[:5]
            assert commands.shape == (5, 7) and np.isfinite(commands).all()
            counts = validate_cache(adapter.audit, adapter.method, adapter.K, len(adapter.models[0].layers),
                                    obs.tokenized_prompt.shape[1], adapter.pruned,
                                    spec.prune_layers if spec is not None else ())
            queries.append(dict(image=digest(frames[0]), wrist=digest(frames[1]), proprio=digest(frames[2]),
                                noise=noise_hash, action=digest(commands), visual_kv=counts))
            for command in commands:
                raw, _, success, _ = env.step(command.tolist())
                steps += 1
                if gate is not None:
                    gate.observe_step(raw["robot0_eef_pos"], raw["robot0_eef_quat"])
                if spec is not None:
                    spec.executed(command)
                    spec.observe(observation(raw))
                if success or steps == LIMITS[name]:
                    break
            if gate is not None:
                gate.close_window_and_decide_next()
        return dict(task=task, state=state, success=bool(success), steps=steps,
                    seconds=time.monotonic() - started, snapshot=snapshot, queries=queries)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_arguments(parser, simulation=True)
    parser.add_argument("--suite", required=True, choices=LIMITS)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--budget", type=int, choices=(64, 128), default=64)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--canonical", type=Path)
    parser.add_argument("--adp-source", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.method == "adp" and args.adp_source is None:
        parser.error("--adp-source is required for ADP")
    refs = external_refs(args.canonical) if args.canonical else None
    cases = [(task, state) for task in range(10) for state in range(50)]
    if args.smoke:
        cases = cases[:1]
    if refs is not None and not set(cases) <= refs.keys():
        parser.error("Canonical archive is missing selected initial states")
    args.output.mkdir(parents=True, exist_ok=False)
    configure_evaluation(args.libero, args.output)
    canonical = args.output / "canonical"
    canonical.mkdir()
    model, policy = load_base(args.backbone, args.base_checkpoint)
    adapter = PruningPolicy(model, args.method, args.budget)
    suite = tasks(args.suite)
    with (args.output / "episodes.jsonl").open("x", buffering=1) as log:
        for case in cases:
            row = run_episode(suite, args.suite, case, canonical, None if refs is None else refs[case],
                              policy, adapter, args.adp_source)
            log.write(json.dumps(row) + "\n")
            print("EPISODE", *case, int(row["success"]), len(row["queries"]), flush=True)
    (args.output / "COMPLETE").touch(exist_ok=False)


if __name__ == "__main__":
    main()
