"""Spatial rollout input and reset conventions from the native OpenPI LIBERO client."""

import math
from pathlib import Path

from .records import fingerprint

import mujoco
import numpy as np
import torch
from openpi_client import image_tools

DUMMY = [0, 0, 0, 0, 0, 0, -1]
LIMITS = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300, 'libero_10': 520}


def initial_state(task, index):
    from libero.libero import get_libero_path

    path = Path(get_libero_path('init_states')) / task.problem_folder / task.init_states_file
    return torch.load(path, weights_only=False, map_location='cpu')[index]


def environment(task):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    assert mujoco.__version__ == '3.3.2', mujoco.__version__
    path = Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(path), camera_heights=256, camera_widths=256)
    env.seed(7)
    return env


def observation(obs):
    quat = obs['robot0_eef_quat']
    qw = float(np.clip(quat[3], -1, 1))
    denominator = math.sqrt(1 - qw**2)
    rotation = np.zeros(3) if math.isclose(denominator, 0.) else quat[:3] * 2 * math.acos(qw) / denominator
    state = np.concatenate((obs['robot0_eef_pos'], rotation, obs['robot0_gripper_qpos']))
    frames = [
        image_tools.convert_to_uint8(image_tools.resize_with_pad(
            np.ascontiguousarray(obs[key][::-1, ::-1]), 224, 224
        ))
        for key in ('agentview_image', 'robot0_eye_in_hand_image')
    ]
    return frames[0], frames[1], state


def tasks(name):
    from libero.libero import benchmark
    return benchmark.get_benchmark_dict()[name]()


def settle(env, initial):
    env.reset()
    env.set_init_state(initial)
    for _ in range(10):
        obs, _, _, _ = env.step(DUMMY)
    return obs


def describe(env, data, initial):
    return {
        'initial': fingerprint(initial),
        'physical': fingerprint(env.sim.get_state().flatten()),
        'camera_position': fingerprint(env.sim.data.cam_xpos),
        'camera_rotation': fingerprint(env.sim.data.cam_xmat),
        'proprio': fingerprint(data[2]),
    }


def image_diff(first, second):
    delta = np.abs(first.astype(np.int16) - second)
    return {
        'channels_changed': int(np.count_nonzero(delta)),
        'pixels_changed': int(np.count_nonzero(np.any(delta, axis=-1))),
        'max_abs': int(delta.max()),
        'mae': float(delta.mean()),
    }


def policy_input(images, prompt):
    return dict(zip(('observation/image', 'observation/wrist_image', 'observation/state', 'prompt'),
                    (*images, prompt)))
