"""Observation transforms and replay fingerprints."""
import hashlib
import json

import jax
import numpy as np
import torch
from openpi.models.model import Observation

def write_json(path, record):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False))
    temporary.replace(path)


def observations(path, language=None):
    with np.load(path, allow_pickle=False) as z:
        return {
            'observation/image': z['image'] if language is None else z['rgb'],
            'observation/wrist_image': z['wrist'],
            'observation/state': z['state'],
            'prompt': str(z['prompt']) if language is None else language,
        }


def to_input(policy, data):
    inputs = policy._input_transform(jax.tree.map(lambda x: x, data))
    inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).cuda()[None], inputs)
    return inputs, Observation.from_dict(inputs)


def to_action(policy, inputs, action):
    result = dict(state=inputs['state'][0].cpu().numpy(), actions=action[0].cpu().numpy())
    return policy._output_transform(result)['actions']


def fingerprint(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
