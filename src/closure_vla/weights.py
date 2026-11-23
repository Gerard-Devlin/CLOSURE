"""Native single-query deployment of trained shared-readout CLOSURE.

No teacher states, Dense reference actions, or training observer are accepted.
The native action processor and unnormalization remain outside this seam.
"""
from contextlib import contextmanager
import json
from pathlib import Path
from types import MethodType

import torch
from torch import nn

from .model import Positions, native_attention_mask
from .runtime import sha256
from .selector import online_support
from .readout import NarrowResidual, shared_suffix


def load_trained(core, coefficients_path, updates_path, report_path, arm='read_action'):
    if arm not in ('read_action', 'read_only'):
        raise ValueError('unknown training arm')
    coefficients_path, updates_path, report_path = map(Path, (coefficients_path, updates_path, report_path))
    report = json.loads(report_path.read_text())
    if report.get('phase') != 'train' or report.get('rank') != 128 or report.get('wide_visual_tokens') != 64:
        raise ValueError('expected a trained rank128 / K64 CLOSURE report')
    if not report.get('frozen_backbone') or report.get('total_visual_attention_positions') != 512:
        raise ValueError('wrong backbone or attention contract')
    if sha256(coefficients_path) != report['source_coefficients_sha256']:
        raise ValueError('static coefficients do not match the trained residuals')
    if sha256(updates_path) != report['updates_sha256']:
        raise ValueError('residual checkpoint hash mismatch')
    device = next(core.parameters()).device
    coefficients = torch.load(coefficients_path, map_location=device, weights_only=True)
    updates = nn.ModuleList([NarrowResidual(128) for _ in range(len(core.layers) - 2)]).to(device)
    states = torch.load(updates_path, map_location=device, weights_only=True)
    updates.load_state_dict(states[arm], strict=True)
    updates.eval().requires_grad_(False)
    return coefficients, updates


@contextmanager
def use_shared_oft(model, coefficients, updates=None, *, trace=None):
    """Install one-pass native OFT inference; updates=None is the static control."""
    core = model.language_model.model
    if model.training or core.training or (updates is not None and updates.training):
        raise ValueError('deployment expects eval mode')
    name = '_regression_or_discrete_prediction'
    missing = object()
    previous = vars(model).get(name, missing)

    @torch.inference_mode()
    def regression(this, input_embeddings, all_actions_mask, projected_patch_embeddings,
                   attention_mask, labels, NUM_PATCHES, NUM_PROMPT_TOKENS, action_head=None):
        if action_head is None or input_embeddings.shape[0] != 1 or NUM_PATCHES != 513:
            raise ValueError('expected batch-one dual-camera OFT with proprio and L1 head')
        emb, am = this._build_multimodal_attention(
            input_embeddings * ~all_actions_mask.unsqueeze(-1), projected_patch_embeddings, attention_mask)
        n = emb.shape[1]
        if 1 + NUM_PATCHES + NUM_PROMPT_TOKENS != n - 57:
            raise ValueError('unexpected native action/EOS layout')
        positions = torch.arange(n, device=emb.device)
        mask = native_attention_mask(core, emb, am, positions)
        prefix = core.layers[0](emb, attention_mask=mask, position_ids=positions[None],
                               use_cache=False, cache_position=positions)[0]
        support = online_support(core.layers[1], prefix, positions, 64).tolist()
        ids = Positions.fixed(n, support, emb.device)
        h = shared_suffix(core, prefix, ids, mask, coefficients, updates)
        slots = core.norm(h)[:, -57:-1]
        if trace is not None:
            trace(support, prefix, len(ids.wide))
        return action_head.predict_action(slots).reshape(8, 7).float().cpu().numpy(), slots

    setattr(model, name, MethodType(regression, model))
    try:
        yield
    finally:
        if previous is missing:
            delattr(model, name)
        else:
            setattr(model, name, previous)

