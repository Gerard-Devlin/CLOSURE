"""Load the native PyTorch LIBERO policy and its exact action transforms."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import random
import sys


def add_runtime_arguments(parser, *, simulation=False):
    parser.add_argument("--backbone", choices=("pi0", "pi05"), required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    if simulation:
        parser.add_argument("--libero", type=Path, required=True)


def configure_evaluation(libero_source, output):
    from ..runtime import configure_libero

    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    source = libero_source.resolve(strict=True)
    configure_libero(source, output.resolve())
    sys.path.insert(0, str(source))


def load_base(backbone, checkpoint, device="cuda"):
    import numpy as np
    import torch
    from openpi import transforms as t
    from openpi.models.pi0_config import Pi0Config
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    from openpi.policies.libero_policy import LiberoInputs, LiberoOutputs
    from openpi.policies.policy import Policy
    from safetensors.torch import load_model

    torch.manual_seed(7)
    random.seed(7)
    np.random.seed(7)
    torch.set_float32_matmul_precision("highest")
    checkpoint = checkpoint.resolve(strict=True)

    if backbone == "pi0":
        from openpi.models.tokenizer import PaligemmaTokenizer
        from openpi.shared import normalize

        config = Pi0Config(pi05=False, dtype="float32", pytorch_compile_mode=None)
        model = PI0Pytorch(config)
        model.paligemma_with_expert.gemma_expert.lm_head = None
        load_model(model, str(checkpoint / "model.safetensors"), strict=True)
        model.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
        norm = normalize.load(checkpoint / "assets/physical-intelligence/libero")
        delta = t.make_bool_mask(6, -1)
        inputs = [
            t.InjectDefaultPrompt(None), LiberoInputs(config.model_type), t.DeltaActions(delta),
            t.Normalize(norm, use_quantiles=False), t.InjectDefaultPrompt(None),
            t.ResizeImages(224, 224), t.TokenizePrompt(PaligemmaTokenizer(config.max_token_len)),
            t.PadStatesAndActions(config.action_dim),
        ]
        outputs = [t.Unnormalize(norm, use_quantiles=False), t.AbsoluteActions(delta), LiberoOutputs()]
    elif backbone == "pi05":
        from openpi.training.config import get_config

        train_config = get_config("pi05_libero")
        config = replace(train_config.model, dtype="float32", pytorch_compile_mode=None)
        model = PI0Pytorch(config)
        load_model(model, str(checkpoint / "model.safetensors"), strict=True)
        data = train_config.data.create(checkpoint / "assets", config)
        assert data.asset_id == "physical-intelligence/libero" and data.norm_stats is not None
        inputs = [t.InjectDefaultPrompt(None), *data.data_transforms.inputs,
                  t.Normalize(data.norm_stats, use_quantiles=data.use_quantile_norm),
                  *data.model_transforms.inputs]
        outputs = [*data.model_transforms.outputs,
                   t.Unnormalize(data.norm_stats, use_quantiles=data.use_quantile_norm),
                   *data.data_transforms.outputs]
    else:
        raise ValueError(f"Unknown backbone {backbone!r}")

    expected_horizon = 50 if backbone == "pi0" else 10
    assert config.action_horizon == expected_horizon and config.action_dim == 32
    model.requires_grad_(False).to(device).eval()
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
    policy = Policy(model, transforms=inputs, output_transforms=outputs, sample_kwargs={"num_steps": 10},
                    is_pytorch=True, pytorch_device=device)
    return model, policy


def setup(backbone, checkpoint, *, wide_count=64):
    from .prefix import PrefixClosure

    model, policy = load_base(backbone, checkpoint)
    return PrefixClosure(model, wide_count=wide_count).cuda(), policy, model.sample_actions


def noise_for(suite, task, state, query, horizon, dim):
    import numpy as np

    key = json.dumps([7, suite, int(task), int(state), int(query)], separators=(",", ":")).encode()
    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    noise = np.random.default_rng(seed).standard_normal((horizon, dim), dtype=np.float32)
    return noise, hashlib.sha256(noise.tobytes()).hexdigest()
