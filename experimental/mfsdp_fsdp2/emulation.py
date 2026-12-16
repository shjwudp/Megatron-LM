# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Local behavior that Megatron-FSDP v2 ``experimental.fully_shard`` does not express.

Only two hooks are needed for the dense subset:

* mixed-precision casts (parameter compute dtype, input/output casts), and
* ``reshard_after_forward=False``: a post-forward ``unshard()`` call, because the
  pinned backend always reshards after forward (its SchedulePolicy has no
  ``reshard_after_forward`` field). Backward reduce-scatter is left untouched.

Runs without CUDA; the backend call still happens from ``fully_shard.finalize``.
"""

from __future__ import annotations

from typing import Any, Callable


def cast_param(param: Any, dtype: Any) -> bool:
    """Cast one floating parameter in place. Non-tensors are left alone."""

    if dtype is None:
        return False
    floating = getattr(param, "is_floating_point", None)
    if callable(floating) and not floating():
        return False
    convert = getattr(param, "to", None)
    if not callable(convert):
        return False
    converted = convert(dtype)
    if converted is not param:
        payload = getattr(converted, "data", converted)
        try:
            param.data = payload
        except Exception:
            return False
    return True


def cast_tree(value: Any, dtype: Any) -> Any:
    if isinstance(value, tuple):
        return tuple(cast_tree(item, dtype) for item in value)
    if isinstance(value, list):
        return [cast_tree(item, dtype) for item in value]
    if isinstance(value, dict):
        return {key: cast_tree(item, dtype) for key, item in value.items()}
    converted = _cast_leaf(value, dtype)
    return value if converted is None else converted


def _cast_leaf(value: Any, dtype: Any) -> Any:
    floating = getattr(value, "is_floating_point", None)
    if callable(floating) and not floating():
        return value
    convert = getattr(value, "to", None)
    if not callable(convert):
        return value
    return convert(dtype)


def install_precision_hooks(module: Any, spec: Any) -> None:
    if spec.precision_hooks_installed:
        return
    policy = spec.mp_policy

    def pre_forward(args: Any) -> Any:
        if policy is None or not policy.cast_forward_inputs or policy.param_dtype is None:
            return args
        return cast_tree(args, policy.param_dtype)

    def post_forward(_inputs: Any, output: Any) -> Any:
        if policy is None or policy.output_dtype is None:
            return output
        return cast_tree(output, policy.output_dtype)

    spec.pre_forward = pre_forward
    spec.post_forward = post_forward
    spec.precision_hooks_installed = True
    _register(module, "register_forward_pre_hook", lambda mod, args: pre_forward(args))
    _register(module, "register_forward_hook", lambda mod, args, output: post_forward(args, output))


def install_unshard_hook(module: Any, spec: Any, *, register: bool) -> None:
    """After the backend's reshard-on-forward, gather again until backward.

    The hook is registered only after the backend's own forward hook (i.e. at
    ``finalize``) so the order is: forward -> backend reshard -> unshard.
    Reduce-scatter is not touched; ``FsdpContext.finish_grad_sync`` still calls
    ``reshard()``.
    """

    if spec.keep_unsharded_between and spec.unshard_hook is None:

        def _hook(mod: Any, _inputs: Any, output: Any) -> Any:
            unshard = getattr(mod, "unshard", None)
            if callable(unshard):
                unshard()
            spec.held_unsharded_after_forward = True
            return output

        spec.unshard_hook = _hook
        if spec.reshard_emulation is None:
            spec.reshard_emulation = "unshard_after_forward"
    if not register or spec.unshard_hook_installed or spec.unshard_hook is None:
        return
    spec.unshard_hook_installed = True
    _register(module, "register_forward_hook", spec.unshard_hook)


def run_unshard_hook(module: Any, output: Any = None) -> Any:
    spec_hook = getattr(fully_shard_spec_of(module), "unshard_hook", None)
    if spec_hook is None:
        return output
    return spec_hook(module, (), output)


def fully_shard_spec_of(module: Any) -> Any:
    spec = getattr(module, "_mfsdp_fsdp2_spec", None)
    if spec is None:
        raise LookupError("module has not been passed to mfsdp_fsdp2.fully_shard")
    return spec


def _register(module: Any, method_name: str, hook: Callable[..., Any]) -> None:
    register = getattr(module, method_name, None)
    if callable(register):
        register(hook)
