"""Local behavior Megatron-FSDP v2 experimental.fully_shard does not express.

Runs without CUDA. The Megatron call still happens at finalize when the
package and a CUDA device are available; these hooks cover the difference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


def mesh_numel(mesh: Any) -> int | None:
    """Product of mesh axes, or ``None`` when this object does not report one.

    ``numel()`` or a no-argument ``size()`` is the product. A mesh whose
    ``size`` needs an axis uses ``size(name)`` for each ``mesh_dim_names``
    entry, then ``size(index)``.
    """

    for name in ("numel", "size"):
        found = _call_size(mesh, name, ())
        if found is not None:
            return found
    names = getattr(mesh, "mesh_dim_names", None)
    if names:
        product = _axis_product(mesh, tuple(names))
        if product is not None:
            return product
    ndim = getattr(mesh, "ndim", None)
    if isinstance(ndim, int) and ndim > 0:
        return _axis_product(mesh, tuple(range(ndim)))
    return None


def _axis_product(mesh: Any, keys: tuple[Any, ...]) -> int | None:
    if not keys:
        return None
    product = 1
    for key in keys:
        found = _call_size(mesh, "size", (key,))
        if found is None:
            return None
        product *= found
    return product


def shard_group_size(mesh: Any, ndim: int, names: tuple[str, ...] | None) -> int | None:
    """Size of the last mesh axis: the group that shards a parameter.

    A 2D mesh does not use the full replicate × shard product. An unknown
    last-axis size returns ``None``.
    """

    if names:
        found = _call_size(mesh, "size", (names[-1],))
        if found is not None:
            return found
    if ndim > 1:
        return _call_size(mesh, "size", (ndim - 1,))
    found = _call_size(mesh, "size", (0,))
    if found is not None:
        return found
    if names:
        found = _call_size(mesh, "size", (names[0],))
        if found is not None:
            return found
    return mesh_numel(mesh)


def _call_size(mesh: Any, name: str, args: tuple[Any, ...]) -> int | None:
    method = getattr(mesh, name, None)
    if not callable(method):
        return None
    try:
        value = method(*args)
    except TypeError:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def grad_scale_for(mesh: Any, factor: float) -> tuple[float | None, str]:
    """Map an FSDP2 divide factor onto Megatron ``grad_scale``.

    Megatron averages across the mesh, then multiplies by ``grad_scale``.
    The scale that keeps ``sum / factor`` is ``mesh_numel / factor``. VeOmni's
    factor is the world size and the expert mesh has already dropped ``ep``,
    so that ratio is ``1/ep_size``.

    ``None`` means the mesh did not report a size. ``1/factor`` is not
    returned: that would treat the world size as ``ep_size``.
    """

    if factor == 0:
        raise ValueError("gradient divide factor must be non-zero.")
    numel = mesh_numel(mesh)
    if numel is None:
        return None, "mesh_size_required"
    return float(numel) / float(factor), "mesh_over_factor"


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
    """After Megatron reshard-on-forward, gather again until backward.

    The hook object is stored as soon as the module is known to stay
    unsharded. It is registered on the module only after Megatron's own
    forward hook, which is ``finalize``. Reduce-scatter is not touched.
    ``FsdpContext.finish_grad_sync`` still calls ``reshard()``.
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
    if (
        not register
        or spec.unshard_hook_installed
        or spec.unshard_hook is None
        or spec.reshard_emulation == "schedule_policy.reshard_after_forward"
    ):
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


@dataclass(frozen=True)
class ReplicateAllreduceGroup:
    """One leading replicate axis, its process group, and that axis's size.

    Size includes this rank. The fallback averages: SUM across ``group``, then
    divide by ``size``. ``grad_scale`` stays the scale of the full mesh.
    """

    axis: Any
    group: Any
    size: int


def apply_emulated_last_axis(module: Any, spec: Any) -> None:
    """After a last-axis shard, average gradients across each leading replicate axis.

    Megatron, on the shard submesh, already averages by the shard size and then
    multiplies by ``grad_scale``. That scale was computed from the full mesh
    (replicate × shard) and is left unchanged. Each replicate axis is therefore
    an average, not a second raw sum. A 2D ``Placements`` call that succeeded
    does not come through here. Optimizer state is reduced only when the module
    already has ``register_optimizer_state_hook``; otherwise it stays
    ``deferred``, which matches Adam once these averaged grads agree.
    """

    spec.mesh_plan = "emulated_last_axis"
    groups: list[ReplicateAllreduceGroup] = []
    for placement in spec.axis_placements:
        if placement.kind != "replicate":
            continue
        key = placement.name if placement.name is not None else placement.axis
        groups.append(
            ReplicateAllreduceGroup(
                axis=key,
                group=_mesh_group(spec.mesh, key, placement.axis),
                size=_axis_size(spec.mesh, key, placement.axis),
            )
        )
    spec.replicate_allreduce_groups = tuple(groups)
    _bind_optimizer_state(module, spec)
    _install_replicate_grad_hook(module, spec)


def allreduce_replicate_grads(module: Any) -> None:
    """Average each owned parameter gradient across the recorded replicate groups."""

    spec = fully_shard_spec_of(module)
    if spec.mesh_plan != "emulated_last_axis":
        return
    for grad in _parameter_grads(module, spec):
        _average_across(grad, spec.replicate_allreduce_groups)


def allreduce_optimizer_state(module: Any) -> None:
    """Average optimizer-state tensors across the same groups, when a hook runs it."""

    spec = fully_shard_spec_of(module)
    if spec.mesh_plan != "emulated_last_axis" or spec.optimizer_state != "hook":
        return
    for tensor in _optimizer_state_tensors(module, spec):
        _average_across(tensor, spec.replicate_allreduce_groups)


def _bind_optimizer_state(module: Any, spec: Any) -> None:
    register = getattr(module, "register_optimizer_state_hook", None)
    if not callable(register):
        spec.optimizer_state = "deferred"
        return

    def _hook(hooked: Any = module) -> None:
        allreduce_optimizer_state(hooked)

    register(_hook)
    spec.optimizer_state = "hook"


def _install_replicate_grad_hook(module: Any, spec: Any) -> None:
    def _hook(hooked: Any, *_args: Any, **_kwargs: Any) -> None:
        allreduce_replicate_grads(hooked)

    spec.replicate_allreduce_hook = _hook
    post_backward = getattr(module, "register_post_backward_hook", None)
    if callable(post_backward):
        post_backward(_hook)
        return
    _register(module, "register_full_backward_hook", _hook)


def _mesh_group(mesh: Any, key: Any, index: int) -> Any:
    get_group = getattr(mesh, "get_group", None)
    if not callable(get_group):
        raise RuntimeError(f"mesh has no get_group for replicate axis {key!r}.")
    try:
        return get_group(key)
    except TypeError:
        return get_group(index)


def _axis_size(mesh: Any, key: Any, index: int) -> int:
    size = getattr(mesh, "size", None)
    if not callable(size):
        raise RuntimeError(f"mesh has no size for replicate axis {key!r}.")
    for axis in (key, index):
        try:
            value = size(axis)
        except TypeError:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            continue
        return value
    raise RuntimeError(f"mesh size for replicate axis {key!r} is missing.")


def _average_across(tensor: Any, groups: tuple[ReplicateAllreduceGroup, ...]) -> None:
    for recorded in groups:
        _sum_allreduce(tensor, recorded.group)
        _divide_inplace(tensor, recorded.size)


def _divide_inplace(tensor: Any, size: int) -> None:
    div = getattr(tensor, "div_", None)
    if callable(div):
        div(size)
        return
    tensor.value = tensor.value / size


def _sum_allreduce(tensor: Any, group: Any) -> None:
    if group is None:
        raise RuntimeError("replicate allreduce group is missing.")
    collective = getattr(group, "allreduce_", None)
    if callable(collective):
        collective(tensor, op="sum")
        return
    import torch.distributed as dist

    dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)


def _parameter_grads(module: Any, spec: Any) -> list[Any]:
    named = getattr(module, "named_parameters", None)
    if not callable(named):
        return []
    grads = []
    managed = spec.managed_param_ids
    for _name, param in named():
        if id(param) not in managed:
            continue
        grad = getattr(param, "grad", None)
        if grad is not None:
            grads.append(grad)
    return grads


def _optimizer_state_tensors(module: Any, spec: Any) -> list[Any]:
    tensors: list[Any] = []
    named = getattr(module, "named_parameters", None)
    if not callable(named):
        return tensors
    for _name, param in named():
        if id(param) not in spec.managed_param_ids:
            continue
        state = getattr(param, "optimizer_state", None)
        if isinstance(state, dict):
            tensors.extend(value for value in state.values() if value is not None)
        elif state is not None:
            tensors.append(state)
    return tensors
