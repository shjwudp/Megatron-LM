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

"""Dense torch FSDP2-compatible ``fully_shard`` on top of Megatron-FSDP v2.

``fully_shard(module, mesh=, reshard_after_forward=, mp_policy=,
shard_placement_fn=, ignored_params=)`` records the FSDP2 request and, at
``finalize()`` (the root call that omits ``reshard_after_forward``), calls
``megatron_fsdp.experimental.fully_shard``.

Scope: dense parameters on a 1D ``Shard(0)`` mesh, or a 2D HSDP mesh where the
last axis is ``Shard(0)`` and leading axes are replicated. Expert parallelism
and ``Shard(1)`` packing are intentionally left out of this subset.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

from megatron.core.distributed.fsdp.src.megatron_fsdp import (
    MixedPrecisionPolicy as MegatronMixedPrecisionPolicy,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    Placements,
    fully_shard as megatron_fully_shard,
    fully_shard_context,
)

from . import emulation
from .module import FSDPModule
from .policy import MixedPrecisionPolicy

_SPEC_ATTR = "_mfsdp_fsdp2_spec"
_CLASS_CACHE: dict[type, type] = {}
_REGISTERED: list[Any] = []


@dataclass
class _Session:
    context_manager: Any = None
    entered: bool = False
    closed: bool = False


_SESSION = _Session()


@dataclass(frozen=True)
class AxisPlacement:
    """One mesh axis. FSDP2 shards the last axis and replicates earlier ones."""

    axis: int
    name: str | None
    kind: str
    dim: int | None


@dataclass(frozen=True)
class ParamShard:
    name: str
    dim: int
    defaulted: bool
    param_id: int
    shape: tuple[int, ...] | None = None


class FullyShardSpec:
    """What ``fully_shard`` decided for one module. Readable without a GPU."""

    def __init__(
        self,
        *,
        mesh: Any,
        mesh_dim_names: tuple[str, ...] | None,
        ndim: int,
        reshard_after_forward: bool | None,
        mp_policy: MixedPrecisionPolicy | None,
        param_shards: tuple[ParamShard, ...],
        axis_placements: tuple[AxisPlacement, ...],
        ignored_param_ids: frozenset[int],
    ) -> None:
        self.mesh = mesh
        self.mesh_dim_names = mesh_dim_names
        self.ndim = ndim
        self.reshard_after_forward = reshard_after_forward
        self.effective_reshard_after_forward: bool | None = (
            None if reshard_after_forward is None else bool(reshard_after_forward)
        )
        self.mp_policy = mp_policy
        self.param_shards = param_shards
        self.axis_placements = axis_placements
        self.ignored_param_ids = ignored_param_ids
        self.gaps: tuple[str, ...] = ()
        self.notes: tuple[str, ...] = ()
        self.megatron_kwargs: dict[str, Any] | None = None
        self.dispatched = False
        self.finalize_reached = False
        self.cuda_required = False
        self.mesh_plan = "replicate_then_shard" if ndim > 1 else "shard"
        self.grad_scale = 1.0
        self.keep_unsharded_between = False
        self.reduce_scatter = False
        self.reshard_emulation: str | None = None
        self.compute_dtype = None if mp_policy is None else mp_policy.param_dtype
        self.precision_hooks_installed = False
        self.unshard_hook_installed = False
        self.pre_forward: Callable[..., Any] | None = None
        self.post_forward: Callable[..., Any] | None = None
        self.unshard_hook: Callable[..., Any] | None = None
        self.held_unsharded_after_forward = False

    @property
    def managed_param_ids(self) -> frozenset[int]:
        return frozenset(item.param_id for item in self.param_shards)

    @property
    def parameter_shard_dims(self) -> dict[str, int]:
        return {item.name: item.dim for item in self.param_shards}

    @property
    def uniform_shard_dim(self) -> int | None:
        return _uniform_dim(self.param_shards)

    def _note(self, code: str) -> None:
        if code not in self.notes:
            self.notes = self.notes + (code,)


def fully_shard(
    module: Any,
    *,
    mesh: Any = None,
    reshard_after_forward: bool | None = None,
    mp_policy: MixedPrecisionPolicy | None = None,
    shard_placement_fn: Callable[[Any], Any] | None = None,
    ignored_params: Iterable[Any] | None = None,
    offload_policy: Any = None,
) -> Any:
    """Apply the FSDP2 contract in place and return ``module``.

    The Megatron call itself runs from ``finalize``. Omitting
    ``reshard_after_forward`` on the root finalizes the session, after all
    child calls (and any per-module configuration) have run.
    """

    if mesh is None:
        raise TypeError("fully_shard requires mesh=; this shim does not build a default mesh.")
    if isinstance(module, FSDPModule):
        raise ValueError("module is already fully_shard'd")
    if reshard_after_forward is not None and not isinstance(reshard_after_forward, bool):
        raise TypeError("reshard_after_forward must be True, False, or omitted (None)")
    if mp_policy is not None and not isinstance(mp_policy, MixedPrecisionPolicy):
        raise TypeError(
            "mp_policy must be mfsdp_fsdp2.MixedPrecisionPolicy or omitted, "
            f"got {type(mp_policy).__name__}."
        )
    if offload_policy is not None:
        raise NotImplementedError("offload_policy is not supported by the dense mfsdp_fsdp2 shim")

    ignored_ids = frozenset(id(param) for param in (ignored_params or ()))
    ndim, names = _mesh_shape(mesh)
    if ndim not in (1, 2):
        raise ValueError("dense mfsdp_fsdp2 supports a 1D DP-shard mesh or a 2D HSDP mesh only")
    param_shards = _collect_param_shards(module, shard_placement_fn, ignored_ids)
    for item in param_shards:
        if item.dim != 0:
            raise ValueError(
                f"shard dim {item.dim} is not supported by the dense mfsdp_fsdp2 shim; "
                "only dense Shard(0) is supported (expert Shard(1) flattening is out of scope)."
            )
    spec = FullyShardSpec(
        mesh=mesh,
        mesh_dim_names=names,
        ndim=ndim,
        reshard_after_forward=reshard_after_forward,
        mp_policy=mp_policy,
        param_shards=param_shards,
        axis_placements=_axis_placements(ndim, names),
        ignored_param_ids=ignored_ids,
    )
    _refresh(spec)
    _attach(module)
    setattr(module, _SPEC_ATTR, spec)
    _REGISTERED.append(module)
    # Cast before dispatch: the backend builds its compute buffers from the
    # parameter dtypes at fully_shard() time.
    _wire_runtime(module, spec, register_unshard=False)
    if reshard_after_forward is None:
        finalize()
    return module


def fully_shard_spec(module: Any) -> FullyShardSpec:
    spec = getattr(module, _SPEC_ATTR, None)
    if not isinstance(spec, FullyShardSpec):
        raise LookupError("module has not been passed to mfsdp_fsdp2.fully_shard")
    return spec


def finalize() -> None:
    """Resolve omitted reshard flags, dispatch every module, close the context.

    Safe to call twice. Dispatch order is registration order, which is the
    bottom-up wrap order.
    """

    _resolve_reshard()
    for module in _REGISTERED:
        spec = fully_shard_spec(module)
        _refresh(spec)
        if not spec.dispatched:
            _dispatch(module, spec)
        _wire_runtime(module, spec, register_unshard=True)
        spec.finalize_reached = True
    if _SESSION.entered and not _SESSION.closed:
        _SESSION.context_manager.__exit__(None, None, None)
        _SESSION.closed = True


def reset_state() -> None:
    """Drop recorded modules and the context session. For tests."""

    global _SESSION
    _REGISTERED.clear()
    _SESSION = _Session()


def _wire_runtime(module: Any, spec: FullyShardSpec, *, register_unshard: bool) -> None:
    for _name, param in _named_parameters(module):
        if id(param) not in spec.managed_param_ids or spec.compute_dtype is None:
            continue
        emulation.cast_param(param, spec.compute_dtype)
    emulation.install_precision_hooks(module, spec)
    if spec.keep_unsharded_between:
        emulation.install_unshard_hook(module, spec, register=register_unshard)


def _dispatch(module: Any, spec: FullyShardSpec) -> None:
    if spec.dispatched or spec.megatron_kwargs is None:
        return
    if _SESSION.closed:
        raise RuntimeError(
            "Megatron fully_shard_context is already finalized. "
            "Omit reshard_after_forward only on the root, which must be the last fully_shard."
        )
    if not _SESSION.entered:
        try:
            context = FsdpContext()
        except Exception:
            spec.cuda_required = True
            spec._note("fsdp_context_unavailable")
            return
        _SESSION.context_manager = fully_shard_context(context)
        _SESSION.context_manager.__enter__()
        _SESSION.entered = True

    kwargs = spec.megatron_kwargs
    call_kwargs = {
        "mesh": kwargs["mesh"],
        "placements": _dispatch_placements(**kwargs["placements"]),
        "mixed_precision_policy": MegatronMixedPrecisionPolicy(
            **kwargs["mixed_precision_policy"]
        ),
        "grad_scale": spec.grad_scale,
    }
    stashed = _stash_ignored(module, spec.ignored_param_ids)
    try:
        megatron_fully_shard(module, **call_kwargs)
    finally:
        _restore_ignored(stashed)
    spec.dispatched = True
    spec.mesh_plan = "replicate_then_shard" if spec.ndim > 1 else "shard"


def _dispatch_placements(
    *,
    dp_axes: tuple[Any, ...],
    parameter: tuple[tuple[str, int | str | None], ...],
    gradient: tuple[tuple[str, int | str | None], ...],
    optimizer: tuple[tuple[str, int | str | None], ...],
) -> Any:
    from torch.distributed.tensor import Partial, Replicate, Shard

    def build(tuples: tuple[tuple[str, int | str | None], ...]) -> tuple[Any, ...]:
        sequence: list[Any] = []
        for kind, value in tuples:
            if kind == "replicate":
                sequence.append(Replicate())
            elif kind == "partial" and isinstance(value, str):
                sequence.append(Partial(value))
            elif kind == "shard" and isinstance(value, int):
                sequence.append(Shard(value))
            else:
                raise ValueError(f"Invalid Megatron placement: {(kind, value)!r}.")
        return tuple(sequence)

    return Placements(
        dp_axes=dp_axes,
        parameter=build(parameter),
        gradient=build(gradient),
        optimizer=build(optimizer),
    )


def _resolve_reshard() -> None:
    registered_ids = {id(module) for module in _REGISTERED}
    contained: set[int] = set()
    for module in _REGISTERED:
        for sub in _walk(module):
            if sub is not module and id(sub) in registered_ids:
                contained.add(id(sub))
    parent: dict[int, Any] = {}

    def walk(module: Any, owner: Any) -> None:
        if id(module) in parent:
            return
        parent[id(module)] = owner
        for child in _children(module):
            walk(child, module)

    for module in _REGISTERED:
        if id(module) not in contained:
            walk(module, None)

    for module in _REGISTERED:
        spec = fully_shard_spec(module)
        if spec.reshard_after_forward is not None:
            continue
        has_fsdp_ancestor = False
        cursor = parent.get(id(module))
        while cursor is not None:
            if isinstance(cursor, FSDPModule):
                has_fsdp_ancestor = True
                break
            cursor = parent.get(id(cursor))
        spec.effective_reshard_after_forward = has_fsdp_ancestor


def _refresh(spec: FullyShardSpec) -> None:
    spec.keep_unsharded_between = spec.effective_reshard_after_forward is False
    if not spec.param_shards:
        spec.gaps = ()
        spec.megatron_kwargs = None
        spec.reduce_scatter = False
        spec._note("no_managed_params")
        return
    spec.gaps = ()
    spec.reduce_scatter = True
    if spec.keep_unsharded_between and spec.reshard_emulation is None:
        spec.reshard_emulation = "unshard_after_forward"
        spec._note("reshard_emulated")
    dp_axes: tuple[Any, ...] = (
        spec.mesh_dim_names if spec.mesh_dim_names else tuple(range(spec.ndim))
    )
    parameter_placements = tuple(
        ("replicate", None) if axis.kind == "replicate" else ("shard", 0)
        for axis in spec.axis_placements
    )
    # Native HSDP: leave the outer Partial for Megatron's separate outer all-reduce.
    gradient_placements = (
        (("partial", "avg"), parameter_placements[-1]) if spec.ndim == 2 else parameter_placements
    )
    precision = spec.mp_policy.megatron_fields() if spec.mp_policy is not None else {}
    spec.megatron_kwargs = {
        "mesh": spec.mesh,
        "placements": {
            "dp_axes": dp_axes,
            "parameter": parameter_placements,
            "gradient": gradient_placements,
            "optimizer": parameter_placements,
        },
        "mixed_precision_policy": precision,
        "grad_scale": spec.grad_scale,
    }


def _collect_param_shards(
    module: Any, shard_placement_fn: Callable[[Any], Any] | None, ignored_ids: frozenset[int]
) -> tuple[ParamShard, ...]:
    owned = _descendant_managed_ids(module)
    shards: list[ParamShard] = []
    for name, param in _named_parameters(module):
        if id(param) in owned or id(param) in ignored_ids:
            continue
        placement = None if shard_placement_fn is None else shard_placement_fn(param)
        shape = _tensor_shape(param)
        if placement is None:
            shards.append(
                ParamShard(name=name, dim=0, defaulted=True, param_id=id(param), shape=shape)
            )
            continue
        dim = getattr(placement, "dim", None)
        if dim is None:
            raise TypeError(
                "shard_placement_fn must return None or a Shard-like object with .dim, "
                f"got {placement!r}."
            )
        shards.append(
            ParamShard(name=name, dim=int(dim), defaulted=False, param_id=id(param), shape=shape)
        )
    return tuple(shards)


def _descendant_managed_ids(module: Any) -> set[int]:
    owned: set[int] = set()
    for sub in _walk(module):
        if sub is module:
            continue
        spec = getattr(sub, _SPEC_ATTR, None)
        if isinstance(spec, FullyShardSpec):
            owned.update(spec.managed_param_ids)
    return owned


def _axis_placements(ndim: int, names: tuple[str, ...] | None) -> tuple[AxisPlacement, ...]:
    placements = []
    for axis in range(ndim):
        name = names[axis] if names is not None else None
        if axis == ndim - 1:
            placements.append(AxisPlacement(axis=axis, name=name, kind="shard", dim=0))
        else:
            placements.append(AxisPlacement(axis=axis, name=name, kind="replicate", dim=None))
    return tuple(placements)


def _uniform_dim(shards: tuple[ParamShard, ...]) -> int | None:
    if not shards:
        return None
    dims = {item.dim for item in shards}
    if len(dims) != 1:
        return None
    return next(iter(dims))


def _mesh_shape(mesh: Any) -> tuple[int, tuple[str, ...] | None]:
    names = getattr(mesh, "mesh_dim_names", None)
    if names is not None:
        names_t = tuple(names)
        return len(names_t), names_t
    ndim = getattr(mesh, "ndim", None)
    if ndim is None:
        raise TypeError("mesh must provide mesh_dim_names or ndim.")
    return int(ndim), None


def _attach(module: Any) -> None:
    cls = type(module)
    marked = _CLASS_CACHE.get(cls)
    if marked is None:
        marked = type(f"MfsdpFSDP2_{cls.__name__}", (FSDPModule, cls), {})
        _CLASS_CACHE[cls] = marked
    module.__class__ = marked


def _children(module: Any) -> Iterable[Any]:
    children = getattr(module, "children", None)
    if children is None:
        return ()
    return children()


def _walk(module: Any) -> Iterable[Any]:
    modules = getattr(module, "modules", None)
    if modules is not None:
        yield from modules()
        return
    yield module
    for child in _children(module):
        yield from _walk(child)


def _named_parameters(module: Any) -> Iterable[tuple[str, Any]]:
    named = getattr(module, "named_parameters", None)
    if named is None:
        raise TypeError("fully_shard requires module.named_parameters().")
    return named()


def _tensor_shape(param: Any) -> tuple[int, ...] | None:
    shape = getattr(param, "shape", None)
    if shape is None:
        return None
    try:
        return tuple(int(item) for item in shape)
    except (TypeError, ValueError):
        return None


def _stash_ignored(
    module: Any, ignored_ids: frozenset[int]
) -> list[tuple[dict[str, Any], str, Any]]:
    stashed: list[tuple[dict[str, Any], str, Any]] = []
    if not ignored_ids:
        return stashed
    for sub in _walk(module):
        params = getattr(sub, "_parameters", None)
        if not isinstance(params, dict):
            continue
        for name in list(params):
            param = params[name]
            if param is not None and id(param) in ignored_ids:
                stashed.append((params, name, param))
                del params[name]
    return stashed


def _restore_ignored(stashed: list[tuple[dict[str, Any], str, Any]]) -> None:
    for params, name, param in stashed:
        params[name] = param
