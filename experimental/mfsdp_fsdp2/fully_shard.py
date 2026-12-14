"""``fully_shard(module, mesh=, reshard_after_forward=, mp_policy=, shard_placement_fn=)``.

Records the FSDP2 contract and, at ``finalize`` (VeOmni's root call, which
omits ``reshard_after_forward``), calls Megatron-FSDP v2
``experimental.fully_shard``. Parameters are used as they are. A local tensor
left after VeOmni drops the EP mesh is enough.

``Shard(1)`` flattens dims 0 and 1 and sends ``Shard(0)`` on that flat axis.
Backend-owned replacement parameters stay flat; the expert call site can
recover its logical shape after all-gather using ``ExpertWeightShim``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

from . import emulation
from .backend import load_backend
from .megatron_patch import schedule_policy_supports_reshard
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
    """One mesh axis. FSDP2 shards the last axis and replicates the earlier ones."""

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


@dataclass(frozen=True)
class Shard1Flat:
    """One ``Shard(1)`` parameter mapped through a flattened leading axis.

    ``original_shape`` is what VeOmni placed. ``flat_shape`` is what Megatron
    sees for the duration of ``experimental.fully_shard``.
    """

    name: str
    param_id: int
    original_shape: tuple[int, ...]
    flat_shape: tuple[int, ...]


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
        offload_policy: Any,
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
        self.ignored_unsharded = bool(ignored_param_ids)
        self.offload_policy = offload_policy
        self.offload_mode = None if offload_policy is None else "train_in_place"
        self.offload_pin_memory = (
            None if offload_policy is None else getattr(offload_policy, "pin_memory", None)
        )
        self.gaps: tuple[str, ...] = ()
        self.notes: tuple[str, ...] = ()
        self.megatron_kwargs: dict[str, Any] | None = None
        self.backend = "stub"
        self.dispatched = False
        self.finalize_reached = False
        self.cuda_required = False
        self.mesh_plan = "replicate_then_shard" if ndim > 1 else "shard"
        self.replicate_allreduce_groups: tuple[Any, ...] = ()
        self.optimizer_state: str | None = None
        self.replicate_allreduce_hook: Callable[..., Any] | None = None
        self.grad_scale = 1.0
        self.gradient_divide_factor: float | None = None
        self.grad_scale_rule = "default_mesh_average"
        self.withheld_param_ids: frozenset[int] = frozenset()
        self.shard1_flats: tuple[Shard1Flat, ...] = ()
        self.force_sum_reduction = False
        self.matches_sum_then_divide = False
        self.keep_unsharded_between = False
        self.reduce_scatter = False
        self.reshard_emulation: str | None = None
        self.forward_prefetch_modules: tuple[Any, ...] = ()
        self.backward_prefetch_modules: tuple[Any, ...] = ()
        self.prefetch = "default_schedule_policy"
        self.compute_dtype = None if mp_policy is None else mp_policy.param_dtype
        self.precision_hooks_installed = False
        self.unshard_hook_installed = False
        self.pre_forward: Callable[..., Any] | None = None
        self.post_forward: Callable[..., Any] | None = None
        self.unshard_hook: Callable[..., Any] | None = None
        self.held_unsharded_after_forward = False
        self.whole_expert_shard0 = False
        if self.offload_mode == "train_in_place":
            self._note("offload_train_in_place")
            self._note("offload_api_cannot_move_weights")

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

    The Megatron call itself runs from ``finalize``. VeOmni omits
    ``reshard_after_forward`` on the root, and that call finalizes, after the
    EP ``set_gradient_divide_factor`` setters have run.
    """

    if mesh is None:
        raise TypeError("fully_shard requires mesh=; this shim does not build a default mesh.")
    if isinstance(module, FSDPModule):
        raise ValueError("module is already fully_shard'd")
    if reshard_after_forward is not None and not isinstance(reshard_after_forward, bool):
        raise TypeError(
            "reshard_after_forward must be True, False, or omitted (None), "
            f"got {reshard_after_forward!r}."
        )
    if mp_policy is not None and not isinstance(mp_policy, MixedPrecisionPolicy):
        raise TypeError(
            "mp_policy must be mfsdp_fsdp2.MixedPrecisionPolicy or omitted, "
            f"got {type(mp_policy).__name__}."
        )

    ignored_ids = frozenset(id(param) for param in (ignored_params or ()))
    ndim, names = _mesh_shape(mesh)
    param_shards = _collect_param_shards(module, shard_placement_fn, ignored_ids)
    spec = FullyShardSpec(
        mesh=mesh,
        mesh_dim_names=names,
        ndim=ndim,
        reshard_after_forward=reshard_after_forward,
        mp_policy=mp_policy,
        param_shards=param_shards,
        axis_placements=_axis_placements(ndim, names, _uniform_dim(param_shards)),
        ignored_param_ids=ignored_ids,
        offload_policy=offload_policy,
    )
    _refresh(spec)
    _attach(module)
    setattr(module, _SPEC_ATTR, spec)
    _REGISTERED.append(module)
    # The backend builds its compute buffers from the parameter dtypes at dispatch.
    _wire_runtime(module, spec, register_unshard=False)
    if reshard_after_forward is None:
        finalize()
    return module


def fully_shard_spec(module: Any) -> FullyShardSpec:
    spec = getattr(module, _SPEC_ATTR, None)
    if not isinstance(spec, FullyShardSpec):
        raise LookupError("module has not been passed to mfsdp_fsdp2.fully_shard")
    return spec


def megatron_fully_shard_kwargs(module: Any) -> dict[str, Any] | None:
    """Arguments for ``experimental.fully_shard``, or ``None`` when nothing is sent.

    ``Shard(0)`` is sent as ``Shard(0)``. A ``Shard(1)`` whose dims 0 and 1 can
    be flattened is sent as ``Shard(0)`` on that flat axis (see
    ``spec.shard1_flats``). Any other dim, or a ``Shard(1)`` that cannot be
    flattened, is withheld. A call that still has a sendable parameter is
    returned here; dispatch then raises. A call with nothing sendable returns
    ``None``.

    For native 2D HSDP, parameter and optimizer placements are
    ``(Replicate, Shard(0))``. The gradient placement is ``(Partial("avg"), Shard(0))``
    so Megatron reduce-scatters the inner axis before averaging across the outer axis.

    ``reshard_after_forward=False`` is not an argument of that function. It is
    ``spec.reshard_emulation`` plus a still-on reduce-scatter. ``grad_scale``
    is included. ``schedule_policy`` is added at dispatch only when the
    Megatron dataclass has grown ``reshard_after_forward``.
    """

    return fully_shard_spec(module).megatron_kwargs


def finalize() -> None:
    """Resolve an omitted reshard flag, dispatch every module, close the context.

    Safe to call twice. Dispatch order is registration order, which is
    VeOmni's bottom-up wrap order.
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


def apply_gradient_divide_factor(module: Any, factor: float) -> None:
    spec = fully_shard_spec(module)
    scale, rule = emulation.grad_scale_for(spec.mesh, float(factor))
    spec.gradient_divide_factor = float(factor)
    spec.grad_scale_rule = rule
    if scale is None:
        spec.grad_scale = 1.0
        spec.matches_sum_then_divide = False
        _refresh(spec)
        raise ValueError(
            "gradient divide factor needs the mesh size; "
            "grad_scale is mesh_numel/factor when the mesh reports a size."
        )
    spec.grad_scale = scale
    spec.matches_sum_then_divide = True
    _refresh(spec)


def apply_force_sum(module: Any, enable: bool = True) -> None:
    """Record SUM + local divide without dividing a second time.

    ``grad_scale`` is already the conversion from Megatron's mesh average to
    ``sum / factor`` when the mesh reports a size. Turning the flag on does
    not change ``grad_scale``.
    """

    spec = fully_shard_spec(module)
    spec.force_sum_reduction = bool(enable)
    if spec.gradient_divide_factor is not None:
        spec.matches_sum_then_divide = spec.grad_scale_rule == "mesh_over_factor"
    spec._note("force_sum_uses_grad_scale")


def record_prefetch(module: Any, modules: Any, direction: str) -> None:
    """Keep VeOmni's module list, but do not rewrite ``SchedulePolicy``.

    ``forward_prefetch_size`` is an element budget. It cannot encode
    attn / gate / experts order, so the manual list is not forwarded.
    Megatron's default one-successor prefetch is unchanged. The overlap
    VeOmni scheduled by hand is left on the table.
    """

    spec = fully_shard_spec(module)
    recorded = tuple(modules)
    if direction == "forward":
        spec.forward_prefetch_modules = recorded
    else:
        spec.backward_prefetch_modules = recorded
    spec.prefetch = "noop_order_not_preserved"
    spec._note("prefetch_overlap_left_on_the_table")


def _wire_runtime(module: Any, spec: FullyShardSpec, *, register_unshard: bool) -> None:
    for _name, param in _named_parameters(module):
        if id(param) not in spec.managed_param_ids or spec.compute_dtype is None:
            continue
        emulation.cast_param(param, spec.compute_dtype)
    emulation.install_precision_hooks(module, spec)
    if (
        spec.keep_unsharded_between
        and spec.reshard_emulation != "schedule_policy.reshard_after_forward"
    ):
        emulation.install_unshard_hook(module, spec, register=register_unshard)


def _dispatch(module: Any, spec: FullyShardSpec) -> None:
    if spec.dispatched:
        return
    if spec.megatron_kwargs is None:
        if "shard_dim_unsupported" in spec.gaps:
            _raise_unsupported_shard_dim(spec, _nonzero_param_dims(spec))
        return
    backend = load_backend()
    if backend is None:
        if spec.withheld_param_ids:
            _raise_unsupported_shard_dim(spec, _nonzero_param_dims(spec))
        return
    if _SESSION.closed:
        raise RuntimeError(
            "Megatron fully_shard_context is already finalized. "
            "VeOmni omits reshard_after_forward only on the root, which must be the last fully_shard."
        )
    if not _SESSION.entered:
        try:
            context = backend.fsdp_context_cls()
        except Exception as exc:
            spec.cuda_required = True
            spec._note(f"fsdp_context:{type(exc).__name__}")
            return
        _SESSION.context_manager = backend.fully_shard_context(context)
        _SESSION.context_manager.__enter__()
        _SESSION.entered = True

    kwargs = spec.megatron_kwargs
    placement_plan = kwargs["placements"]
    placement_tuples = placement_plan["parameter"]
    schedule, patched = _schedule(backend, spec)
    if patched:
        spec.reshard_emulation = "schedule_policy.reshard_after_forward"
    call_kwargs = {
        "mesh": kwargs["mesh"],
        "placements": _dispatch_placements(backend, **placement_plan),
        "mixed_precision_policy": backend.mixed_precision_cls(**kwargs["mixed_precision_policy"]),
        "grad_scale": spec.grad_scale,
    }
    if schedule is not None:
        call_kwargs["schedule_policy"] = schedule

    stashed = _stash_ignored(module, spec.ignored_param_ids | spec.withheld_param_ids)
    try:
        _apply_shard1_flats(module, spec)
        try:
            try:
                backend.fully_shard(module, **call_kwargs)
                # Native HSDP already averages across DP-outer during gradient
                # finalization. Do not install the fallback replicate all-reduce.
                spec.mesh_plan = "replicate_then_shard" if spec.ndim > 1 else "shard"
            except NotImplementedError as exc:
                bad_dims = _nonzero_shard_dims(placement_tuples)
                if bad_dims and _is_dim0_only_error(exc):
                    # This commit raises that error for Shard(dim != 0). A last-axis
                    # retry would pass the same dim and raise it again.
                    _raise_unsupported_shard_dim(spec, bad_dims, exc)
                if spec.ndim == 1:
                    raise
                submesh = _last_axis_mesh(spec.mesh, spec.mesh_dim_names)
                if submesh is None:
                    raise
                shard_only = placement_tuples[-1:]
                last_name = spec.mesh_dim_names[-1] if spec.mesh_dim_names else 0
                call_kwargs["mesh"] = submesh
                call_kwargs["placements"] = _dispatch_placements(
                    backend,
                    dp_axes=(last_name,),
                    parameter=shard_only,
                    gradient=placement_plan["gradient"][-1:],
                    optimizer=placement_plan["optimizer"][-1:],
                )
                try:
                    backend.fully_shard(module, **call_kwargs)
                except NotImplementedError as retry_exc:
                    retry_dims = _nonzero_shard_dims(shard_only)
                    if retry_dims and _is_dim0_only_error(retry_exc):
                        _raise_unsupported_shard_dim(spec, retry_dims, retry_exc)
                    raise
                # A backend that rejects 2D but accepts this shard dim, including dim != 0.
                emulation.apply_emulated_last_axis(module, spec)
        finally:
            _restore_shard1_flats(module, spec)
    finally:
        _restore_ignored(stashed)
    spec.backend = "megatron"
    spec.dispatched = True
    if spec.withheld_param_ids:
        _raise_unsupported_shard_dim(spec, _withheld_dims(spec))


def _nonzero_shard_dims(tuples: tuple[tuple[str, int | None], ...]) -> tuple[int, ...]:
    return tuple(int(dim) for kind, dim in tuples if kind == "shard" and dim not in (None, 0))


def _nonzero_param_dims(spec: FullyShardSpec) -> tuple[int, ...]:
    return tuple(dict.fromkeys(item.dim for item in spec.param_shards if item.dim != 0))


def _withheld_dims(spec: FullyShardSpec) -> tuple[int, ...]:
    return tuple(
        dict.fromkeys(
            item.dim for item in spec.param_shards if item.param_id in spec.withheld_param_ids
        )
    )


def _is_dim0_only_error(exc: BaseException) -> bool:
    return "only dim-0 Shard placements" in str(exc)


def _raise_unsupported_shard_dim(
    spec: FullyShardSpec, dims: tuple[int, ...], exc: BaseException | None = None
) -> None:
    spec.gaps = ("shard_dim_unsupported",)
    shown = str(dims[0]) if len(dims) == 1 else ", ".join(str(dim) for dim in dims)
    if spec.dispatched and spec.withheld_param_ids:
        message = (
            f"shard dim {shown} is not supported; those parameters were left unsharded. "
            "experimental.fully_shard was called for the Shard(0) parameters only."
        )
    else:
        message = (
            f"shard dim {shown} is not supported; experimental.fully_shard accepts only Shard(0)."
        )
    if exc is None:
        raise ValueError(message)
    raise ValueError(message) from exc


def _schedule(backend: Any, spec: FullyShardSpec) -> tuple[Any, bool]:
    cls = getattr(backend, "schedule_policy_cls", None)
    if cls is None:
        return None, False
    if spec.keep_unsharded_between and schedule_policy_supports_reshard(cls):
        return cls(reshard_after_forward=False), True
    return cls(), False


def _dispatch_placements(
    backend: Any,
    *,
    dp_axes: tuple[Any, ...],
    parameter: tuple[tuple[str, int | None], ...],
    gradient: tuple[tuple[str, int | str | None], ...],
    optimizer: tuple[tuple[str, int | None], ...],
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

    return backend.placements_cls(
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
    group = emulation.shard_group_size(spec.mesh, spec.ndim, spec.mesh_dim_names)
    dim0: list[ParamShard] = []
    flats: list[Shard1Flat] = []
    blocked: list[ParamShard] = []
    for item in spec.param_shards:
        if item.dim == 0:
            dim0.append(item)
            continue
        flat = _shard1_flat(item, group) if item.dim == 1 else None
        if flat is None:
            blocked.append(item)
        else:
            flats.append(flat)
    spec.shard1_flats = tuple(flats)
    spec.withheld_param_ids = frozenset(item.param_id for item in blocked)
    spec.whole_expert_shard0 = bool(spec.param_shards) and all(
        item.dim == 0 and not item.defaulted for item in spec.param_shards
    )
    spec.keep_unsharded_between = spec.effective_reshard_after_forward is False
    if any(item.dim == 1 for item in blocked):
        spec._note("shard1_not_flattenable")
    if spec.grad_scale_rule == "mesh_size_required":
        spec.gaps = ("grad_scale_mesh_size_unknown",)
        spec.megatron_kwargs = None
        spec.reduce_scatter = False
        spec.shard1_flats = ()
        spec._note("grad_scale_needs_mesh_size")
        return
    if not spec.param_shards:
        spec.gaps = ()
        spec.megatron_kwargs = None
        spec.reduce_scatter = False
        spec.shard1_flats = ()
        spec._note("no_managed_params")
        return
    if not dim0 and not flats:
        spec.gaps = ("shard_dim_unsupported",) if blocked else ("per_parameter_shard_dim",)
        spec.megatron_kwargs = None
        spec.reduce_scatter = False
        spec.shard1_flats = ()
        if blocked:
            spec._note("no_shard0_subset")
        return
    spec.gaps = ()
    spec.reduce_scatter = True
    if flats:
        spec._note("shard1_flattened")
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
    # DBuffer only changes one placement axis per reduction. On native HSDP,
    # leave DP-outer Partial for Megatron's separate outer all-reduce.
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


def _shard1_flat(item: ParamShard, group: int | None) -> Shard1Flat | None:
    """Flatten dims 0 and 1 when the shard group divides dim 1.

    Dim 0 is the expert axis and is often 1, so it does not have to be
    divisible by the group. An unknown group, rank below 2, or a dim 1 the
    group does not divide returns ``None`` and must not be packed on raw dim 0.
    """

    shape = item.shape
    if shape is None or len(shape) < 2 or group is None or group <= 0:
        return None
    dim0, dim1 = shape[0], shape[1]
    if dim0 <= 0 or dim1 <= 0 or dim1 % group != 0 or (dim0 * dim1) % group != 0:
        return None
    return Shard1Flat(
        name=item.name,
        param_id=item.param_id,
        original_shape=shape,
        flat_shape=(dim0 * dim1, *shape[2:]),
    )


def _apply_shard1_flats(module: Any, spec: FullyShardSpec) -> None:
    if not spec.shard1_flats:
        return
    by_id = {id(param): param for _name, param in _named_parameters(module)}
    for flat in spec.shard1_flats:
        param = by_id.get(flat.param_id)
        if param is not None:
            _assign_shape(param, flat.flat_shape)


def _restore_shard1_flats(module: Any, spec: FullyShardSpec) -> None:
    if not spec.shard1_flats:
        return
    by_id = {id(param): param for _name, param in _named_parameters(module)}
    for flat in spec.shard1_flats:
        param = by_id.get(flat.param_id)
        # Never reshape a replacement: Megatron's optimizer parameter and
        # gradient buffer must agree on the flat global DTensor shape.
        if param is None or callable(getattr(type(param), "to_local", None)):
            continue
        current = _tensor_shape(param)
        _assign_shape(param, _unflattened_shape(current, flat.original_shape, flat.flat_shape))


def _unflattened_shape(
    current: tuple[int, ...] | None, original: tuple[int, ...], flat: tuple[int, ...]
) -> tuple[int, ...]:
    """Original rank around the packed parameter.

    An untouched flat tensor (the CPU stand-in that does not shrink storage)
    goes back to ``original``. A leading dim Megatron has already split, with
    the same tail, is viewed as ``(dim0, local_flat / dim0, *rest)`` so dim 0
    stays the expert axis.
    """

    if current is None or current == flat or current == original:
        return original
    if (
        len(current) == len(flat)
        and current[1:] == flat[1:]
        and original[0] > 0
        and current[0] % original[0] == 0
    ):
        return (original[0], current[0] // original[0], *original[2:])
    return original


def _tensor_shape(param: Any) -> tuple[int, ...] | None:
    shape = getattr(param, "shape", None)
    if shape is None:
        return None
    try:
        return tuple(int(item) for item in shape)
    except (TypeError, ValueError):
        return None


def _assign_shape(param: Any, shape: tuple[int, ...]) -> None:
    data = param.data if hasattr(param, "data") else None
    for target in (data, param):
        if target is None:
            continue
        for method_name in ("view", "reshape"):
            method = getattr(target, method_name, None)
            if not callable(method):
                continue
            try:
                viewed = method(*shape)
            except (TypeError, ValueError, RuntimeError):
                continue
            if target is data:
                param.data = viewed
            return
    try:
        param.shape = shape
    except (AttributeError, TypeError):
        return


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


def _axis_placements(
    ndim: int, names: tuple[str, ...] | None, shard_dim: int | None
) -> tuple[AxisPlacement, ...]:
    placements = []
    for axis in range(ndim):
        name = names[axis] if names is not None else None
        if axis == ndim - 1:
            placements.append(AxisPlacement(axis=axis, name=name, kind="shard", dim=shard_dim))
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


def _last_axis_mesh(mesh: Any, names: tuple[str, ...] | None) -> Any:
    if not names or not hasattr(mesh, "__getitem__"):
        return None
    try:
        return mesh[names[-1]]
    except Exception:
        return None
