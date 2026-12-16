"""Lazy import of the public Megatron-FSDP v2 composable ``fully_shard``."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

_MISSING = object()
_CACHED: Any = _MISSING


@dataclass(frozen=True)
class MegatronFSDPBackend:
    """Symbols we actually found. Absent attributes stay unset; callers stub."""

    fully_shard: Any
    fully_shard_context: Any
    placements_cls: Any
    fsdp_context_cls: Any
    mixed_precision_cls: Any
    import_path: str
    schedule_policy_cls: Any = None


_FULLY_SHARD_CANDIDATES = (
    "megatron_fsdp.experimental.fully_shard",
    "megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.fully_shard",
)
_MIXED_PRECISION_CANDIDATES = (
    "megatron_fsdp.mixed_precision",
    "megatron.core.distributed.fsdp.src.megatron_fsdp.mixed_precision",
)
_CONTEXT_CANDIDATES = (
    "megatron_fsdp.experimental.context",
    "megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.context",
)
_SCHEDULE_CANDIDATES = (
    "megatron_fsdp.experimental.schedule_policy",
    "megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.schedule_policy",
)


def load_backend() -> MegatronFSDPBackend | None:
    """Return the v2 composable API, or ``None`` when the package is not installed.

    ``FullyShardedDataParallelV2`` and ``fully_shard_model`` are not loaded.
    The wrapper needs a Megatron ``TransformerConfig`` and one model-level
    mesh. ``fully_shard_model`` shards by ``fsdp_unit_modules`` and has no
    ``shard_placement_fn``. VeOmni's per-module ``mesh`` + ``Shard(dim)``
    calls line up with ``experimental.fully_shard`` instead.
    """

    global _CACHED
    if _CACHED is None:
        return None
    if _CACHED is not _MISSING:
        return _CACHED

    fully_shard_mod = _import_first(_FULLY_SHARD_CANDIDATES)
    precision_mod = _import_first(_MIXED_PRECISION_CANDIDATES)
    context_mod = _import_first(_CONTEXT_CANDIDATES)
    if fully_shard_mod is None or precision_mod is None or context_mod is None:
        _CACHED = None
        return None

    try:
        backend = MegatronFSDPBackend(
            fully_shard=fully_shard_mod.fully_shard,
            fully_shard_context=fully_shard_mod.fully_shard_context,
            placements_cls=fully_shard_mod.Placements,
            fsdp_context_cls=context_mod.FsdpContext,
            mixed_precision_cls=precision_mod.MixedPrecisionPolicy,
            import_path=fully_shard_mod.__name__,
            schedule_policy_cls=_schedule_policy_cls(),
        )
    except AttributeError:
        _CACHED = None
        return None
    _CACHED = backend
    return backend


def _schedule_policy_cls() -> Any:
    """Optional. A missing schedule module must not fail the backend load."""

    module = _import_first(_SCHEDULE_CANDIDATES)
    if module is None:
        return None
    return getattr(module, "SchedulePolicy", None)


def _import_first(names: tuple[str, ...]) -> Any | None:
    for name in names:
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    return None
