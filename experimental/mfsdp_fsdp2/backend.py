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

"""Lazy import of the public Megatron-FSDP v2 composable ``fully_shard``."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from typing import Any

_MISSING = object()
_CACHED: Any = _MISSING


@dataclass(frozen=True)
class MegatronFSDPBackend:
    """Symbols actually found in the installed Megatron-FSDP v2 tree."""

    fully_shard: Any
    fully_shard_context: Any
    placements_cls: Any
    fsdp_context_cls: Any
    mixed_precision_cls: Any
    import_path: str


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


def load_backend() -> MegatronFSDPBackend | None:
    """Return the v2 composable API, or ``None`` when the package is not installed.

    ``FullyShardedDataParallelV2`` / ``fully_shard_model`` are deliberately not
    used: they need a Megatron ``TransformerConfig`` and a model-level mesh,
    while FSDP2 callers pass per-module ``mesh`` + ``Shard(dim)`` requests.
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
        )
    except AttributeError:
        _CACHED = None
        return None
    _CACHED = backend
    return backend


def _import_first(names: tuple[str, ...]) -> Any | None:
    for name in names:
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    return None
