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

"""Dense-only torch FSDP2-compatible entry points backed by Megatron-FSDP v2.

This is the small dense + HSDP subset of the VeOmni ``mfsdp_fsdp2`` shim,
prepared for upstream discussion. It maps per-module torch FSDP2 ``fully_shard``
calls to ``megatron_fsdp.experimental.fully_shard``.

Not included here: expert parallelism / ``Shard(1)`` flattening, gradient
divide factors, prefetch-list recording, and backend fallbacks.
"""

from .fully_shard import finalize, fully_shard, fully_shard_spec
from .module import FSDPModule
from .policy import MixedPrecisionPolicy

__all__ = [
    "FSDPModule",
    "MixedPrecisionPolicy",
    "finalize",
    "fully_shard",
    "fully_shard_spec",
]
