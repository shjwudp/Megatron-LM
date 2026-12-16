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

"""FSDP2 ``MixedPrecisionPolicy`` fields mapped onto Megatron-FSDP v2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class MixedPrecisionPolicy:
    """Same constructor as torch FSDP2's policy.

    Megatron-FSDP's dataclass is a different type (``main_params_dtype``,
    ``main_grads_dtype``, ``grad_comm_dtype``). This shim keeps the FSDP2
    field names and maps them:

    * ``param_dtype`` is applied as the compute cast by this package.
      It is not written to ``main_params_dtype`` (the FP32 optimizer master).
    * ``reduce_dtype`` maps to ``main_grads_dtype`` and ``grad_comm_dtype``.
    * ``output_dtype`` / ``cast_forward_inputs`` are implemented by forward hooks.
    """

    param_dtype: Any = None
    reduce_dtype: Any = None
    output_dtype: Any = None
    cast_forward_inputs: bool = True

    def megatron_fields(self) -> dict[str, Any]:
        """Fields that exist on ``megatron_fsdp.MixedPrecisionPolicy``."""

        if self.reduce_dtype is None:
            return {}
        return {"main_grads_dtype": self.reduce_dtype, "grad_comm_dtype": self.reduce_dtype}
