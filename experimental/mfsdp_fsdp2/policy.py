"""FSDP2 ``MixedPrecisionPolicy`` fields, mapped onto Megatron where they match."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class MixedPrecisionPolicy:
    """Same constructor VeOmni uses for ``torch.distributed._composable.fsdp``.

    Megatron-FSDP's dataclass is a different type (``main_params_dtype``,
    ``main_grads_dtype``, ``grad_comm_dtype``). This one is not a re-export:
    swapping the import has to keep ``param_dtype`` / ``reduce_dtype`` /
    ``output_dtype`` / ``cast_forward_inputs``.

    ``param_dtype`` is applied by this package as the compute cast. It is not
    written to ``main_params_dtype`` (that field is the FP32 optimizer master).
    ``reduce_dtype`` maps to ``main_grads_dtype`` and ``grad_comm_dtype``.
    ``output_dtype=None`` and ``cast_forward_inputs=True`` match FSDP2's
    defaults and are implemented by the forward hooks (a no-op cast when
    there is nothing to change).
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
