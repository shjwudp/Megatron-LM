# Dense-only torch FSDP2 compatibility shim for Megatron-FSDP v2

This is the minimal dense + HSDP subset of the VeOmni `mfsdp_fsdp2` adapter,
prepared as an upstream discussion candidate for NVIDIA/Megatron-LM.

It maps per-module torch FSDP2 calls to
`megatron_fsdp.experimental.fully_shard` (the M-FSDP v2 "composable" API).

**Scope:** dense parameters on a 1D `Shard(0)` mesh or a 2D HSDP mesh
(replicate x shard). **Not in scope:** expert parallelism / expert `Shard(1)`
flattening / `ExpertWeightShim`, gradient divide factors, prefetch scheduling.

## Using it

From a Megatron-LM checkout, add the experimental directory and the in-tree
M-FSDP backend source to the import path:

```bash
export PYTHONPATH="$PWD/experimental:$PWD/megatron/core/distributed/fsdp/src${PYTHONPATH:+:$PYTHONPATH}"
```

Then call it like torch FSDP2 (children first, root last):

```python
from mfsdp_fsdp2 import fully_shard, FSDPModule, MixedPrecisionPolicy, fully_shard_spec

fully_shard(block, mesh=mesh, reshard_after_forward=True)
fully_shard(model, mesh=mesh)          # omitting reshard_after_forward triggers finalize()

spec = fully_shard_spec(model)
assert spec.dispatched and spec.backend == "megatron"
assert tuple(spec.megatron_kwargs["placements"]["parameter"]) == (Shard(0),)
```

`fully_shard(model, ...)` with `reshard_after_forward` omitted behaves like
torch FSDP2: a root with no FSDP ancestor resolves to "keep unsharded" after
forward. If every call passes the flag explicitly, call `finalize()` before
building the optimizer.

## What it does

- **API names:** `fully_shard`, `FSDPModule`, `MixedPrecisionPolicy`,
  `finalize`, `fully_shard_spec`. Wrap order is child then parent; a parent skips
  parameters already owned by an FSDP child. Wrap is in place, no module copies.
- **Dense placement:** the last mesh axis is `Shard(0)`; earlier axes are
  `Replicate()`. Dispatch passes the placement tuple to
  `megatron_fsdp.experimental.fully_shard` (`Placements(dp_axes, parameter,
  gradient, optimizer)`).
- **HSDP:** a 2D mesh records `(Replicate(), Shard(0))` for parameters and the
  optimizer, and `(Partial("avg"), Shard(0))` for gradients, so the backend
  reduce-scatters the inner axis before averaging across the outer axis once.
- **Mixed precision:** `MixedPrecisionPolicy(param_dtype, reduce_dtype,
  output_dtype, cast_forward_inputs)` keeps FSDP2 field names. `param_dtype` is
  applied as the compute cast *before* backend dispatch and is not written to
  `main_params_dtype` (the FP32 optimizer master). `reduce_dtype` maps to
  `main_grads_dtype` / `grad_comm_dtype`; output/input casts are forward hooks.
- **`reshard_after_forward=False`:** the pinned backend always reshards after
  forward (its `SchedulePolicy` has no such field). The shim installs a
  post-forward `unshard()` hook, after the backend's own forward hook, without
  touching backward reduce-scatter. `reshard_after_forward=True` needs no emulation.
- **Diagnostics:** `fully_shard_spec(module)` reports `param_shards`,
  `axis_placements`, `megatron_kwargs`, `dispatched`, `backend`, `gaps`, `notes`.
  If the backend is missing the contract is still recorded, but
  `dispatched=False` — callers can check instead of silently assuming success.

## Not in this package (intentionally)

| Dropped piece | Why |
|---|---|
| expert `Shard(1)` -> flatten-contiguous `Shard(0)`, `ExpertWeightShim`, `checkpoint.py` | EP is the next stage; dense first keeps this PR reviewable |
| `set_gradient_divide_factor` / `set_force_sum_reduction_for_comms` | EP-specific scaling (`grad_scale = mesh_numel / factor`) |
| forward/backward prefetch list recording (`FSDPModule.set_modules_to_*`) | VeOmni schedules these lists; Megatron's policy cannot express them |
| `schedule_policy` `reshard_after_forward` detection (`megatron_patch.py`) | the pinned backend has no such field (unshard hook is used) |
| emulated last-axis HSDP fallback + replicate-gradient all-reduce | backend supports native 2D HSDP; fallback is for other versions |
| `offload_policy` handling | not supported; the API rejects it explicitly |

## Tests

```bash
PYTHONPATH="$PWD/experimental" python3 -B -m unittest discover -s experimental/mfsdp_fsdp2/tests
```

12 CPU-only contract tests (standard library; no torch/CUDA): placement tuples
for dense and HSDP, wrap order and child-parameter skipping, omitted-flag
finalize/reshard resolution, unshard hook ordering, `MixedPrecisionPolicy` field
mapping/casts, dispatch via a recording backend, ignored parameters, and
explicit rejection of `Shard(1)` / 3D mesh / offload.

## Validation status

CPU contract tests pass. The same logic was validated in the full VeOmni shim
on GB200 (Dense 2xGB200, HSDP 4xGB200; forward / loss / gradient / one SGD step
match eager and native FSDP2, HSDP grad max abs error 7.45e-9). **This trimmed
package has not itself been run on a GPU yet** — run the existing `smoke_cuda.py`
`dense` and `hsdp` cases with this package on the pinned Megatron revision
`6d5437d10c0019f8084974eb495f7d56f9fe0859` before opening an upstream PR.
