# Megatron-FSDP v2 adapter for PyTorch FSDP2 callers

This experimental adapter maps the per-module FSDP2 calls used by VeOmni to
`megatron_fsdp.experimental.fully_shard`. The validated source revisions are
Megatron-LM `6d5437d10c0019f8084974eb495f7d56f9fe0859` and VeOmni
`a3f4a5bbb017ea2782fa746d0d0f765de7a51603`.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the file map, per-file
responsibilities and the wrap -> finalize -> dispatch call flow.

## Using the adapter

From the Megatron-LM checkout, add the shim and the in-tree Megatron-FSDP
backend to the import path in your training environment.

```bash
export PYTHONPATH="$PWD/experimental:$PWD/megatron/core/distributed/fsdp/src${PYTHONPATH:+:$PYTHONPATH}"
```

Import `fully_shard`, `FSDPModule`, and `MixedPrecisionPolicy` from
`mfsdp_fsdp2` together. Supply the existing `DeviceMesh`. Wrap children first,
set any expert gradient divide factors, and then wrap the root. Omitting
`reshard_after_forward` on the root dispatches the registered modules. If
every call sets the option explicitly, call `finalize()` before constructing
the optimizer.

```python
from mfsdp_fsdp2 import fully_shard, fully_shard_spec

fully_shard(block, mesh=mesh, reshard_after_forward=True)
fully_shard(model, mesh=mesh)

for module in (block, model):
    spec = fully_shard_spec(module)
    if spec.param_shards and not spec.dispatched:
        raise RuntimeError(f"Could not shard {type(module).__name__}: {spec.notes}")
```

`fully_shard_spec` exposes each module's requested placements and dispatch
status. If the backend cannot load, the shim records the contract for
inspection and leaves `dispatched` false. Explicit FSDP2 prefetch lists are
recorded and the backend runs its own schedule.

## Shard layouts

- **Dense and HSDP.** The last mesh axis shards parameters. On the validated
  2D HSDP path, parameter and optimizer placements are
  `(Replicate(), Shard(0))`. Gradients use `(Partial("avg"), Shard(0))`.
- **Expert weights.** Apply EP first and run FSDP within one EP coordinate.
  For a supported `Shard(1)` request on `[expert, hidden, out]`, the adapter
  uses `Shard(0)` on `[expert * hidden, out]`. Each local shard contains a
  contiguous row range that can cross an expert boundary. After finalizing,
  bind the shape metadata with `ExpertWeightShim.from_shard_spec(spec, name)`.
  At the expert compute boundary, pass the current full weight to the shape
  adapter after all-gather. The view leaves optimizer weights and gradients
  in the flat layout. Native FSDP2 `Shard(1)` shards the hidden dimension of
  each expert. Compare the reconstructed logical tensors for parity.

## Validation scope

The adapter was exercised on GB200 with Dense and HSDP forward, gradients, and
one SGD step, and with Qwen3.5-MoE expert dispatch/combine over NCCL all-to-all.
The 8-GPU Qwen3.6-35B-A3B short run also used trainer-side expert and backward
hook integration. DCP checkpointing, Muon, FP8, CPU offload, and long-run
convergence remain unverified.

The contract and layout tests live under
`tests/unit_tests/distributed/mfsdp_v2/` (`test_fsdp2_shim_*.py`), use the
Python standard library and run without PyTorch or CUDA.

```bash
python3 -B -m unittest discover -s tests/unit_tests/distributed/mfsdp_v2 -p 'test_fsdp2_shim_*.py'
```
