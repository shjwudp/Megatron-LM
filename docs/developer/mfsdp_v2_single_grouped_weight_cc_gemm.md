# Single-grouped MoE expert weights for TE CC_GGEMM under Megatron-FSDP v2

Status: **draft / RFC**. This note accompanies an experimental
`GroupedParameterLayout` prototype and describes how a single-grouped MoE
expert weight should be stored, sharded and fed to Transformer Engine's
CC_GGEMM (the EP-overlapped grouped GEMM, `ops.fused.moe_overlap.FusedMoE`).

## Context

Weekly discussion (Zhongbo Zhu):

> if kernel-level EP overlapping, no need for multiple microbatches.
> Requires single-grouped weight [E, h_in, h_out]. FSDP*EP <= E.
> E, [h_in, h_out] shim

Transformer Engine's `FusedMoE` (NVIDIA/TransformerEngine#3906) fuses
`MoeDispatch -> GroupedLinear -> ScaledSwiGLU -> GroupedLinear -> MoeCombine`
and overlaps the NCCL EP dispatch with FC1 and the combine with FC2, forward
and backward. It requires both `GroupedLinear` ops to use
`single_grouped_weight=True`: the weights are one grouped `[E, out, in]`
tensor per layer, not one parameter per expert.

VeOmni's Qwen3.5-MoE experts already store weights that way:
`gate_up_proj` `[E, 2I, H]` and `down_proj` `[E, H, I]` (i.e. TE's
`[E, out, in]` orientation), one `nn.Parameter` per layer. The open question
is how the *sharded* form of that single grouped weight should look in
Megatron-FSDP v2 for the CC_GGEMM path.

## What the VeOmni FSDP2 adapter does today

The dense + HSDP shim (`experimental/mfsdp_fsdp2/`, draft PRs #193 / #194)
maps torch FSDP2 calls onto `megatron_fsdp.experimental.fully_shard`.

- With `expert_fsdp_shard_dim: 1` (used by the Qwen3.6 run), the shim turns
  each expert `Shard(1)` request into a `Shard(0)` over a flattened leading
  axis: `[E, O, I] -> [E*O, I]`. After the all-gather, `ExpertWeightShim`
  returns a zero-copy `view(E, O, I)` at the expert-kernel call boundary.
  Megatron-FSDP and the optimizer see one dense 2-D parameter.
- With `expert_fsdp_shard_dim: 0`, VeOmni requests **whole-expert shards**
  (`Shard(0)` on the 3-D `[E, O, I]` parameter). The gathered weight is
  already `[E_local, O, I]`; no view is needed. `whole_expert_shard0()` in
  the shim reports this placement.

What is missing for CC_GGEMM is not the flat-2-D storage trick itself — it
is the fact that TE's `FusedMoE` wants its weight to be a TE
`GroupedTensor` parameter, and that its grouped GEMM sees a
**whole-expert** `[E_local, out, in]` tensor.

## TE CC_GGEMM requirements

From `ops/fused/moe_overlap.py`, `ops/fused/grouped_mlp.py` and
`ops/basic/grouped_linear.py` (TE #3906):

| Requirement | Qwen3.6-35B-A3B |
|---|---|
| `GroupedLinear(single_grouped_weight=True, use_grouped_tensor=True)` on both FC1 and FC2 | weights are already grouped; need `GroupedTensor` leaf |
| weight is a TE `GroupedTensor`, logical `[num_groups, out_features, in_features]`; kernels read `weight.rowwise_data.view(num_groups, out, in)` | `gate_up_proj` `[E, 1024, 2048]`, `down_proj` `[E, 2048, 512]` match `[E, out, in]` directly |
| `num_groups == EpConfig.num_local_experts` | E=256, EP=2 -> 128 |
| BF16 weights, no bias, SwiGLU, `glu_interleave_size` in {32, None} | BF16, no bias, SiLU gate-then-up -> `glu_interleave_size=None` |
| `hidden_dim % 256 == 0`; `ffn_hidden_size % 64 == 0` (None layout: `% 128 == 0`) | 2048 % 256 == 0; 512 % 128 == 0 |
| `EpConfig.alignment == 256`; NCCL EP >= 0.3.0; SM10.0/10.3/10.7 | GB200 (SM10.0) |
| `NVTE_ENABLE_CUTEDSL_BACKEND=1`, `NVTE_WITH_CUTEDSL=1`, `NVTE_MOE_OVERLAP=<CuTeDSL EP-GEMM kernel tree>`, cuDNN frontend >= 1.35.1 | needs a qualified image |

The low-level bindings (`tex.ep_dispatch_gemm_fwd/bwd`,
`tex.ep_combine_gemm_*`) themselves accept a plain contiguous BF16
`[E, out, in]` tensor (`weight_operand` checks
`[experts, 2 * ffn, hidden]`); the `GroupedTensor` requirement comes from
the Python `FusedMoE` front end.

## Proposed path

### 1. Whole-expert sharding: `FSDP * EP <= E`

Use `expert_fsdp_shard_dim: 0` (whole-expert shards, `Shard(0)` on the
expert axis) rather than the flattened `Shard(1)` path, and require
`E % (EP * FSDP) == 0` so every shard holds complete experts. For Qwen3.6:
`256 / (2 * 4) = 32` experts per rank. After the EP slice and the FSDP
all-gather the local weight is `[E/EP, out, in] = [128, out, in]`, which is
exactly the `num_groups == num_local_experts` that TE expects.

The current `Shard(1)` flatten can split an expert across ranks (and does
for some shapes). A partial expert is meaningful for elementwise AdamW, but
CC_GGEMM's `num_groups` is a whole-expert count, so the CC_GGEMM path needs
expert-aligned shards.

### 2. TE `GroupedTensor` parameter and the M-FSDP storage mapping

The prototype in this PR (`experimental/grouped_parameter.py` plus the
`parameter_group.py` hooks) handles a TE `GroupedTensor` parameter whose
underlying storage is one dense, row-shardable tensor:

- `GroupedParameterLayout.from_parameter(parameter)` records `(num_experts,
  expert_shape)`; `storage_shape` is `[E * O, I]`.
- `parameter_storage_shape/view` let the layout builder and initial copy see
  the 2-D storage instead of the grouped leaf.
- After an all-gather, `layout.bind(parameter, gathered_storage)` rebinds the
  existing leaf: `rowwise_data = gathered_storage.view(-1)` and
  `quantized_tensors = None` (cached member views are rebuilt lazily). The
  autograd leaf stays the same object.
- Gradient packing uses `layout.storage_view(grad)` before the
  reduce-scatter; `shard_slices(start, numel)` maps a flat interval back to
  `(expert_index, expert_offset, shard_offset, numel)` so partial and empty
  shards are describable.

For CC_GGEMM this mapping is what turns "a TE grouped leaf parameter" into
"one dense `[E*O, I]` M-FSDP parameter"; at the kernel boundary,
`weight.rowwise_data.view(E_local, O, I)` is the single-grouped weight view.

### 3. Compute boundary

- For VeOmni's `fused_triton` MoE path, `ExpertWeightShim` returns a plain
  `[E, O, I]` view of the gathered buffer.
- For TE `FusedMoE`, the object has to be the `GroupedTensor` leaf itself
  (rebound via `bind()`), because `_bf16_packed_weight` checks
  `isinstance(weight, GroupedTensor)` and reads `rowwise_data`.
- If instead the `tex.ep_*_gemm_*` C bindings are called directly, a plain
  `[E_local, O, I]` BF16 view (the `ExpertWeightShim` output) is accepted by
  `weight_operand`. This avoids the `GroupedTensor` wrapper at the cost of
  driving the EP buffer and dispatch/combine schedule ourselves.

### 4. EP dispatch / combine

CC_GGEMM's overlap comes with TE's `MoeDispatch` / `MoeCombine` ops and an
`EpBuffer` created from `EpConfig(num_local_experts=E/EP, alignment=256,
...)`, on top of NCCL EP. VeOmni currently routes locally for
`fused_triton` (`moe_scatter` / `moe_gather`); replacing that with the TE
op stack (or directly driving `tex.ep_*_gemm_*`) is the main integration
work, separate from the weight-storage mapping described here.

### 5. Validation plan

1. **GroupedLinear, no overlap** (done on 4xGB300, 2026-12-02): a real TE
   `GroupedTensor` parameter sharded by the prototype through M-FSDP v2,
   with ordinary AdamW, against an unsharded discrete-weight TE reference.
   Max relative L2 across all ranks: output 0, input gradient 0, reduced
   weight gradient 3.9e-10, FP32 master weight 9.1e-11; checkpoint
   next-step replay bit exact; leaf parameters 6 -> 2. The focused unit test
   (`tests/unit_tests/distributed/mfsdp_v2/test_grouped_parameter.py`) also
   passed.
2. **FusedMoE / CC_GGEMM overlap**: not yet run. The image used in the
   previous run had no `transformer_engine.pytorch.ops.fused.moe_overlap`
   and no `NVTE_MOE_OVERLAP` kernel tree; a qualified image (TE #3906 stack,
   cuDNN frontend >= 1.35.1, NCCL EP >= 0.3.0, CuTeDSL kernels) is needed
   first.
3. **Qwen3.6 full model**: after 2, compare a Qwen3.6 expert layer against
   the existing `fused_triton` arm. The config already matches the static
   checks in the table above.

## Evidence from the storage-mapping prototype

- `experimental` TE GroupedLinear path (`single_grouped_weight=True`,
  `use_grouped_tensor=True`), four GB300 GPUs, BF16 compute / FP32 main
  weights, five iterations, changing token splits including an empty expert
  per microbatch.
- Storage contract: logical `[E, O, I]`; FSDP shards the underlying storage
  as `[E*O, I]`. Experts may be split across rank boundaries; the mapping
  records each intersection.
- Scope that remains unverified here: full MCore model/optimizer wrapper,
  EP routing, CC_GGEMM overlap kernels, quantized primary weights, CPU
  offload, CUDA graphs, checkpoint format conversion.

## Open questions

- Should the CC_GGEMM integration use TE's `FusedMoE` op end to end (needs
  `GroupedTensor` and the `EpConfig`/`EpBuffer` machinery), or call the
  `tex.ep_*_gemm_*` bindings directly on the `ExpertWeightShim` view?
- Where should `FSDP*EP <= E` and the expert-alignment check be enforced
  (VeOmni plan validation, or Megatron-FSDP's grouped layout)?
- Which layer owns the TE `GroupedTensor` parameter for VeOmni's Qwen
  experts, and how is it checkpointed (the single `weight` key vs per-expert
  `weight{i}` keys)?
- Is MXFP8 (`MXFP8BlockScaling`) required for the first CC_GGEMM landing, or
  is BF16 enough?
- EP routing: can VeOmni's router outputs be handed to TE's `MoeDispatch`
  without changing the model code?
