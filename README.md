# flashinfer-rs

Rust-first integration for calling precompiled FlashInfer kernels through TVM-FFI, without a C++ shim.

## Current Scope

- `gemma_rmsnorm` from `norm.so`
- `rmsnorm` (2D) and fused QK RMSNorm (3D) from `norm.so`
- MHA batched ragged/paged prefill (`batch_prefill_with_kv_cache`) via on-demand JIT-cache module loading
- MHA batched paged decode (`batch_decode_with_kv_cache`) via on-demand JIT-cache module loading
- Paged MLA attention with explicit planning and launch
- CUTLASS fused MoE (`fused_moe_{90,100,103,120}`) via on-demand JIT-cache module loading
- Paged KV append (`append_paged_kv_cache`) and paged MLA KV append (`append_paged_mla_kv_cache`) from `page.so`
- FP32 sampling, filtering, renormalization, masking, softmax, and chain speculative sampling kernels from `sampling.so`
- Deterministic radix top-k for F16, BF16, and F32 rows from `topk.so`
- TensorRT-LLM BF16 all-reduce, fused residual/RMSNorm, and Lamport initialization from `trtllm_comm.so`
- Dense SM120-family NVFP4 activation quantization, scale interleave, and CUTLASS GEMM
  (quantization uses the standard NVFP4 recipe and a non-inverted global multiplier)
- Pure Rust TVM-FFI ABI packing and dynamic loading
- Optional `cudarc` convenience wrappers

The provider wheels support Linux x86_64 and aarch64.

## Requirements

- NVIDIA GPU + CUDA runtime compatible with the selected wheel set
- `libcudart.so.13` available at runtime for the CUDA 13 wheel path
- `libnvrtc.so.13` available for CUTLASS fused MoE
- Rust toolchain (edition 2024)
- Network access for first runtime initialization on a cold cache

## Artifact Sources

TVM-FFI wheel source (`libtvm_ffi.so` lives inside this wheel):

- https://pypi.org/project/apache-tvm-ffi/
- https://pypi.org/simple/apache-tvm-ffi/

FlashInfer prebuilt JIT cache wheels:

- Stable CUDA 13.0 index: https://flashinfer.ai/whl/cu130/
- Stable wheel list: https://flashinfer.ai/whl/cu130/flashinfer-jit-cache/
- Nightly CUDA 13.0 index: https://flashinfer.ai/whl/nightly/cu130/
- Nightly wheel list: https://flashinfer.ai/whl/nightly/cu130/flashinfer-jit-cache/

At build time, this crate auto-detects and accepts CUDA 13.0 through 13.4. All
accepted versions select the same pinned `cu130` wheel family. The optional
`cudarc` wrappers require version 0.19.10 or later within 0.19.x, which provides
bindings through CUDA 13.4.

Also see FlashInfer installation docs:

- https://docs.flashinfer.ai/installation.html

## Pinned Wheels and Cache

`Cargo.toml` pins the wheels under `package.metadata.flashinfer_rs.pinned_wheels`.

- `flashinfer_jit_cache.cu130.<cpu>.<sm>` pins the v0.7.8 GPU provider wheels.
- `apache_tvm_ffi.cu130.<cpu>` pins TVM-FFI 0.1.16.

Build flow:

1. `build.rs` checks that the detected build-host CUDA version is 13.0 through 13.4, then selects the `cu130` wheel entries for the target architecture (`x86_64` or `aarch64`).
2. `build.rs` emits selected pinned wheel metadata (filename, URL, SHA256) into generated constants.

Runtime flow:

1. `prefetch_pinned_wheels` is the supported build/bootstrap entry point for materializing the pinned FlashInfer JIT-cache and TVM-FFI wheels before CUDA is initialized.
2. The writable primary cache stores downloaded fallback wheels, extracted `.so` files, and default cubins.
3. An optional read-only seed cache can provide Docker-baked wheels using the same `wheels/<sha256>-<filename>` layout as the primary cache.
4. Wheel lookup order is primary, seed, network; every candidate is SHA256-validated before use.
5. Runtime initialization repeats the same wheel check as a fallback if prefetch was skipped or the primary cache changed.
6. `libtvm_ffi.so` loads globally before FlashInfer kernel libraries. Each launch or plan selects the provider matching its CUDA device and loads the required module on demand.
7. Extracted libraries are cached under `~/.cache/flashinfer-rs/<artifact-hash>/`, with separate directories for GPU providers. First use can extract a module from the local wheel after prefetch.

Set `CUDA_COMPUTE_CAP` at build time for a single GPU target, for example
`CUDA_COMPUTE_CAP=121 cargo build --features cudarc` for GB10. This selects one
provider and TVM-FFI for both prefetch and runtime. Use the same setting when
building a separate prefetch binary. Leave it unset for a portable build that
prefetches all providers for the target CPU architecture. Refresh old seed
caches with `prefetch_pinned_wheels`.

### Migrating to v0.7.8

The [v0.7.8 release](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8)
omits single-request MHA and the SM90 GDN launcher. The single-request
`mha_single_prefill` and `mha_single_decode` bindings and `gdn_prefill_sm90`
have been removed, including their cudarc wrappers. For one attention request,
use a batch of one with explicit planning and launch. GDN callers need a separate
implementation that preserves their recurrent state layout.

Batched FA2 supports matching FP16 or BF16 inputs and outputs, equal head widths
of 64, 128 or 256, identical K/V strides, FP32 QK reduction and no built-in
positional encoding. Its Linux modules require lazy linking. Leave
`LD_BIND_NOW` unset for these calls. See the [integration notes](docs/flashinfer-rs-integration.md)
for the planner checks and ABI.

Runtime env vars:

- `FLASHINFER_RS_CACHE_DIR`
- `FLASHINFER_RS_SEED_CACHE_DIR`

## Quick Start

1. Build the crate.
2. Optionally prefetch pinned wheels before CUDA/runtime initialization, then initialize runtime once:

```rust
use flashinfer_rs::{FlashInferRuntime, RuntimeConfig, prefetch_pinned_wheels};

let config = RuntimeConfig::default();
prefetch_pinned_wheels(config.clone())?;
let _rt = FlashInferRuntime::initialize(config)?;
```

3. Call kernels through typed APIs.

## API Example: Gemma RMSNorm

```rust
use flashinfer_rs::{
    DType, GemmaRmsNormParams, Tensor1DDesc, Tensor2DDesc, gemma_rmsnorm,
};
use std::ffi::c_void;

let params = GemmaRmsNormParams::new(
    Tensor2DDesc {
        ptr: input_ptr as *const c_void, // device ptr
        rows,
        cols,
        stride_row: cols,
        stride_col: 1,
        dtype: DType::F16,
        device_id: 0,
    },
    Tensor1DDesc {
        ptr: weight_ptr as *const c_void, // device ptr
        len: cols,
        stride: 1,
        dtype: DType::F16,
        device_id: 0,
    },
    Tensor2DDesc {
        ptr: out_ptr as *const c_void, // device ptr
        rows,
        cols,
        stride_row: cols,
        stride_col: 1,
        dtype: DType::F16,
        device_id: 0,
    },
    1e-6,
    stream_ptr, // cudaStream_t as *mut c_void
);

gemma_rmsnorm(&params)?;
```

## API Example: Chain Speculative Sampling (`cudarc`)

```rust
use flashinfer_rs::{
    SamplingCudarcRandom, chain_speculative_sampling_cudarc,
};

chain_speculative_sampling_cudarc(
    stream.as_ref(),
    &draft_probs,                    // FP32 [batch, K, vocab]
    &draft_token_ids,                // I32  [batch, K]
    &target_probs,                   // FP32 [batch, K + 1, vocab]
    &mut output_token_ids,           // I32  [batch, K + 1]
    &mut accepted_token_num,         // I32  [batch], incremented
    &mut emitted_draft_token_num,    // I32  [batch], incremented
    batch_size,
    num_speculative_tokens,
    vocab_size,
    SamplingCudarcRandom::new(seed, offset),
)?;
```

The output token rows contain the accepted drafts followed by a replacement or
bonus token, then `-1` padding. Use device-resident seed and offset arrays via
`SamplingCudarcRandom::with_arrays` when the call is captured in a CUDA Graph.

## API Example: TensorRT-LLM BF16 All-Reduce (`cudarc`)

The workspace pointer tensor and every IPC allocation it references are created and owned by the
caller. The binding validates the workspace's declared capacity and uses the selected algorithm
without an automatic fallback.

```rust
use flashinfer_rs::{
    TrtllmAllReduceBf16CudarcOptions, trtllm_allreduce_bf16_in_place_cudarc,
};

trtllm_allreduce_bf16_in_place_cudarc(
    stream.as_ref(),
    &mut activations_bf16,
    &workspace_ptrs_i64,
    tokens,
    hidden_size,
    world_size,
    rank,
    workspace_max_tokens,
    workspace_hidden_size,
    TrtllmAllReduceBf16CudarcOptions {
        use_oneshot: true,
        ..Default::default()
    },
)?;
```

The same workspace supports the fused decoder-boundary operation. It writes
both the updated residual and its RMS-normalized value:

```rust
use flashinfer_rs::trtllm_allreduce_residual_rmsnorm_bf16_cudarc;

trtllm_allreduce_residual_rmsnorm_bf16_cudarc(
    stream.as_ref(),
    &rank_local_output_bf16,
    &residual_input_bf16,
    &mut residual_output_bf16,
    &mut norm_output_bf16,
    &rms_gamma_bf16,
    1e-5,
    &workspace_ptrs_i64,
    tokens,
    hidden_size,
    world_size,
    rank,
    workspace_max_tokens,
    workspace_hidden_size,
    TrtllmAllReduceBf16CudarcOptions::default(),
)?;
```

## API Example: Fused MoE FP8 (`cudarc`)

Per-tensor FP8 mode:

```rust
use flashinfer_rs::{
    DType, FusedMoeBackend, FusedMoeCudarcOptions, fused_moe_cudarc_fp8_per_tensor,
};

fused_moe_cudarc_fp8_per_tensor(
    stream.as_ref(),
    &input_fp8,             // DeviceSlice<u8>, shape [num_tokens, hidden_size]
    &token_selected,        // DeviceSlice<i32>, shape [num_tokens, top_k]
    &fc1_weights_fp8,       // DeviceSlice<u8>, shape [num_experts, fc1_inter, hidden_size]
    &fc2_weights_fp8,       // DeviceSlice<u8>, shape [num_experts, hidden_size, inter_size]
    &mut out_fp16_or_bf16,  // DeviceSliceMut<u16>, shape [num_tokens, hidden_size]
    &fc1_dequant,           // DeviceSlice<f32>, len num_experts
    &fc2_quant,             // DeviceSlice<f32>, len 1 or num_experts
    &fc2_dequant,           // DeviceSlice<f32>, len num_experts
    &fc1_input_dequant,     // DeviceSlice<f32>, len 1
    num_tokens,
    num_experts,
    top_k,
    hidden_size,
    inter_size,
    DType::BF16,            // output dtype: F16 or BF16
    FusedMoeBackend::Sm120,
    FusedMoeCudarcOptions::default(),
)?;
```

DeepSeek FP8 block-scale mode:

```rust
use flashinfer_rs::{
    FusedMoeBackend, FusedMoeCudarcOptions, fused_moe_cudarc_deepseek_fp8_block_scale,
};

fused_moe_cudarc_deepseek_fp8_block_scale(
    stream.as_ref(),
    &input_bf16,            // DeviceSlice<u16>
    &token_selected,        // DeviceSlice<i32>
    &fc1_weights_fp8,       // DeviceSlice<u8>
    &fc2_weights_fp8,       // DeviceSlice<u8>
    &mut out_bf16,          // DeviceSliceMut<u16>
    &fc1_scales,            // DeviceSlice<f32>
    &fc2_scales,            // DeviceSlice<f32>
    num_tokens,
    num_experts,
    top_k,
    hidden_size,            // must be divisible by 128
    inter_size,             // must be divisible by 128
    FusedMoeBackend::Sm90,  // strict DeepSeek mode backend
    FusedMoeCudarcOptions::default(),
)?;
```

## API Example: MHA Batched Ragged Prefill (`cudarc`)

```rust
use flashinfer_rs::{
    DType, MhaBatchPrefillCudarcOptions, MhaQkvLayout, mha_batch_prefill_cudarc_plan,
    mha_batch_prefill_cudarc_run,
};

let options = MhaBatchPrefillCudarcOptions {
    causal: true,
    ..Default::default()
};

let ragged_prefill_plan = mha_batch_prefill_cudarc_plan(
    stream.as_ref(),
    &qo_indptr_host, // host indptr used by plan()
    &kv_indptr_host, // host indptr used by plan()
    &mut float_workspace,
    &mut int_workspace,
    &mut page_locked_int_workspace,
    num_qo_heads,
    num_kv_heads,
    head_dim_qk,
    head_dim_vo,
    DType::F16,
    options,
)?;

mha_batch_prefill_cudarc_run(
    stream.as_ref(),
    &ragged_prefill_plan,
    &q,
    &k,
    &v,
    &qo_indptr_dev,
    &kv_indptr_dev,
    &mut float_workspace,
    &mut int_workspace,
    &mut out,
    num_qo_heads,
    num_kv_heads,
    head_dim_qk,
    head_dim_vo,
    MhaQkvLayout::Nhd,
    DType::F16,
    options,
)?;
```

## API Example: MHA Batched Paged Prefill (`cudarc`)

```rust
use flashinfer_rs::{
    DType, MhaBatchPrefillCudarcOptions, MhaQkvLayout, mha_batch_prefill_paged_cudarc_plan,
    mha_batch_prefill_paged_cudarc_run,
};

let options = MhaBatchPrefillCudarcOptions {
    causal: true,
    ..Default::default()
};

let paged_prefill_plan = mha_batch_prefill_paged_cudarc_plan(
    stream.as_ref(),
    &qo_indptr_host,
    &paged_kv_indptr_host,
    &kv_len_arr_host,
    &mut float_workspace,
    &mut int_workspace,
    &mut page_locked_int_workspace,
    num_qo_heads,
    num_kv_heads,
    head_dim_qk,
    head_dim_vo,
    page_size,
    DType::F16,
    options,
)?;

mha_batch_prefill_paged_cudarc_run(
    stream.as_ref(),
    &paged_prefill_plan,
    &q,
    &paged_k_cache,
    &paged_v_cache,
    &qo_indptr_dev,
    &paged_kv_indptr_dev,
    &paged_kv_indices_dev,
    &paged_kv_last_page_len_dev,
    &mut float_workspace,
    &mut int_workspace,
    &mut out,
    num_qo_heads,
    num_kv_heads,
    head_dim_qk,
    head_dim_vo,
    page_size,
    MhaQkvLayout::Nhd,
    DType::F16,
    options,
)?;
```

### Hopper FA3 paged prefill

Paged planning defaults to FA2. On SM90, opt into the pinned FA3 module with
`MhaBatchPagedPrefillPlanParams::with_backend(MhaPagedPrefillBackend::Fa3)`
or set `MhaBatchPrefillCudarcOptions::paged_backend` to
`MhaPagedPrefillBackend::Fa3`. The plan selects the launch ABI. Use a
separate CUDA graph per backend and keep the planned causal mask at run time.
Ragged prefill still uses FA2.

FA3 accepts matching F16 or BF16 tensors with equal QK and VO head dimensions
of 64, 128 or 256. The query base address must be 16-byte aligned, and its
token and head strides must be multiples of eight elements. The cudarc wrapper
requires packed queries with head stride `head_dim_qk`. For padded heads, pass
the actual strides in `MhaTensor3DDesc` to `mha_batch_prefill_paged_run`.
FA3 requires a causal or noncausal mask without ALiBi.
Leave FA2 split-KV, colocated CTA and uniform query settings at their defaults.
A request for FA3 on other GPUs returns an error. Benchmark short queries
and long prefills separately before choosing a policy.

To measure device time for a single Qwen3.8-27B attention layer on Hopper,
run `cargo test --release --features cudarc --test mha_batch_prefill_paged_gpu bench_hopper -- --ignored --nocapture`.
The benchmark reports microseconds for warmed CUDA graph launches, including
cases with a cached prefix. It excludes planning, model execution and sampling.

### Uniform query lengths in FA2 CUDA graphs

Paged and ragged batch prefill accept two planning options. Use `uniform_q_len`
to size the query tile for the number of new query rows **per request**, before
GQA packing. Set `fixed_uniform_q_len` only when that length is guaranteed for
every replay of the graph. This lets FlashInfer omit the KV merge when the
batch has enough query tiles to rule out KV splitting.

```rust
use flashinfer_rs::MhaBatchPrefillCudarcOptions;

// Single-token decode through the paged prefill kernel.
let decode = MhaBatchPrefillCudarcOptions {
    enable_cuda_graph: true,
    uniform_q_len: 1,
    fixed_uniform_q_len: true,
    ..Default::default()
};

// A separate causal graph for four query rows per request.
let verify = MhaBatchPrefillCudarcOptions {
    causal: true,
    uniform_q_len: 4,
    ..decode
};
```

For the descriptor API, use `.with_enable_cuda_graph(true)`,
`.with_uniform_q_len(rows)` and `.with_fixed_uniform_q_len(true)` on the plan
params. Leave the fixed flag false for tile sizing alone. Plan outside capture
and capture the run call. Include the query length in the graph cache key so
every replay satisfies the plan. KV lengths may differ.

Planning checks each adjacent difference in `qo_indptr_host`. For example,
`[0, 4, 8]` accepts `4` and `[0, 3, 8]` rejects it. For mixed batches or graphs
that may replay mixed lengths, keep the defaults (`0`, `false`). Callers using
exhaustive struct literals must add both fields. Constructors and
`..Default::default()` already supply the defaults.

## API Example: MHA Decode (`cudarc`)

```rust
use flashinfer_rs::{
    DType, MhaBatchDecodeCudarcOptions,
    mha_batch_decode_paged_cudarc_plan, mha_batch_decode_paged_cudarc_run,
};

let decode_plan = mha_batch_decode_paged_cudarc_plan(
    stream.as_ref(),
    &paged_kv_indptr_host,
    &mut float_workspace,
    &mut int_workspace,
    &mut page_locked_int_workspace,
    batch_size,
    num_qo_heads,
    num_kv_heads,
    head_dim,
    head_dim,
    page_size,
    DType::F16,
    MhaBatchDecodeCudarcOptions::default(),
)?;

mha_batch_decode_paged_cudarc_run(
    stream.as_ref(),
    &decode_plan,
    &q_batch,
    &paged_k_cache,
    &paged_v_cache,
    &paged_kv_indptr_dev,
    &paged_kv_indices_dev,
    &paged_kv_last_page_len_dev,
    &mut float_workspace,
    &mut int_workspace,
    &mut out_batch,
    num_qo_heads,
    num_kv_heads,
    head_dim,
    head_dim,
    page_size,
    DType::F16,
    MhaBatchDecodeCudarcOptions::default(),
)?;
```

## Architecture Handling

The `cu130` provider matrix covers SM80 (including compatible Ampere devices),
SM89, SM90, SM100, SM103, and SM120. The `aarch64` matrix also includes SM110 and
SM121 (GB10). Individual kernels have their own GPU constraints.

TensorRT-LLM communication is unavailable on SM80, SM89 and SM110 providers.
NVFP4 uses the `120f` quantization
module on SM120 and the `121` module on SM121.

## Testing

```bash
cargo test
cargo test --features cudarc
FLASHINFER_RS_RUN_GPU_TESTS=1 cargo test --features cudarc --test gemma_rmsnorm_gpu
FLASHINFER_RS_RUN_GPU_TESTS=1 cargo test --features cudarc --test rmsnorm_gpu
FLASHINFER_RS_RUN_GPU_TESTS=1 cargo test --features cudarc --test mha_batch_prefill_gpu
FLASHINFER_RS_RUN_GPU_TESTS=1 cargo test --features cudarc --test mha_batch_prefill_paged_gpu
FLASHINFER_RS_RUN_GPU_TESTS=1 cargo test --features cudarc --test mha_decode_gpu
FLASHINFER_RS_RUN_GPU_TESTS=1 cargo test --features cudarc --test mla_batch_paged_gpu
```

## Additional Notes

- Calls are asynchronous with respect to host execution (no implicit stream synchronize).
- Integration details: `docs/flashinfer-rs-integration.md`.
