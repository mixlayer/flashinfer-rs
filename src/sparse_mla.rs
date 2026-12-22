//! Paged sparse MLA on SM120/SM121 for FP8 caches with 656-byte rows. The TVM-FFI exports and
//! metadata layout are defined by FlashInfer 0.7.8 in csrc/sparse_mla_sm120/
//! (attention_descriptor.h, attention_resolve.cu and attention_binding.cu).

use std::{ffi::c_void, fmt};

use half::bf16;

use crate::{
    FlashInferError as Error, FlashInferRuntime,
    ffi::{
        DLDataType, DLDevice, DLTensor, KDL_BFLOAT, KDL_CUDA, KDL_FLOAT, KDL_INT, KDL_UINT,
        KTVM_FFI_ARRAY, KTVM_FFI_INT, TVMFFIAny, any_bool, any_dltensor_ptr, any_f64, any_i64,
        any_none, any_object_handle,
    },
    runtime::{AnyObjectGuard, RawObjectGuard, StreamRestoreGuard, cuda_device_attribute},
};

const URI: &str = "sparse_mla_sm120";
const ROW_BYTES: usize = 656;
const QUERY_DIM: usize = 576;
const VALUE_DIM: usize = 512;

/// Inline KV scale formats supported by FlashInfer's 576-wide sparse MLA kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SparseMlaSm120KvScaleFormat {
    /// Use FlashInfer's default for the query width (power-of-two scales at 576).
    #[default]
    Auto,
    /// Power-of-two FP32 scales, as used by DeepSeek V3.2.
    Pow2Fp32,
    /// Arbitrary FP32 scales, as used by GLM-NSA.
    ArbitraryFp32,
}

impl SparseMlaSm120KvScaleFormat {
    // Match _sparse_mla_sm120/_execution.py::resolve_model_type. The wheel
    // owns the mapping from query width and scale format to model type.
    fn resolve(self, runtime: &FlashInferRuntime, device: i32) -> Result<i64, Error> {
        let format = match self {
            Self::Auto => "auto",
            Self::Pow2Fp32 => "pow2_fp32",
            Self::ArbitraryFp32 => "arbitrary_fp32",
        };
        // SAFETY: the TVM string is owned for the full resolve_format call.
        let scale = unsafe { runtime.string_to_any(format)? };
        let _scale = AnyObjectGuard::new(runtime, &scale);
        let mut result = any_none();
        // SAFETY: resolve_format(int64_t query_dim, ffi::String scale) returns int64_t.
        unsafe {
            runtime.call_kernel(
                device,
                URI,
                "__tvm_ffi_resolve_format",
                &[any_i64(QUERY_DIM as i64), scale],
                &mut result,
            )?
        };
        let _result = AnyObjectGuard::new(runtime, &result);
        if result.type_index != KTVM_FFI_INT {
            return Err(Error::invalid_argument(
                "expected integer sparse MLA model type",
            ));
        }
        // SAFETY: KTVM_FFI_INT selects the v_int64 union member.
        Ok(unsafe { result.value.v_int64 })
    }
}

/// Shape, scale format and device for a single-cache sparse MLA launch.
#[derive(Clone, Copy, Debug)]
pub struct SparseMlaSm120PlanParams {
    /// Number of flattened query tokens, including any graph padding.
    pub tokens: usize,
    /// Local query heads, with no padding to the tensor-parallel global width.
    pub heads: usize,
    /// Physical slot indices per token, rounded up to a multiple of 64.
    pub topk: usize,
    /// Number of 656-byte records per contiguous cache page.
    pub page_size: usize,
    /// Interpretation of the four inline FP32 scales in each packed KV row.
    pub kv_scale_format: SparseMlaSm120KvScaleFormat,
    /// CUDA ordinal used for provider selection and resource limits.
    pub device_id: i32,
    /// CUDA stream for the planning call. Null selects the default stream.
    pub stream: *mut c_void,
}

impl SparseMlaSm120PlanParams {
    fn validate(&self) -> Result<(), Error> {
        let Self {
            tokens,
            heads,
            topk,
            page_size,
            device_id,
            ..
        } = *self;
        if device_id < 0
            || !(1..=128).contains(&heads)
            || tokens == 0
            || tokens > i32::MAX as usize / 8
            || page_size == 0
            || page_size > i32::MAX as usize
            || topk == 0
            || !topk.is_multiple_of(64)
            || topk > i32::MAX as usize - 64
        {
            return Err(Error::invalid_argument(format!(
                "invalid SM120 sparse MLA shape: {self:?}"
            )));
        }
        Ok(())
    }

    // See execution/attention_plan.h and _sparse_mla_sm120/_policy.py.
    // Split-K decode uses per-token scratch. Use the direct paged prefill
    // kernels for long batches to bound temporary storage.
    fn metadata(&self, model_type: i64) -> [i64; 19] {
        let Self {
            tokens,
            heads,
            topk,
            page_size,
            ..
        } = *self;
        let variant = match (tokens, heads) {
            (1..=64, _) => 0,        // DECODE_SPLITK
            (_, 8 | 16) => 1,        // PREFILL_SG
            (_, 32 | 64 | 128) => 2, // PREFILL_MG
            _ => 0,                  // Runtime head count is supported by decode only.
        };
        let heads = heads as i64;
        let topk = topk as i64;
        [
            model_type,
            tokens as i64,
            heads,
            topk,
            0,
            page_size as i64,
            0,
            (page_size * ROW_BYTES) as i64,
            0,
            ROW_BYTES as i64,
            topk,
            0,
            heads, // indices, extra indices, and LSE row strides
            0,
            0,
            0,
            0, // no lengths, extra lengths, sink or extra FP4 cache
            variant,
            0,
        ]
    }
}

/// Resolved plan. The descriptor owns one TVM module reference, no tensor pointers.
pub struct SparseMlaSm120Plan {
    shape: SparseMlaSm120PlanParams,
    descriptor: TVMFFIAny,
    _owner: AnyObjectGuard<'static>,
    partial_len: usize,
    partial_lse_len: usize,
}

impl fmt::Debug for SparseMlaSm120Plan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SparseMlaSm120Plan")
            .field("shape", &self.shape)
            .finish_non_exhaustive()
    }
}

impl SparseMlaSm120Plan {
    /// Returns the BF16 partial output and F32 partial LSE capacities in elements.
    /// A direct prefill still needs a valid aligned pointer for both arguments.
    pub fn workspace_lengths(&self) -> (usize, usize) {
        (self.partial_len, self.partial_lse_len)
    }
}

// The caller guards each owned result before the next fallible operation.
fn call_global(
    runtime: &FlashInferRuntime,
    name: &str,
    args: &mut [TVMFFIAny],
) -> Result<TVMFFIAny, Error> {
    // SAFETY: the global table returns an owned function reference.
    let function = unsafe { runtime.get_global_function(name)? };
    let _guard = RawObjectGuard::new(runtime, function);
    let mut result = any_none();
    // SAFETY: all callers pass the argument list for the corresponding TVM global.
    unsafe { runtime.call_function(function, args.as_mut_ptr(), args.len() as i32, &mut result)? };
    Ok(result)
}

// Query the module instead of duplicating FlashInfer's split and padded-head formulas.
fn workspace_lengths(
    runtime: &FlashInferRuntime,
    descriptor: TVMFFIAny,
) -> Result<(usize, usize), Error> {
    // SAFETY: each returned object is held for the duration of its dependent calls.
    let name = unsafe { runtime.string_to_any("workspace")? };
    let _name = AnyObjectGuard::new(runtime, &name);
    let method = call_global(
        runtime,
        "ffi.ModuleGetFunction",
        &mut [descriptor, name, any_bool(false)],
    )?;
    let _method = AnyObjectGuard::new(runtime, &method);
    let function = any_object_handle(&method)
        .ok_or_else(|| Error::invalid_argument("missing sparse MLA workspace function"))?;
    let mut requirements = any_none();
    // SAFETY: AttentionPlanObj::workspace takes no arguments.
    unsafe { runtime.call_function(function, std::ptr::null_mut(), 0, &mut requirements)? };
    let _requirements = AnyObjectGuard::new(runtime, &requirements);
    if requirements.type_index != KTVM_FFI_ARRAY {
        return Err(Error::invalid_argument(
            "expected sparse MLA workspace array",
        ));
    }
    let elements = |index, item_size| {
        // SAFETY: workspace entries are [shape, dtype, size_bytes, alignment].
        let entry = unsafe { runtime.array_get_item(requirements, index)? };
        let _entry = AnyObjectGuard::new(runtime, &entry);
        if entry.type_index != KTVM_FFI_ARRAY {
            return Err(Error::invalid_argument(
                "expected sparse MLA workspace entry",
            ));
        }
        // SAFETY: the entry is an owned, live array.
        let bytes = unsafe { runtime.array_get_item(entry, 2)? };
        let _bytes = AnyObjectGuard::new(runtime, &bytes);
        if bytes.type_index != KTVM_FFI_INT {
            return Err(Error::invalid_argument("expected integer workspace size"));
        }
        // SAFETY: the type index above selects v_int64.
        let bytes = unsafe { bytes.value.v_int64 };
        if bytes < 0 || bytes % item_size != 0 {
            return Err(Error::invalid_argument("invalid sparse MLA workspace size"));
        }
        Ok(((bytes / item_size) as usize).max(1))
    };
    Ok((elements(0, 2)?, elements(1, 4)?))
}

/// Resolves paged sparse MLA for contiguous, token-major tensors. Call
/// before CUDA graph capture and reuse for every layer of the same shape.
pub fn sparse_mla_sm120_plan(
    params: &SparseMlaSm120PlanParams,
) -> Result<SparseMlaSm120Plan, Error> {
    params.validate()?;
    let runtime = FlashInferRuntime::global()?;
    let device = params.device_id;
    // cudaDevAttrMultiProcessorCount and cudaDevAttrMaxSharedMemoryPerBlockOptin.
    let sms = cuda_device_attribute(device, 16)?;
    let shared = cuda_device_attribute(device, 97)?;
    // SAFETY: the stream guard restores the previous thread-local stream on all paths.
    let previous = unsafe { runtime.set_stream(device, params.stream)? };
    let mut guard = StreamRestoreGuard::new(runtime, device, previous);
    let model_type = params.kv_scale_format.resolve(runtime, device)?;
    let mut values = params.metadata(model_type).map(any_i64);
    let metadata = call_global(runtime, "ffi.Array", &mut values)?;
    let _metadata = AnyObjectGuard::new(runtime, &metadata);
    // NumericRoute::FP8, automatic chunks per block, actual device limits.
    let args = [
        metadata,
        any_i64(0),
        any_i64(0),
        any_i64(sms.into()),
        any_i64(shared.into()),
    ];
    let mut descriptor = any_none();
    // SAFETY: resolve_descriptor accepts the live Array<int64_t> and four integers.
    unsafe {
        runtime.call_kernel(
            device,
            URI,
            "__tvm_ffi_resolve_attention",
            &args,
            &mut descriptor,
        )?
    };
    let owner = AnyObjectGuard::new(runtime, &descriptor);
    guard.restore_now()?;
    let (partial_len, partial_lse_len) = workspace_lengths(runtime, descriptor)?;
    Ok(SparseMlaSm120Plan {
        shape: *params,
        descriptor,
        _owner: owner,
        partial_len,
        partial_lse_len,
    })
}

/// Contiguous CUDA buffer. Length is in elements of T, including for scratch.
#[derive(Debug, Clone, Copy)]
pub struct SparseMlaSm120Buffer<T> {
    /// Address of the first logical element.
    pub ptr: *const T,
    /// Available contiguous elements from the given address.
    pub len: usize,
    /// CUDA device ordinal.
    pub device_id: i32,
}

impl<T> SparseMlaSm120Buffer<T> {
    fn check(&self, name: &str, device: i32, len: usize, alignment: usize) -> Result<(), Error> {
        if self.device_id != device
            || self.ptr.is_null()
            || !(self.ptr as usize).is_multiple_of(alignment)
            || self.len < len
        {
            return Err(Error::invalid_argument(format!(
                "{name} requires {len} elements on CUDA device {device} with {alignment}-byte alignment"
            )));
        }
        Ok(())
    }

    fn tensor<const N: usize>(
        &self,
        code: u8,
        shape: &mut [i64; N],
        strides: &mut [i64; N],
    ) -> DLTensor {
        let mut stride = 1;
        for i in (0..N).rev() {
            strides[i] = stride;
            stride *= shape[i];
        }
        DLTensor {
            data: self.ptr.cast_mut().cast(),
            device: DLDevice {
                device_type: KDL_CUDA,
                device_id: self.device_id,
            },
            ndim: N as i32,
            dtype: DLDataType {
                code,
                bits: (size_of::<T>() * 8) as u8,
                lanes: 1,
            },
            shape: shape.as_mut_ptr(),
            strides: strides.as_mut_ptr(),
            byte_offset: 0,
        }
    }
}

/// Contiguous inputs, outputs and workspace for a paged sparse MLA launch.
#[derive(Debug)]
pub struct SparseMlaSm120RunParams {
    /// BF16 queries [tokens, heads, 576].
    pub q: SparseMlaSm120Buffer<bf16>,
    /// Packed FP8 cache [pages, page_size, 656] with inline FP32 scales.
    pub cache: SparseMlaSm120Buffer<u8>,
    /// I32 physical slots [tokens, topk]. Use -1 for all masked entries.
    pub indices: SparseMlaSm120Buffer<i32>,
    /// Writable BF16 partial output, sized by the plan's workspace_lengths().
    pub partial: SparseMlaSm120Buffer<bf16>,
    /// Writable F32 partial LSE, sized by the plan's workspace_lengths().
    pub partial_lse: SparseMlaSm120Buffer<f32>,
    /// Writable BF16 attention result [tokens, heads, 512].
    pub output: SparseMlaSm120Buffer<bf16>,
    /// Writable F32 natural log-sum-exp [tokens, heads].
    pub lse: SparseMlaSm120Buffer<f32>,
    /// Finite positive multiplier for attention logits.
    pub softmax_scale: f32,
    /// CUDA stream to enqueue work on. Null selects the default stream.
    pub stream: *mut c_void,
}

impl SparseMlaSm120RunParams {
    fn validate(&self, plan: &SparseMlaSm120Plan) -> Result<(), Error> {
        let p = plan.shape;
        let rows = p.tokens * p.heads;
        let page_bytes = p.page_size * ROW_BYTES;
        if !self.softmax_scale.is_finite() || self.softmax_scale <= 0.0 {
            return Err(Error::invalid_argument(
                "expected a positive finite softmax scale",
            ));
        }
        if !self.cache.len.is_multiple_of(page_bytes) || self.cache.len > i64::MAX as usize {
            return Err(Error::invalid_argument(
                "expected complete packed sparse MLA cache pages",
            ));
        }
        self.q.check("q", p.device_id, rows * QUERY_DIM, 16)?;
        self.cache.check("cache", p.device_id, page_bytes, 16)?;
        self.indices
            .check("indices", p.device_id, p.tokens * p.topk, 4)?;
        self.partial
            .check("partial", p.device_id, plan.partial_len, 16)?;
        self.partial_lse
            .check("partial_lse", p.device_id, plan.partial_lse_len, 16)?;
        self.output
            .check("output", p.device_id, rows * VALUE_DIM, 16)?;
        self.lse.check("lse", p.device_id, rows, 4)
    }
}

/// Launches paged attention asynchronously for the resolved shape.
///
/// # Safety
/// The buffers must denote live CUDA allocations on the specified device
/// until the stream completes. Outputs and scratch must be writable and
/// disjoint. Every physical index must be -1 or address a valid cache slot.
pub unsafe fn sparse_mla_sm120_run(
    plan: &SparseMlaSm120Plan,
    params: &SparseMlaSm120RunParams,
) -> Result<(), Error> {
    params.validate(plan)?;
    let runtime = FlashInferRuntime::global()?;
    let p = plan.shape;
    let (t, h) = (p.tokens as i64, p.heads as i64);
    let pages = params.cache.len / (p.page_size * ROW_BYTES);
    // Shape, stride and DLTensor storage all live through the synchronous host call.
    let mut q_shape = [t, h, QUERY_DIM as i64];
    let mut cache_shape = [pages as i64, p.page_size as i64, ROW_BYTES as i64];
    let mut indices_shape = [t, p.topk as i64];
    let mut partial_shape = [plan.partial_len as i64];
    let mut partial_lse_shape = [plan.partial_lse_len as i64];
    let mut out_shape = [t, h, VALUE_DIM as i64];
    let mut lse_shape = [t, h];
    let mut q_strides = [0; 3];
    let mut cache_strides = [0; 3];
    let mut indices_strides = [0; 2];
    let mut partial_strides = [0; 1];
    let mut partial_lse_strides = [0; 1];
    let mut out_strides = [0; 3];
    let mut lse_strides = [0; 2];
    let q = params.q.tensor(KDL_BFLOAT, &mut q_shape, &mut q_strides);
    let cache = params
        .cache
        .tensor(KDL_UINT, &mut cache_shape, &mut cache_strides);
    let indices = params
        .indices
        .tensor(KDL_INT, &mut indices_shape, &mut indices_strides);
    let partial = params
        .partial
        .tensor(KDL_BFLOAT, &mut partial_shape, &mut partial_strides);
    let partial_lse =
        params
            .partial_lse
            .tensor(KDL_FLOAT, &mut partial_lse_shape, &mut partial_lse_strides);
    let output = params
        .output
        .tensor(KDL_BFLOAT, &mut out_shape, &mut out_strides);
    let lse = params
        .lse
        .tensor(KDL_FLOAT, &mut lse_shape, &mut lse_strides);

    let args = [
        plan.descriptor,
        any_dltensor_ptr(&q),
        any_dltensor_ptr(&cache),
        any_dltensor_ptr(&indices),
        any_dltensor_ptr(&partial),
        any_dltensor_ptr(&partial_lse),
        any_dltensor_ptr(&output),
        any_dltensor_ptr(&lse),
        any_f64(params.softmax_scale.into()),
        any_none(),
        any_none(),
        any_none(),
        any_none(),
        any_none(),                      // lengths, sink, extra cache/indices/lengths
        any_f64(std::f64::consts::LN_2), // Convert base-2 LSE to natural log.
    ];
    let mut result = any_none();
    // SAFETY: the caller supplies a live stream for the validated device.
    let previous = unsafe { runtime.set_stream(p.device_id, params.stream)? };
    let mut guard = StreamRestoreGuard::new(runtime, p.device_id, previous);
    // SAFETY: ExecuteAttentionPlan borrows the plan and these tensor views for this call.
    unsafe {
        runtime.call_kernel(
            p.device_id,
            URI,
            "__tvm_ffi_execute_attention",
            &args,
            &mut result,
        )?
    };
    let _result = AnyObjectGuard::new(runtime, &result);
    guard.restore_now()
}

/// Plans a sparse MLA launch on the device associated with the cudarc stream.
#[cfg(feature = "cudarc")]
pub fn sparse_mla_sm120_cudarc_plan(
    stream: &cudarc::driver::CudaStream,
    tokens: usize,
    heads: usize,
    topk: usize,
    page_size: usize,
    kv_scale_format: SparseMlaSm120KvScaleFormat,
) -> Result<SparseMlaSm120Plan, Error> {
    sparse_mla_sm120_plan(&SparseMlaSm120PlanParams {
        tokens,
        heads,
        topk,
        page_size,
        kv_scale_format,
        stream: stream.cu_stream().cast(),
        device_id: stream.context().ordinal() as i32,
    })
}

/// Runs sparse MLA on flat contiguous cudarc buffers with the shapes documented
/// in [SparseMlaSm120RunParams]. The plan is reusable across layers.
///
/// # Safety
/// Each index must be -1 or a physical cache slot within the supplied pages.
#[cfg(feature = "cudarc")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn sparse_mla_sm120_cudarc_run(
    stream: &cudarc::driver::CudaStream,
    plan: &SparseMlaSm120Plan,
    q: &impl cudarc::driver::DevicePtr<bf16>,
    cache: &impl cudarc::driver::DevicePtr<u8>,
    indices: &impl cudarc::driver::DevicePtr<i32>,
    partial: &mut impl cudarc::driver::DevicePtrMut<bf16>,
    partial_lse: &mut impl cudarc::driver::DevicePtrMut<f32>,
    output: &mut impl cudarc::driver::DevicePtrMut<bf16>,
    lse: &mut impl cudarc::driver::DevicePtrMut<f32>,
    softmax_scale: f32,
) -> Result<(), Error> {
    let device_id = stream.context().ordinal() as i32;
    if device_id != plan.shape.device_id
        || [
            q.stream(),
            cache.stream(),
            indices.stream(),
            partial.stream(),
            partial_lse.stream(),
            output.stream(),
            lse.stream(),
        ]
        .iter()
        .any(|s| s.context() != stream.context())
    {
        return Err(Error::invalid_argument(
            "SM120 sparse MLA requires one CUDA context",
        ));
    }
    fn buffer<T>(ptr: u64, len: usize, device_id: i32) -> SparseMlaSm120Buffer<T> {
        SparseMlaSm120Buffer {
            ptr: ptr as *const T,
            len,
            device_id,
        }
    }
    let (partial_len, partial_lse_len) = (partial.len(), partial_lse.len());
    let (out_len, lse_len) = (output.len(), lse.len());
    let (q_ptr, _q) = q.device_ptr(stream);
    let (cache_ptr, _cache) = cache.device_ptr(stream);
    let (indices_ptr, _indices) = indices.device_ptr(stream);
    let (partial_ptr, _partial) = partial.device_ptr_mut(stream);
    let (partial_lse_ptr, _partial_lse) = partial_lse.device_ptr_mut(stream);
    let (out_ptr, _out) = output.device_ptr_mut(stream);
    let (lse_ptr, _lse) = lse.device_ptr_mut(stream);
    let params = SparseMlaSm120RunParams {
        q: buffer(q_ptr, q.len(), device_id),
        cache: buffer(cache_ptr, cache.len(), device_id),
        indices: buffer(indices_ptr, indices.len(), device_id),
        partial: buffer(partial_ptr, partial_len, device_id),
        partial_lse: buffer(partial_lse_ptr, partial_lse_len, device_id),
        output: buffer(out_ptr, out_len, device_id),
        lse: buffer(lse_ptr, lse_len, device_id),
        softmax_scale,
        stream: stream.cu_stream().cast(),
    };
    // SAFETY: cudarc guards keep the allocations live and order the launch.
    // The caller guarantees valid slot indices.
    unsafe { sparse_mla_sm120_run(plan, &params) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_packs_resolved_model_type_and_physical_row_strides() {
        let mut shape = SparseMlaSm120PlanParams {
            tokens: 1,
            heads: 8,
            topk: 2048,
            page_size: 64,
            kv_scale_format: SparseMlaSm120KvScaleFormat::ArbitraryFp32,
            device_id: 0,
            stream: std::ptr::null_mut(),
        };
        assert_eq!(
            shape.metadata(2),
            [
                2, 1, 8, 2048, 0, 64, 0, 41984, 0, 656, 2048, 0, 8, 0, 0, 0, 0, 0, 0
            ]
        );
        assert_eq!(shape.metadata(0)[0], 0);
        shape.tokens = 512;
        assert_eq!(shape.metadata(2)[17], 1);
        shape.heads = 64;
        assert_eq!(shape.metadata(2)[17], 2);
        shape.topk = 65;
        assert!(shape.validate().is_err());
    }
}
