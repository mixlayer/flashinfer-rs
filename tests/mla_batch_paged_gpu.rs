#![cfg(feature = "cudarc")]

use cudarc::driver::{CudaContext, DevicePtr, DevicePtrMut};
use flashinfer_rs::{
    DType, MhaHostTensor1DI32Desc, MhaHostTensor1DU8Desc, MhaTensor1DI32Desc, MhaTensor1DU8Desc,
    MlaBackend, MlaBatchPagedAttentionParams, MlaBatchPagedAttentionPlanParams, MlaTensor3DDesc,
    mla_batch_paged_plan, mla_batch_paged_run,
};

#[test]
fn gpu_smoke_launch_batch_mla_paged() {
    if std::env::var("FLASHINFER_RS_RUN_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("skipping GPU test (set FLASHINFER_RS_RUN_GPU_TESTS=1 to enable)");
        return;
    }

    const HEADS: usize = 16;
    const CKV: usize = 512;
    const KPE: usize = 64;
    const WORKSPACE_BYTES: usize = 8 * 1024 * 1024;

    let ctx = CudaContext::new(0).expect("create CUDA context");
    let stream = ctx.new_stream().expect("create stream");
    let stream_ptr = stream.cu_stream().cast();
    let q_nope = stream
        .alloc_zeros::<u16>(HEADS * CKV)
        .expect("allocate Q latent");
    let q_pe = stream
        .alloc_zeros::<u16>(HEADS * KPE)
        .expect("allocate Q position");
    let value = half::f16::from_f32(0.5).to_bits();
    let ckv = stream
        .clone_htod(&[value; CKV])
        .expect("copy latent KV page");
    let kpe = stream
        .alloc_zeros::<u16>(KPE)
        .expect("allocate position page");
    let indices = stream.clone_htod(&[0_i32]).expect("copy page index");
    let mut float_workspace = stream
        .alloc_zeros::<u8>(WORKSPACE_BYTES)
        .expect("allocate float workspace");
    let mut int_workspace = stream
        .alloc_zeros::<u8>(WORKSPACE_BYTES)
        .expect("allocate int workspace");
    // SAFETY: FlashInfer writes the scheduler data before it reads the host workspace.
    let mut host_workspace =
        unsafe { ctx.alloc_pinned::<u8>(WORKSPACE_BYTES) }.expect("allocate pinned host workspace");

    let host_i32 = |values: &[i32]| MhaHostTensor1DI32Desc {
        ptr: values.as_ptr().cast(),
        len: values.len() as i64,
        stride: 1,
    };
    let workspace = |ptr: u64| MhaTensor1DU8Desc {
        ptr: ptr as usize as *const _,
        len: WORKSPACE_BYTES as i64,
        stride: 1,
        device_id: 0,
    };
    let tensor = |ptr: u64, dim1: usize, dim2: usize| MlaTensor3DDesc {
        ptr: ptr as usize as *const _,
        dim0: 1,
        dim1: dim1 as i64,
        dim2: dim2 as i64,
        stride0: (dim1 * dim2) as i64,
        stride1: dim2 as i64,
        stride2: 1,
        dtype: DType::F16,
        device_id: 0,
    };

    let (float_ptr, _float_guard) = float_workspace.device_ptr_mut(&stream);
    let (int_ptr, _int_guard) = int_workspace.device_ptr_mut(&stream);
    let (q_nope_ptr, _q_nope_guard) = q_nope.device_ptr(&stream);
    let (q_pe_ptr, _q_pe_guard) = q_pe.device_ptr(&stream);
    let (ckv_ptr, _ckv_guard) = ckv.device_ptr(&stream);
    let (kpe_ptr, _kpe_guard) = kpe.device_ptr(&stream);
    let (indices_ptr, _indices_guard) = indices.device_ptr(&stream);

    let offsets = [0_i32, 1];
    let kv_len = [1_i32];
    let plan_params = MlaBatchPagedAttentionPlanParams::new(
        host_i32(&offsets),
        host_i32(&offsets),
        host_i32(&kv_len),
        workspace(float_ptr),
        workspace(int_ptr),
        MhaHostTensor1DU8Desc {
            ptr: host_workspace
                .as_mut_ptr()
                .expect("access pinned workspace")
                .cast(),
            len: WORKSPACE_BYTES as i64,
            stride: 1,
        },
        HEADS as i64,
        CKV as i64,
        KPE as i64,
        DType::F16,
        DType::F16,
        DType::F16,
        0,
        stream_ptr,
    );

    let backends = if ctx.compute_capability().expect("compute capability") == (9, 0) {
        &[MlaBackend::Fa2, MlaBackend::Hopper][..]
    } else {
        &[MlaBackend::Fa2][..]
    };
    for &backend in backends {
        let mut out = stream
            .alloc_zeros::<u16>(HEADS * CKV)
            .expect("allocate output");
        let plan = mla_batch_paged_plan(&plan_params.with_backend(backend)).expect("plan MLA");
        {
            let (out_ptr, _out_guard) = out.device_ptr_mut(&stream);
            let params = MlaBatchPagedAttentionParams::new(
                tensor(q_nope_ptr, HEADS, CKV),
                tensor(q_pe_ptr, HEADS, KPE),
                tensor(ckv_ptr, 1, CKV),
                tensor(kpe_ptr, 1, KPE),
                MhaTensor1DI32Desc {
                    ptr: indices_ptr as usize as *const _,
                    len: 1,
                    stride: 1,
                    device_id: 0,
                },
                tensor(out_ptr, HEADS, CKV),
                workspace(float_ptr),
                workspace(int_ptr),
                HEADS as i64,
                1,
                stream_ptr,
            );
            mla_batch_paged_run(&plan, &params).expect("run MLA");
        }
        let actual = stream.clone_dtoh(&out).expect("copy MLA output");
        stream.synchronize().expect("synchronize MLA");
        assert!(
            actual
                .iter()
                .all(|&element| (half::f16::from_bits(element).to_f32() - 0.5).abs() <= 1e-3),
            "{backend:?} should reproduce the latent value for one KV token, first values {:?}",
            &actual[..8],
        );
    }
}
