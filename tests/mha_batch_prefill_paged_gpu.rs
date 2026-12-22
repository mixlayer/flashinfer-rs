#![cfg(feature = "cudarc")]

use cudarc::driver::{CudaContext, sys};
use flashinfer_rs::{
    DType, MhaBatchPrefillCudarcOptions, MhaQkvLayout, mha_batch_prefill_paged_cudarc_plan,
    mha_batch_prefill_paged_cudarc_run,
};

fn should_run_gpu_tests() -> bool {
    std::env::var("FLASHINFER_RS_RUN_GPU_TESTS").ok().as_deref() == Some("1")
}

fn encode_f16(value: f32) -> u16 {
    half::f16::from_f32(value).to_bits()
}

#[test]
fn gpu_uniform_query_graph_decode_and_verify() {
    if !should_run_gpu_tests() {
        eprintln!("skipping GPU test (set FLASHINFER_RS_RUN_GPU_TESTS=1 to enable)");
        return;
    }

    let ctx = CudaContext::new(0).expect("create cuda context");
    // SAFETY: all allocations and operations use this one stream.
    unsafe { ctx.disable_event_tracking() };
    let stream = ctx.new_stream().expect("create stream");
    let (qo_heads, kv_heads, dim, page_size) = (8, 4, 128, 8);
    // One query tile per request. Exceed the FA2 split budget even on larger GPUs.
    let sms = ctx
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        .unwrap();
    let batch = 2 * sms as usize / kv_heads + 1;
    let kv_indptr: Vec<_> = (0..=batch as i32).collect();
    let kv_lens: Vec<_> = (0..batch).map(|i| (page_size - i % 2) as i32).collect();
    let kv_offsets = stream.clone_htod(&kv_indptr).unwrap();
    let indices = stream.clone_htod(&kv_indptr[..batch]).unwrap();
    let last_page_lens = stream.clone_htod(&kv_lens).unwrap();
    let k = stream
        .alloc_zeros::<u16>(batch * page_size * kv_heads * dim)
        .unwrap();
    // With zero logits the mean of the first n odd numbers is exactly n.
    let values: Vec<_> = (0..batch * page_size)
        .flat_map(|i| {
            std::iter::repeat_n(encode_f16((2 * (i % page_size) + 1) as f32), kv_heads * dim)
        })
        .collect();
    let v = stream.clone_htod(&values).unwrap();
    let mut float_ws = stream.alloc_zeros::<u8>(16 << 20).unwrap();
    let mut int_ws = stream.alloc_zeros::<u8>(8 << 20).unwrap();
    let mut host_ws = vec![0_u8; 8 << 20];

    for q_len in [1, 4] {
        let qo_indptr: Vec<_> = (0..=batch).map(|i| (i * q_len) as i32).collect();
        let qo_offsets = stream.clone_htod(&qo_indptr).unwrap();
        let q = stream
            .alloc_zeros::<u16>(batch * q_len * qo_heads * dim)
            .unwrap();
        let mut out = stream
            .alloc_zeros::<u16>(batch * q_len * qo_heads * dim)
            .unwrap();
        let mut replay = |fixed_uniform_q_len| {
            let options = MhaBatchPrefillCudarcOptions {
                causal: q_len > 1,
                enable_cuda_graph: true,
                uniform_q_len: q_len as i64,
                fixed_uniform_q_len,
                ..Default::default()
            };
            let plan = mha_batch_prefill_paged_cudarc_plan(
                &stream,
                &qo_indptr,
                &kv_indptr,
                &kv_lens,
                &mut float_ws,
                &mut int_ws,
                &mut host_ws,
                qo_heads,
                kv_heads,
                dim,
                dim,
                page_size,
                DType::F16,
                options,
            )
            .expect("plan uniform queries");
            let mut launch = |out: &mut _| {
                mha_batch_prefill_paged_cudarc_run(
                    &stream,
                    &plan,
                    &q,
                    &k,
                    &v,
                    &qo_offsets,
                    &kv_offsets,
                    &indices,
                    &last_page_lens,
                    &mut float_ws,
                    &mut int_ws,
                    out,
                    qo_heads,
                    kv_heads,
                    dim,
                    dim,
                    page_size,
                    MhaQkvLayout::Nhd,
                    DType::F16,
                    options,
                )
                .expect("launch uniform queries");
            };
            launch(&mut out);
            stream.memset_zeros(&mut out).unwrap();
            stream.synchronize().unwrap();
            stream
                .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                .unwrap();
            launch(&mut out);
            let graph = stream
                .end_capture(sys::CUgraphInstantiate_flags(0))
                .unwrap()
                .expect("captured FA2 graph");
            graph.launch().expect("replay FA2 graph");
            let output = stream.clone_dtoh(&out).unwrap();
            for (i, row) in output.chunks_exact(qo_heads * dim).enumerate() {
                let visible = kv_lens[i / q_len] as usize - q_len + i % q_len + 1;
                assert!(
                    row.iter().all(|&x| x == encode_f16(visible as f32)),
                    "row {i}, q_len={q_len}, fixed={fixed_uniform_q_len}"
                );
            }
            let mut count = 0;
            // SAFETY: the graph is live. A null nodes array requests just the count.
            unsafe {
                sys::cuGraphGetNodes(graph.cu_graph(), std::ptr::null_mut(), &mut count)
                    .result()
                    .expect("count captured nodes");
            }
            count
        };
        let with_merge = replay(false);
        let without_merge = replay(true);
        assert_eq!(
            without_merge + 1,
            with_merge,
            "expected one fewer merge launch for q_len={q_len}"
        );
    }
}

#[test]
fn gpu_smoke_launch_batch_prefill_paged() {
    if !should_run_gpu_tests() {
        eprintln!("skipping GPU test (set FLASHINFER_RS_RUN_GPU_TESTS=1 to enable)");
        return;
    }

    let ctx = CudaContext::new(0).expect("create cuda context");
    let stream = ctx.new_stream().expect("create stream");

    let qo_indptr_host = vec![0_i32, 2, 3];
    let paged_kv_indptr_host = vec![0_i32, 2, 3];
    let kv_len_arr_host = vec![4_i32, 1];

    let qo_total = *qo_indptr_host.last().expect("qo last") as usize;

    let num_qo_heads = 8_usize;
    let num_kv_heads = 4_usize;
    let head_dim_qk = 128_usize;
    let head_dim_vo = 128_usize;
    let page_size = 2_usize;
    let num_pages = 3_usize;

    let q_len = qo_total * num_qo_heads * head_dim_qk;
    let k_len = num_pages * page_size * num_kv_heads * head_dim_qk;
    let v_len = num_pages * page_size * num_kv_heads * head_dim_vo;
    let out_len = qo_total * num_qo_heads * head_dim_vo;

    let q_host: Vec<u16> = (0..q_len)
        .map(|i| encode_f16(((i % 17) as f32 - 8.0) * 0.03125))
        .collect();
    let paged_k_host: Vec<u16> = (0..k_len)
        .map(|i| encode_f16(((i % 23) as f32 - 11.0) * 0.03125))
        .collect();
    let paged_v_host: Vec<u16> = (0..v_len)
        .map(|i| encode_f16(((i % 29) as f32 - 14.0) * 0.03125))
        .collect();

    let q_dev = stream.clone_htod(&q_host).expect("copy q");
    let paged_k_dev = stream.clone_htod(&paged_k_host).expect("copy paged k");
    let paged_v_dev = stream.clone_htod(&paged_v_host).expect("copy paged v");

    let qo_indptr_dev = stream.clone_htod(&qo_indptr_host).expect("copy qo_indptr");
    let paged_kv_indptr_dev = stream
        .clone_htod(&paged_kv_indptr_host)
        .expect("copy paged_kv_indptr");

    let paged_kv_indices_host = vec![0_i32, 1, 2];
    let paged_kv_last_page_len_host = vec![2_i32, 1];
    let paged_kv_indices_dev = stream
        .clone_htod(&paged_kv_indices_host)
        .expect("copy paged_kv_indices");
    let paged_kv_last_page_len_dev = stream
        .clone_htod(&paged_kv_last_page_len_host)
        .expect("copy paged_kv_last_page_len");

    let mut out_dev = stream.alloc_zeros::<u16>(out_len).expect("alloc out");
    let mut float_workspace = stream
        .alloc_zeros::<u8>(16 * 1024 * 1024)
        .expect("alloc float workspace");
    let mut int_workspace = stream
        .alloc_zeros::<u8>(8 * 1024 * 1024)
        .expect("alloc int workspace");
    let mut page_locked_int_workspace = vec![0_u8; 8 * 1024 * 1024];

    let options = MhaBatchPrefillCudarcOptions {
        causal: true,
        ..Default::default()
    };

    let plan = mha_batch_prefill_paged_cudarc_plan(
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
    )
    .expect("plan batch prefill paged");

    mha_batch_prefill_paged_cudarc_run(
        stream.as_ref(),
        &plan,
        &q_dev,
        &paged_k_dev,
        &paged_v_dev,
        &qo_indptr_dev,
        &paged_kv_indptr_dev,
        &paged_kv_indices_dev,
        &paged_kv_last_page_len_dev,
        &mut float_workspace,
        &mut int_workspace,
        &mut out_dev,
        num_qo_heads,
        num_kv_heads,
        head_dim_qk,
        head_dim_vo,
        page_size,
        MhaQkvLayout::Nhd,
        DType::F16,
        options,
    )
    .expect("run batch prefill paged");

    // The second request has one KV token. Each query head must recover
    // that token's value from its own KV group, even in a mixed batch.
    let out = stream.clone_dtoh(&out_dev).expect("read attention output");
    let kv_token = paged_kv_indices_host[2] as usize * page_size;
    for head in 0..num_qo_heads {
        let kv_head = head / (num_qo_heads / num_kv_heads);
        let src = (kv_token * num_kv_heads + kv_head) * head_dim_vo;
        let dst = ((qo_total - 1) * num_qo_heads + head) * head_dim_vo;
        assert_eq!(
            &out[dst..dst + head_dim_vo],
            &paged_v_host[src..src + head_dim_vo]
        );
    }
}
