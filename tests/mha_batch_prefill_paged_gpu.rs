#![cfg(feature = "cudarc")]

use cudarc::driver::{CudaContext, sys};
use flashinfer_rs::{
    DType, MhaBatchPrefillCudarcOptions, MhaPagedPrefillBackend, MhaQkvLayout,
    mha_batch_prefill_paged_cudarc_plan, mha_batch_prefill_paged_cudarc_run,
};

fn should_run_gpu_tests() -> bool {
    std::env::var("FLASHINFER_RS_RUN_GPU_TESTS").ok().as_deref() == Some("1")
}

fn encode_f16(value: f32) -> u16 {
    half::f16::from_f32(value).to_bits()
}

#[test]
fn gpu_hopper_paged_bf16_matches_fa2() {
    if !should_run_gpu_tests() {
        return;
    }
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.new_stream().unwrap();
    let hopper = ctx.compute_capability().unwrap() == (9, 0);
    // Qwen3.8-27B GQA, with a partial final page and a cached prefix.
    let (heads, kv_heads, dim, page, pages) = (24, 4, 256, 16, 33);
    let kv_offsets = [0, pages as i32];
    let kv_lens = [(page * pages - 1) as i32];
    let kv_indptr = stream.clone_htod(&kv_offsets).unwrap();
    let indices = stream
        .clone_htod(&(0..pages as i32).rev().collect::<Vec<_>>())
        .unwrap();
    let last = stream.clone_htod(&[page as i32 - 1]).unwrap();
    let mut float_ws = stream.alloc_zeros::<u8>(16 << 20).unwrap();
    let mut int_ws = stream.alloc_zeros::<u8>(8 << 20).unwrap();
    let mut host_ws = vec![0_u8; 8 << 20];
    let mut state = 42_u32;
    let mut tensor = |n| {
        let data: Vec<_> = (0..n)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                half::bf16::from_f32((state >> 16) as f32 / 32768.0 - 1.0).to_bits()
            })
            .collect();
        stream.clone_htod(&data).unwrap()
    };
    let k = tensor(page * pages * kv_heads * dim);
    let v = tensor(page * pages * kv_heads * dim);
    for rows in [1, 257] {
        let offsets = [0, rows as i32];
        let qo = stream.clone_htod(&offsets).unwrap();
        let q = tensor(rows * heads * dim);
        let mut run = |paged_backend| {
            let options = MhaBatchPrefillCudarcOptions {
                paged_backend,
                causal: rows > 1,
                enable_pdl: true,
                enable_cuda_graph: rows == 1,
                ..Default::default()
            };
            let plan = mha_batch_prefill_paged_cudarc_plan(
                &stream,
                &offsets,
                &kv_offsets,
                &kv_lens,
                &mut float_ws,
                &mut int_ws,
                &mut host_ws,
                heads,
                kv_heads,
                dim,
                dim,
                page,
                DType::BF16,
                options,
            )?;
            let mut out = stream.alloc_zeros::<u16>(rows * heads * dim).unwrap();
            mha_batch_prefill_paged_cudarc_run(
                &stream,
                &plan,
                &q,
                &k,
                &v,
                &qo,
                &kv_indptr,
                &indices,
                &last,
                &mut float_ws,
                &mut int_ws,
                &mut out,
                heads,
                kv_heads,
                dim,
                dim,
                page,
                MhaQkvLayout::Nhd,
                DType::BF16,
                options,
            )?;
            Ok::<_, flashinfer_rs::FlashInferError>(stream.clone_dtoh(&out).unwrap())
        };
        let actual = run(MhaPagedPrefillBackend::Fa3);
        if !hopper {
            assert!(actual.unwrap_err().to_string().contains("requires SM90"));
            return;
        }
        let reference = run(MhaPagedPrefillBackend::Fa2).unwrap();
        let mut max_abs = 0.0_f32;
        for (a, b) in actual.unwrap().iter().zip(reference) {
            let diff =
                (half::bf16::from_bits(*a).to_f32() - half::bf16::from_bits(b).to_f32()).abs();
            assert!(diff.is_finite());
            max_abs = max_abs.max(diff);
        }
        eprintln!("rows={rows}, max abs BF16 error vs FA2 = {max_abs}");
        assert!(max_abs <= 0.002);
    }
}

#[test]
#[ignore = "benchmark on an idle Hopper GPU with --ignored --nocapture"]
fn bench_hopper_paged_bf16() -> Result<(), Box<dyn std::error::Error>> {
    use cudarc::driver::sys::{CUevent_flags, CUgraphInstantiate_flags, CUstreamCaptureMode};
    let ctx = CudaContext::new(0)?;
    assert_eq!(ctx.compute_capability()?, (9, 0));
    // SAFETY: allocations, capture, and event timing all use the same stream.
    unsafe { ctx.disable_event_tracking() };
    let stream = ctx.new_stream()?;
    let (heads, kv_heads, dim, page) = (24, 4, 256, 64);
    let mut float_ws = stream.alloc_zeros::<u8>(128 << 20)?;
    let mut int_ws = stream.alloc_zeros::<u8>(8 << 20)?;
    let mut host_ws = vec![0_u8; 8 << 20];
    let start = ctx.new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
    let stop = ctx.new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
    println!("\nquery_rows,kv_len,backend,p50_us,p95_us");
    for (rows, kv) in [
        (1, 128),
        (1, 2048),
        (1, 8192),
        (1, 16384),
        (16, 16),
        (32, 32),
        (64, 64),
        (128, 128),
        (192, 192),
        (256, 256),
        (384, 384),
        (512, 512),
        (1024, 1024),
        (2048, 2048),
        (4096, 4096),
        (8192, 8192),
        (16384, 16384),
        (32, 8224),
        (128, 8320),
        (192, 8384),
        (256, 8448),
        (384, 8576),
        (512, 8704),
        (2048, 10240),
        (128, 16512),
        (256, 16640),
        (512, 16896),
        (1024, 17408),
    ] {
        let pages = (kv as usize).div_ceil(page);
        let offsets = [0, rows as i32];
        let kv_offsets = [0, pages as i32];
        let qo = stream.clone_htod(&offsets)?;
        let kv_indptr = stream.clone_htod(&kv_offsets)?;
        let indices = stream.clone_htod(&(0..pages as i32).collect::<Vec<_>>())?;
        let last = stream.clone_htod(&[(kv - 1) % page as i32 + 1])?;
        let tensor = |n: usize, period| {
            let data: Vec<_> = (0..n)
                .map(|i| half::bf16::from_f32((i % period) as f32 / period as f32 - 0.5).to_bits())
                .collect();
            stream.clone_htod(&data)
        };
        let q = tensor(rows * heads * dim, 97)?;
        let k = tensor(pages * page * kv_heads * dim, 89)?;
        let v = tensor(pages * page * kv_heads * dim, 83)?;
        let mut out = stream.alloc_zeros::<u16>(rows * heads * dim)?;
        for paged_backend in [MhaPagedPrefillBackend::Fa2, MhaPagedPrefillBackend::Fa3] {
            let uql = rows == 1 && paged_backend == MhaPagedPrefillBackend::Fa2;
            let options = MhaBatchPrefillCudarcOptions {
                paged_backend,
                causal: rows > 1,
                enable_pdl: true,
                enable_cuda_graph: rows == 1,
                fixed_uniform_q_len: uql,
                uniform_q_len: i64::from(uql),
                ..Default::default()
            };
            let plan = mha_batch_prefill_paged_cudarc_plan(
                &stream,
                &offsets,
                &kv_offsets,
                &[kv],
                &mut float_ws,
                &mut int_ws,
                &mut host_ws,
                heads,
                kv_heads,
                dim,
                dim,
                page,
                DType::BF16,
                options,
            )?;
            let mut launch = || {
                mha_batch_prefill_paged_cudarc_run(
                    &stream,
                    &plan,
                    &q,
                    &k,
                    &v,
                    &qo,
                    &kv_indptr,
                    &indices,
                    &last,
                    &mut float_ws,
                    &mut int_ws,
                    &mut out,
                    heads,
                    kv_heads,
                    dim,
                    dim,
                    page,
                    MhaQkvLayout::Nhd,
                    DType::BF16,
                    options,
                )
            };
            launch()?;
            stream.synchronize()?;
            // Measure device work alone, excluding planning, host calls and allocations.
            stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            launch()?;
            let graph = stream.end_capture(CUgraphInstantiate_flags(0))?.unwrap();
            for _ in 0..10 {
                graph.launch()?;
            }
            let mut times = Vec::new();
            for _ in 0..51 {
                start.record(&stream)?;
                graph.launch()?;
                stop.record(&stream)?;
                stop.synchronize()?;
                times.push(start.elapsed_ms(&stop)? * 1000.);
            }
            times.sort_by(f32::total_cmp);
            println!(
                "{rows},{kv},{paged_backend:?},{:.3},{:.3}",
                times[25], times[48]
            );
        }
    }
    Ok(())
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
