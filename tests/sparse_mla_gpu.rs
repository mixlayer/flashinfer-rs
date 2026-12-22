#![cfg(feature = "cudarc")]

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream, sys};
use flashinfer_rs::sparse_mla::{
    SparseMlaSm120KvScaleFormat, sparse_mla_sm120_cudarc_plan, sparse_mla_sm120_cudarc_run,
};
use half::bf16;

#[test]
fn sparse_mla_sm120_reads_masked_physical_pages_for_each_scale_format() {
    if std::env::var("FLASHINFER_RS_RUN_GPU_TESTS").as_deref() != Ok("1") {
        return;
    }
    let context = CudaContext::new(0).unwrap();
    if !matches!(context.compute_capability().unwrap(), (12, 0 | 1)) {
        return;
    }
    // SAFETY: all buffers, launches and graph replays use the same stream.
    unsafe { context.disable_event_tracking() };
    let stream = context.new_stream().unwrap();
    use SparseMlaSm120KvScaleFormat::*;
    check_scale_format(&stream, ArbitraryFp32, [0.75, 1.5]);
    check_scale_format(&stream, Pow2Fp32, [0.5, 2.0]);
    check_scale_format(&stream, Auto, [0.5, 2.0]);
}

fn check_scale_format(
    stream: &Arc<CudaStream>,
    kv_scale_format: SparseMlaSm120KvScaleFormat,
    values: [f32; 2],
) {
    // Two slots on separate pages. With one visible slot, attention must
    // reproduce its dequantized value, including non-power-of-two scales.
    let mut cache = vec![0u8; 2 * 64 * 656];
    let slots = [5, 67];
    for (slot, scale) in slots.into_iter().zip(values) {
        let row = &mut cache[slot * 656..][..656];
        row[..512].fill(0x38); // 1.0 in E4M3
        for block in row[512..528].chunks_exact_mut(4) {
            block.copy_from_slice(&scale.to_le_bytes());
        }
    }
    // The second key has a single nonzero RoPE coordinate. At scale 1/8
    // a query value of 8 gives logits 0 and 1 across the two pages.
    let rope = slots[1] * 656 + 528;
    cache[rope..rope + 2].copy_from_slice(&bf16::ONE.to_le_bytes());
    let cache = stream.clone_htod(&cache).unwrap();
    for (tokens, heads) in [
        (3, 8),
        (1, 64),
        (65, 4),
        (65, 8),
        (65, 16),
        (65, 32),
        (65, 64),
        (65, 128),
    ] {
        let topk = 2048;
        let plan =
            sparse_mla_sm120_cudarc_plan(stream, tokens, heads, topk, 64, kv_scale_format).unwrap();
        let (mid, mlse) = plan.workspace_lengths();
        let mut q = vec![bf16::ZERO; tokens * heads * 576];
        for query in q.chunks_exact_mut(576) {
            query[512] = bf16::from_f32(8.0);
        }
        let q = stream.clone_htod(&q).unwrap();
        let mut indices = vec![-1; tokens * topk];
        for (i, row) in indices.chunks_exact_mut(topk).enumerate() {
            row[0] = slots[usize::from(i % 3 == 1)] as i32;
            if i % 3 == 2 {
                row[topk - 1] = slots[1] as i32;
            }
        }
        let indices = stream.clone_htod(&indices).unwrap();
        let mut partial = stream.alloc_zeros::<bf16>(mid).unwrap();
        let mut partial_lse = stream.alloc_zeros::<f32>(mlse).unwrap();
        let mut output = stream.alloc_zeros::<bf16>(tokens * heads * 512).unwrap();
        let mut lse = stream.alloc_zeros::<f32>(tokens * heads).unwrap();
        // SAFETY: the two slots are both inside the cache. All other entries are -1.
        let mut launch = |output: &mut _| unsafe {
            sparse_mla_sm120_cudarc_run(
                stream,
                &plan,
                &q,
                &cache,
                &indices,
                &mut partial,
                &mut partial_lse,
                output,
                &mut lse,
                0.125,
            )
            .unwrap();
        };
        launch(&mut output);
        stream.memset_zeros(&mut output).unwrap();
        stream.synchronize().unwrap();
        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .unwrap();
        launch(&mut output);
        let graph = stream
            .end_capture(sys::CUgraphInstantiate_flags(0))
            .unwrap()
            .expect("captured sparse MLA graph");
        graph.launch().unwrap();
        let actual = stream.clone_dtoh(&output).unwrap();
        let lse = stream.clone_dtoh(&lse).unwrap();
        for (i, row) in actual.chunks_exact(heads * 512).enumerate() {
            let e = std::f32::consts::E;
            let (expected, logsumexp) = match i % 3 {
                0 => (values[0], 0.0),
                1 => (values[1], 1.0),
                _ => ((values[0] + values[1] * e) / (1.0 + e), (1.0 + e).ln()),
            };
            for &v in &lse[i * heads..(i + 1) * heads] {
                assert!((v - logsumexp).abs() < 0.03, "LSE {v} vs {logsumexp}");
            }
            for v in row {
                assert!(
                    (v.to_f32() - expected).abs() < 0.03,
                    "{tokens} x {heads}, row {i}: {v} vs {expected}"
                );
            }
        }
    }
}
