// SPDX-License-Identifier: Apache-2.0
//! Env-gated MoE routing-statistics collector (`ONECAT_MOE_ROUTE_STATS=1`).
//!
//! Calibration tool for the "hot experts pinned in VRAM" idea: gathers the per-expert
//! assignment histogram from the router's top-k ids and logs a coverage curve. The histogram
//! is aggregated across all MoE layers, i.e. a CONSERVATIVE bound for per-layer hot sets.
//!
//! Costs a device sync per router call, so it is strictly a calibration mode: default off.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DevicePtr, HostMutPtr, OnecatStream, stream_sync};

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("ONECAT_MOE_ROUTE_STATS").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

static HIST: OnceLock<Mutex<Vec<u64>>> = OnceLock::new();
static CALLS: AtomicU64 = AtomicU64::new(0);
/// Router calls between dumps: 40 MoE layers per forward, so 400 ~= 10 forwards.
const DUMP_EVERY: u64 = 400;

/// Records the expert ids of one router call. Returns silently unless the env is set.
pub(super) fn record(
    ids: &DeviceBuffer,
    num_tokens: i32,
    top_k: i32,
    num_experts: i32,
    stream: OnecatStream,
) -> Result<()> {
    // `num_tokens >= 32` keeps this off capture-shaped forwards: the readback needs a
    // stream sync, and a sync inside a CUDA Graph capture invalidates the capture (the same
    // reason `prof::Prof::start` skips decode). Prefill forwards also give ~8k assignments
    // each, so the sample is far richer.
    if !enabled() || num_tokens < 32 || top_k <= 0 || num_experts <= 0 {
        return Ok(());
    }
    let n = (num_tokens as usize).saturating_mul(top_k as usize);
    if n == 0 {
        return Ok(());
    }
    let mut host = vec![0i32; n];
    ops_mem::memcpy_d2h_host_async(
        HostMutPtr::from_mut_slice(&mut host),
        DevicePtr::from_buf(ids),
        n * std::mem::size_of::<i32>(),
        stream,
    )?;
    stream_sync(stream)?;

    let hist = HIST.get_or_init(|| Mutex::new(vec![0u64; num_experts as usize]));
    {
        let mut guard = hist.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() != num_experts as usize {
            guard.resize(num_experts as usize, 0);
        }
        for id in host {
            if id >= 0 && (id as usize) < guard.len() {
                guard[id as usize] += 1;
            }
        }
    }

    let c = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    if c % DUMP_EVERY == 0 {
        dump();
    }
    Ok(())
}

/// Logs the coverage curve: how many of all assignments the top-N experts absorb.
fn dump() {
    let Some(hist) = HIST.get() else { return };
    let mut rows: Vec<(usize, u64)> = {
        let guard = hist.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v))
            .collect::<Vec<_>>()
    };
    let total: u64 = rows.iter().map(|r| r.1).sum();
    if total == 0 {
        return;
    }
    rows.sort_by_key(|r| std::cmp::Reverse(r.1));
    let mut cov = String::new();
    let mut acc: u64 = 0;
    for (rank, (_id, v)) in rows.iter().enumerate() {
        acc += v;
        if matches!(rank + 1, 1 | 4 | 8 | 10 | 16 | 24 | 32 | 48 | 64 | 96 | 128) {
            cov.push_str(&format!(
                " top{}={:.1}%",
                rank + 1,
                (acc as f64) * 100.0 / (total as f64)
            ));
        }
    }
    let top: Vec<usize> = rows.iter().take(16).map(|r| r.0).collect();
    let calls = CALLS.load(Ordering::Relaxed);
    tracing::info!(
        "ROUTE_STATS calls={calls} assignments={total} experts={} coverage:{cov} top16={top:?}",
        rows.len()
    );
}
