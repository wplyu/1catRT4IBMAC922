// SPDX-License-Identifier: Apache-2.0
//! Env-gated phase profiler for the Qwen4 target forward (`ONECAT_PREFILL_PROFILE=1|2`).
//!
//! `=1` stream-synchronises at every phase boundary: accurate attribution (some pipeline
//! distortion, negligible for multi-thousand-token prefills). `=2` only reads the host clock, so
//! the reported numbers are CPU enqueue time per phase — useful for decode steps, where a sync
//! would cost as much as the step itself.

use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use onecat_ops::{OnecatStream, stream_sync};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    Sync,
    Cpu,
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("ONECAT_PREFILL_PROFILE") {
        Ok(v) if v == "1" || v.eq_ignore_ascii_case("true") => Mode::Sync,
        Ok(v) if v == "2" || v.eq_ignore_ascii_case("cpu") => Mode::Cpu,
        _ => Mode::Off,
    })
}

// Per-rank-thread accumulator: each of the `world_size` rank threads reports only its own
// numbers, so a rank's lockstep wait inside an all-reduce is distinguishable from the
// communication itself (and an uneven TP shard shows up as a rank-to-rank skew).
thread_local! {
    static ACC: std::cell::RefCell<Vec<(&'static str, u64, u64)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn add(label: &'static str, ns: u64) {
    ACC.with(|a| {
        let mut guard = a.borrow_mut();
        if let Some(e) = guard.iter_mut().find(|e| e.0 == label) {
            e.1 += ns;
            e.2 += 1;
        } else {
            guard.push((label, ns, 1));
        }
    });
}

/// `ONECAT_PROFILE_DECODE=1` also profiles decode-shaped forwards (`num_tokens < 32`).
/// REQUIRES `--no-cudagraph`: a stream sync inside a CUDA Graph capture invalidates the
/// capture (`cudaErrorStreamCaptureInvalidated`), which is why decode is skipped by default.
fn decode_profile_enabled() -> bool {
    static DEC: OnceLock<bool> = OnceLock::new();
    *DEC.get_or_init(|| {
        matches!(
            std::env::var("ONECAT_PROFILE_DECODE").as_deref(),
            Ok("1") | Ok("true") | Ok("cpu")
        )
    })
}

thread_local! {
    /// Per-rank-thread mark clock: the outer phase marks and the sub-phase marks below
    /// share one timestamp so nothing is double counted and `total` stays the forward time.
    static CLK: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) };
    static SYNC_AT_MARKS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Sub-phase mark, callable from anywhere in the forward (hc / gdn / qsa / moe / dcp).
/// No-op unless a [`Prof::start`] on this thread armed the clock.
pub(crate) fn mark_sub(stream: OnecatStream, label: &'static str) {
    CLK.with(|c| {
        let Some(t) = c.get() else { return };
        if SYNC_AT_MARKS.with(|s| s.get()) {
            let _ = stream_sync(stream);
        }
        let now = Instant::now();
        add(label, now.duration_since(t).as_nanos() as u64);
        c.set(Some(now));
    });
}

pub(super) struct Prof {
    mode: Mode,
}

impl Prof {
    /// Only eager prefill forwards are profiled: CUDA Graph capture replays decode-shaped
    /// forwards (buckets `[1,2,4]` x verify width), and a stream sync inside a capture
    /// invalidates it (`cudaErrorStreamCaptureInvalidated`).
    pub(super) fn start(num_tokens: i32) -> Self {
        let mode = if num_tokens >= 32 {
            mode()
        } else if decode_profile_enabled() {
            Mode::Sync
        } else {
            Mode::Off
        };
        CLK.with(|c| {
            c.set(if mode == Mode::Off {
                None
            } else {
                Some(Instant::now())
            })
        });
        SYNC_AT_MARKS.with(|s| s.set(mode == Mode::Sync));
        Self { mode }
    }

    pub(super) fn mark(&mut self, stream: OnecatStream, label: &'static str) {
        if self.mode == Mode::Off {
            return;
        }
        mark_sub(stream, label);
    }

    pub(super) fn dump(&mut self, tag: &str, num_tokens: i32) {
        if self.mode == Mode::Off {
            return;
        }
        let mut rows = ACC.with(|a| a.borrow().clone());
        rows.sort_by_key(|r| std::cmp::Reverse(r.1));
        let total: u64 = rows.iter().map(|r| r.1).sum();
        let mut s = format!(
            "PROF {tag} tokens={num_tokens} total={:.1}ms",
            total as f64 / 1e6
        );
        for (name, ns, cnt) in rows {
            s.push_str(&format!(" {name}={:.2}ms/{cnt}", ns as f64 / 1e6));
        }
        ACC.with(|a| a.borrow_mut().clear());
        tracing::info!("{s}");
    }
}

