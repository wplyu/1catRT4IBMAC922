// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — High-throughput .1cw weight loader:
// Balanced pread + posix_fadvise(SEQUENTIAL) + conditional DONTNEED (<32 GiB host RAM)
// + double-buffered PinnedRing H2D + NVLink P2P broadcast + in-arena GPU QPN2 repacking.

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, HostMappedBuffer, OnecatDtype, OnecatGgmlType,
    OnecatQuantLayout, PinnedRing, Session, stream_sync,
};
use tracing::info;

use crate::format::{ONECW_FLAG_REPLICATED_OMITTED, OnecwHeader, OnecwManifest};
use crate::loader_io::{
    advise_dontneed, advise_sequential, infer_wna16_group_sizes, pread_parallel,
    repack_nvfp4_in_arena, repack_wna16_in_arena, should_evict_page_cache,
};
use crate::onecw_writer::OnecwFile;

#[derive(Debug, Clone)]
pub struct LoadedTensor {
    pub name: String,
    pub offset: u64,
    pub nbytes: u64,
    pub dtype: OnecatDtype,
    pub ggml_type: Option<OnecatGgmlType>,
    pub layout: OnecatQuantLayout,
    pub shape: Vec<i64>,
    pub replicated: bool,
    pub global_scale: f32,
    pub quant_group_size: i32,
}

#[derive(Debug, Clone, Default)]
pub struct LoadTimings {
    pub header_s: f64,
    pub pread_h2d_s: f64,
    pub broadcast_s: f64,
    pub repack_s: f64,
    pub total_load_s: f64,
    pub file_bytes_read: u64,
    pub arena_bytes: u64,
    pub replicated_bytes: u64,
    pub repacked_tensors: usize,
    /// Bytes of MoE expert weights kept in device-mapped host DRAM (0 when offload is off).
    pub host_arena_bytes: u64,
}

impl LoadTimings {
    pub fn gb_per_s(&self) -> f64 {
        if self.pread_h2d_s > 0.0 {
            (self.file_bytes_read as f64) / 1e9 / self.pread_h2d_s
        } else {
            0.0
        }
    }
}

pub struct LoadOptions {
    pub loader_threads: usize,
    pub ring_slots: u32,
    pub chunk_bytes: usize,
    pub repack_qpn2: bool,
    pub strict_plan: bool,
    /// MoE layer ids whose routed-expert tensors (`….mlp.experts.*`) are loaded into
    /// device-mapped host DRAM instead of the VRAM arena, freeing VRAM for the KV pool.
    /// Routed-expert ids are `0..num_hidden_layers`; the standalone MTP drafter layer is
    /// [`MTP_LAYER_ID_BASE`] + its index. Empty disables offload (legacy single arena).
    pub offload_moe_layers: Vec<usize>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            loader_threads: 2,
            ring_slots: 4,
            chunk_bytes: 16 * 1024 * 1024, // 16 MiB per pinned ring slot
            repack_qpn2: true,
            strict_plan: true,
            offload_moe_layers: Vec::new(),
        }
    }
}

/// Layer-id base for the standalone MTP drafter layer's routed-expert tensors when
/// selecting host-offload candidates (`mtp.layers.N.mlp.experts.*` -> `BASE + N`).
pub const MTP_LAYER_ID_BASE: usize = 10_000;

/// Layer-id marker for the replicated vision tower's tensors (`visual.*`) when selecting
/// host-offload candidates. The tower is read only for image inputs, so text-only serving
/// pays nothing while it frees ~0.89 GB of VRAM on every rank.
pub const VISION_LAYER_ID: usize = 20_000;

/// Layer-id marker for the replicated input-embedding table (`embed_tokens.weight`,
/// 248320 x 2048 fp16 = 1.017 GB on EVERY rank). It is a single 4 KB row gather per token,
/// so a device-mapped host copy costs nothing in the hot path (~4 MB per 1024-token prefill
/// chunk) while freeing ~1.0 GB of VRAM per rank.
pub const EMBED_LAYER_ID: usize = 30_000;

/// Maps a manifest tensor name to its offload-region id: `layers.N` / `mtp.layers.N` routed
/// experts -> their layer id, `visual.*` -> [`VISION_LAYER_ID`].
pub fn offload_region_id(name: &str) -> Option<usize> {
    if name.starts_with("visual.") || name.starts_with("vision.") {
        return Some(VISION_LAYER_ID);
    }
    if name.starts_with("embed_tokens.") || name.starts_with("model.embed_tokens.") {
        return Some(EMBED_LAYER_ID);
    }
    experts_offload_layer_id(name)
}

/// 256B tensor alignment used by the `.1cw` arena layout.
const ARENA_TENSOR_ALIGN: usize = 256;

/// Parses an MoE-offload layer spec: `all`, `mtp` / `mtpN` for the standalone MTP drafter
/// layer(s), and/or comma-separated `N` or `A-B` routed-MoE layer id ranges.
/// Malformed tokens are rejected so a typo never silently disables the offload.
pub fn parse_offload_moe_layers(spec: &str, num_layers: usize) -> Result<Vec<usize>> {
    let mut out: Vec<usize> = Vec::new();
    for tok in spec.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let lower = t.to_ascii_lowercase();
        if lower == "all" {
            out.extend(0..num_layers);
        } else if lower == "vision" || lower == "visual" {
            out.push(VISION_LAYER_ID);
        } else if lower == "embed" || lower == "embed_tokens" || lower == "embedding" {
            out.push(EMBED_LAYER_ID);
        } else if lower == "mtp" {
            out.push(MTP_LAYER_ID_BASE);
        } else if let Some(rest) = lower.strip_prefix("mtp") {
            let n: usize = rest
                .trim()
                .parse()
                .with_context(|| format!("invalid offload spec token '{t}'"))?;
            out.extend((0..n).map(|i| MTP_LAYER_ID_BASE + i));
        } else if let Some((a, b)) = lower.split_once('-') {
            let a: usize = a
                .trim()
                .parse()
                .with_context(|| format!("invalid offload spec token '{t}'"))?;
            let b: usize = b
                .trim()
                .parse()
                .with_context(|| format!("invalid offload spec token '{t}'"))?;
            if a > b {
                bail!("invalid offload range '{t}': start > end");
            }
            out.extend(a..=b);
        } else {
            let n: usize = lower
                .parse()
                .with_context(|| format!("invalid offload spec token '{t}'"))?;
            out.push(n);
        }
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// Reads `ONECAT_OFFLOAD_MOE_LAYERS` (e.g. `0-9`, `all`, `0-9,mtp`) and validates every
/// routed-expert id against `num_layers`. Empty/unset means no offload.
pub fn offload_moe_layers_from_env(num_layers: usize) -> Result<Vec<usize>> {
    let spec = match std::env::var("ONECAT_OFFLOAD_MOE_LAYERS") {
        Ok(s) if !s.trim().is_empty() => s,
        _ => return Ok(Vec::new()),
    };
    let ids = parse_offload_moe_layers(&spec, num_layers)?;
    for &id in &ids {
        if id != VISION_LAYER_ID && id != EMBED_LAYER_ID && id >= num_layers && id < MTP_LAYER_ID_BASE {
            bail!(
                "ONECAT_OFFLOAD_MOE_LAYERS: layer id {id} out of range \
                 (num_hidden_layers={num_layers}; use {MTP_LAYER_ID_BASE} or 'mtp' for the MTP drafter layer)"
            );
        }
    }
    Ok(ids)
}

#[inline]
fn arena_align_up(v: usize) -> usize {
    (v + ARENA_TENSOR_ALIGN - 1) & !(ARENA_TENSOR_ALIGN - 1)
}

/// Returns the MoE layer id when `name` is one of that layer's *routed-expert* tensors
/// (`….mlp.experts.*`). Router (`mlp.gate.*`) and shared-expert tensors are excluded on
/// purpose: they are touched by every token and must stay in VRAM.
pub fn experts_offload_layer_id(name: &str) -> Option<usize> {
    let idx = name.find(".mlp.experts.")?;
    let prefix = &name[..idx];
    if let Some(rest) = prefix.strip_prefix("layers.") {
        return rest.parse::<usize>().ok();
    }
    if let Some(rest) = prefix.strip_prefix("mtp.layers.") {
        return rest.parse::<usize>().ok().map(|i| MTP_LAYER_ID_BASE + i);
    }
    None
}

/// One contiguous range of the `.1cw` payload, routed either into the VRAM arena or into
/// the device-mapped host arena.
#[derive(Debug, Clone, Copy)]
struct PayloadSegment {
    /// Offset relative to `header.data_offset`.
    src_rel: u64,
    len: usize,
    dst_host: bool,
    dst_off: usize,
}

/// Result of planning where every tensor lives (VRAM arena vs device-mapped host arena),
/// plus the payload copy segments that realise that plan.
#[derive(Debug, Clone)]
struct OffloadPlan {
    gpu_arena_bytes: usize,
    /// Replicated prefix bytes after compaction (what ranks > 0 receive over NVLink).
    replicated_bytes: usize,
    host_arena_bytes: usize,
    /// Prefix bytes inside the *host* arena: replicated tensors that were offloaded (the
    /// vision tower and/or the input embedding table). They exist only in rank 0's shard
    /// (ranks > 0 omit the replicated prefix) and are broadcast like the VRAM prefix.
    host_replicated_bytes: usize,
    /// New VRAM-arena offset per manifest tensor (`None` = keep the manifest offset,
    /// i.e. the replicated prefix or a host-resident tensor).
    gpu_offsets: Vec<Option<usize>>,
    /// Host-arena offset per manifest tensor (`Some` = offloaded to host DRAM).
    host_offsets: Vec<Option<usize>>,
    segments: Vec<PayloadSegment>,
    offloaded_tensors: usize,
}

/// Builds the VRAM/host arena split plan.
///
/// Invariants kept: the replicated prefix `[0..replicated_bytes)` stays byte-identical
/// (ranks > 0 receive it over NVLink at the same offsets), every tensor keeps 256B
/// alignment, and no replicated tensor may be offloaded.
fn build_offload_plan(
    manifest: &OnecwManifest,
    payload_base: usize,
    file_data_bytes: usize,
    offload_ids: &[usize],
) -> Result<OffloadPlan> {
    let n = manifest.tensors.len();
    if offload_ids.is_empty() {
        // Legacy layout: one contiguous payload stream into the original arena offsets.
        let mut segments = Vec::new();
        if file_data_bytes > 0 {
            segments.push(PayloadSegment {
                src_rel: 0,
                len: file_data_bytes,
                dst_host: false,
                dst_off: payload_base,
            });
        }
        return Ok(OffloadPlan {
            gpu_arena_bytes: manifest.arena_bytes as usize,
            replicated_bytes: manifest.replicated_bytes as usize,
            host_arena_bytes: 0,
            host_replicated_bytes: 0,
            gpu_offsets: vec![None; n],
            host_offsets: vec![None; n],
            segments,
            offloaded_tensors: 0,
        });
    }

    let replicated_bytes = manifest.replicated_bytes as usize;
    if replicated_bytes % ARENA_TENSOR_ALIGN != 0 {
        bail!(
            "replicated prefix {} is not {}-byte aligned; refusing host offload",
            replicated_bytes,
            ARENA_TENSOR_ALIGN
        );
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| manifest.tensors[i].offset);

    let mut gpu_offsets = vec![None; n];
    let mut host_offsets = vec![None; n];
    let mut segments: Vec<PayloadSegment> = Vec::new();
    // Compaction starts at 0: replicated (prefix) tensors are laid out first, in manifest
    // order, followed by the rank's own VRAM tensors. Because every rank's replicated tensor
    // table is byte-identical, the compacted prefix ends at the same offset on all ranks and
    // the NVLink broadcast stays a single contiguous copy.
    let mut gpu_cursor = 0usize;
    let mut prefix_end = 0usize;
    let mut host_cursor = 0usize;
    let mut offloaded_tensors = 0usize;
    let mut host_prefix_end = 0usize;

    for &i in &order {
        let tm = &manifest.tensors[i];
        let t_off = tm.offset as usize;
        let nb = tm.nbytes as usize;
        let end = t_off
            .checked_add(nb)
            .ok_or_else(|| anyhow::anyhow!("arena offset overflow for '{}'", tm.name))?;
        let want_offload = offload_region_id(&tm.name).is_some_and(|id| offload_ids.contains(&id));
        let in_prefix = end <= replicated_bytes;

        if in_prefix && !tm.replicated {
            bail!(
                "tensor '{}' sits inside the replicated prefix {} but is not marked replicated",
                tm.name,
                replicated_bytes
            );
        }

        let (dst_host, dst_off) = if want_offload {
            let off = host_cursor;
            host_cursor = arena_align_up(host_cursor + nb);
            host_offsets[i] = Some(off);
            offloaded_tensors += 1;
            if in_prefix {
                // Prefix tensors come first in manifest order, so the offloaded ones form a
                // contiguous [0, host_prefix_end) run at the head of the host arena.
                host_prefix_end = host_cursor;
            }
            (true, off)
        } else {
            let off = gpu_cursor;
            gpu_cursor = arena_align_up(gpu_cursor + nb);
            gpu_offsets[i] = Some(off);
            if in_prefix {
                // Prefix tensors are processed first (sorted by offset); the last one closes
                // the compacted replicated region.
                prefix_end = gpu_cursor;
            }
            (false, off)
        };

        if t_off >= payload_base && nb > 0 {
            push_segment(
                &mut segments,
                PayloadSegment {
                    src_rel: (t_off - payload_base) as u64,
                    len: nb,
                    dst_host,
                    dst_off,
                },
            );
        }
    }

    let gpu_arena_bytes = arena_align_up(gpu_cursor).max(prefix_end);
    let host_arena_bytes = arena_align_up(host_cursor);
    Ok(OffloadPlan {
        gpu_arena_bytes,
        replicated_bytes: prefix_end,
        host_arena_bytes,
        host_replicated_bytes: host_prefix_end,
        gpu_offsets,
        host_offsets,
        segments,
        offloaded_tensors,
    })
}

/// Appends a payload segment, coalescing contiguous runs that keep the same destination
/// address space and adjacency (keeps the payload read as sequential as the layout allows).
fn push_segment(segments: &mut Vec<PayloadSegment>, seg: PayloadSegment) {
    if let Some(last) = segments.last_mut()
        && last.dst_host == seg.dst_host
        && last.src_rel + last.len as u64 == seg.src_rel
        && last.dst_off + last.len == seg.dst_off
    {
        last.len += seg.len;
        return;
    }
    segments.push(seg);
}

/// Owns the contiguous 256B-aligned VRAM Weight Arena for one GPU rank, plus
/// (optionally) a device-mapped host DRAM arena holding the MoE expert shards that were
/// offloaded by [`LoadOptions::offload_moe_layers`].
pub struct WeightArena {
    arena: DeviceBuffer,
    /// Device-mapped (zero-copy) host DRAM arena for offloaded MoE expert shards.
    host: Option<HostMappedBuffer>,
    /// Unified-offset boundary: offsets `>= split_base` live in `host`, below in `arena`.
    split_base: usize,
    pack_dir: PathBuf,
    pub header: OnecwHeader,
    pub manifest: OnecwManifest,
    pub tensors: HashMap<String, LoadedTensor>,
    pub timings: LoadTimings,
}

unsafe impl Send for WeightArena {}
// SAFETY: `WeightArena` is immutable after load and all weight accesses are read-only
// GPU tensor reads synchronized across concurrent CUDA streams.
unsafe impl Sync for WeightArena {}

impl WeightArena {
    pub fn rank_file_path(pack_dir: &Path, rank: usize) -> PathBuf {
        pack_dir.join(format!("rank{rank}.1cw"))
    }

    pub fn read_header_and_manifest(path: &Path) -> Result<(OnecwHeader, OnecwManifest)> {
        let (_, header, manifest) = OnecwFile::read_metadata(path)?;
        Ok((header, manifest))
    }

    /// Check every local shard before starting any NVLink broadcasts.
    pub fn validate_pack(dir: &Path, tp: usize, pp: usize, stage: usize) -> Result<()> {
        for rank in 0..tp {
            let path = Self::rank_file_path(dir, rank);
            let (_, h) = OnecwHeader::open(&path)?;
            if (
                h.rank as usize,
                h.world_size as usize,
                h.tp_size as usize,
                h.pp_size as usize,
                h.reserved as usize,
            ) != (rank, tp, tp, pp, stage)
            {
                bail!(
                    "{}",
                    crate::preflight::format_pack_mismatch_error(&path, &h, rank, tp, pp, stage)
                );
            }
        }
        Ok(())
    }

    /// Streams `rank{rank}.1cw` into a single 256B-aligned VRAM Weight Arena,
    /// broadcasts replicated weights over NVLink when `world_size > 1`, and optionally
    /// repacks NVFP4 raw weights in-place to SM70 QPN2 layout.
    pub fn load_rank(
        sess: &Session,
        comm: Option<&Comm>,
        pack_dir: &Path,
        rank: usize,
        world_size: usize,
        opts: &LoadOptions,
    ) -> Result<Self> {
        let t_total = Instant::now();
        let path = Self::rank_file_path(pack_dir, rank);

        let t_hdr = Instant::now();
        let (file, header, manifest) = OnecwFile::read_metadata(&path)?;
        if header.rank as usize != rank {
            bail!(
                "{} has header.rank={}, expected rank={rank}",
                path.display(),
                header.rank
            );
        }
        if header.world_size as usize != world_size {
            bail!(
                "{} was packed for world_size={}, current world_size={world_size}",
                path.display(),
                header.world_size
            );
        }
        let header_s = t_hdr.elapsed().as_secs_f64();

        let file_data_bytes = header.data_bytes as usize;
        let arena_dst_base_offset = manifest.file_data_offset_in_arena as usize;
        // Plan the VRAM / host-DRAM split up front: offloaded MoE expert shards are placed in
        // device-mapped pinned host memory (node0 8-channel DRAM on AC922) so their VRAM is
        // freed for the KV cache. Empty `offload_moe_layers` keeps the legacy single arena.
        let plan = build_offload_plan(
            &manifest,
            arena_dst_base_offset,
            file_data_bytes,
            &opts.offload_moe_layers,
        )?;
        let arena_bytes = plan.gpu_arena_bytes;
        if plan.gpu_arena_bytes + plan.host_arena_bytes == 0 {
            bail!("empty weight arena plan on rank {rank}");
        }
        let arena = sess.alloc_buffer(arena_bytes).with_context(|| {
            format!(
                "failed to allocate {:.2} GiB VRAM Weight Arena on rank {rank}",
                arena_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            )
        })?;
        // Host-mapped (zero-copy) arena for offloaded expert shards. Allocate BEFORE any
        // KV/scratch reservation: cudaHostAlloc(Mapped) needs a little device headroom.
        let host_arena = if plan.host_arena_bytes > 0 {
            Some(
                HostMappedBuffer::alloc(sess, plan.host_arena_bytes).with_context(|| {
                    format!(
                        "failed to allocate {:.2} GiB device-mapped host weight arena on rank {rank}",
                        plan.host_arena_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                    )
                })?,
            )
        } else {
            None
        };
        let split_base = arena_bytes;
        if plan.offloaded_tensors > 0 {
            info!(
                rank,
                offloaded_tensors = plan.offloaded_tensors,
                host_arena_gb = format_args!("{:.2}", plan.host_arena_bytes as f64 / 1e9),
                vram_arena_gb = format_args!("{:.2}", plan.gpu_arena_bytes as f64 / 1e9),
                layers = ?opts.offload_moe_layers,
                "offloading MoE expert weight shards to device-mapped host DRAM"
            );
        }

        // 1. Stream this rank's contiguous file payload using multi-threaded pread + PinnedRing H2D
        let t_io = Instant::now();
        let file = Arc::new(file);
        let ple_evict_bytes = compute_ple_evict_bytes(pack_dir, world_size, file_data_bytes as u64);
        let ple_evict = ple_evict_bytes > 0;
        let ple_retain_bytes = if ple_evict {
            let raw_retain_end = header
                .data_offset
                .saturating_add((file_data_bytes as u64).saturating_sub(ple_evict_bytes));
            let aligned_retain_end = raw_retain_end & !4095u64;
            aligned_retain_end.saturating_sub(header.data_offset) as usize
        } else {
            file_data_bytes
        };
        let mut actual_evict_bytes = 0u64;
        if file_data_bytes > 0 {
            let low_ram_evict = should_evict_page_cache() || is_low_ram_cgroup();
            if !low_ram_evict {
                // Enable aggressive kernel readahead throughout the sequential pread pass;
                // when `ple_evict` is set we stream-drop only the over-budget tail past
                // `ple_retain_bytes` so host-resident PLE tables keep full RAM headroom while
                // preserving as much reusable `.1cw` page cache as fits safely (RSI-0072).
                advise_sequential(&file, header.data_offset, file_data_bytes as u64);
            }

            let chunk_bytes = opts.chunk_bytes.max(1024 * 1024);
            let ring = PinnedRing::new(sess, opts.ring_slots.max(2), chunk_bytes)?;
            let copy_stream = sess.copy_stream();
            let n_threads = opts.loader_threads.clamp(1, 32);

            let mut payload_done = 0usize;
            for seg in &plan.segments {
                let mut seg_done = 0usize;
                while seg_done < seg.len {
                    let this_len = (seg.len - seg_done).min(chunk_bytes);
                    let rel = seg.src_rel + seg_done as u64;
                    let file_off = header.data_offset + rel;

                    if seg.dst_host {
                        // Host-resident (offloaded) expert shard: pread straight into the
                        // device-mapped pinned host arena — no H2D staging, no VRAM touched.
                        let host =
                            host_arena.as_ref().ok_or_else(|| {
                                anyhow::anyhow!("host weight segment without host arena")
                            })?;
                        let dst = host.offset_mut_ptr(seg.dst_off + seg_done) as *mut u8;
                        pread_parallel(&file, dst, file_off, this_len, n_threads)?;
                        if low_ram_evict || ple_evict {
                            advise_dontneed(&file, file_off, this_len as u64);
                        }
                    } else {
                        let (slot_idx, host_ptr) = ring.acquire()?;

                        // Balanced pread directly into the acquired pinned host buffer.
                        pread_parallel(&file, host_ptr, file_off, this_len, n_threads)?;

                        if low_ram_evict {
                            // Low-RAM host/container (<32 GiB): drop each chunk immediately to avoid OOM pressure.
                            advise_dontneed(&file, file_off, this_len as u64);
                        } else if ple_evict && payload_done + this_len > ple_retain_bytes {
                            // Stream-drop only the over-budget tail so reading large `.1cw` shards never
                            // displaces resident PLE/Engram tables or retained weight pages mid-load.
                            let evict_start = payload_done.min(ple_retain_bytes);
                            let evict_end = payload_done + this_len;
                            if evict_end > evict_start {
                                advise_dontneed(
                                    &file,
                                    header.data_offset + evict_start as u64,
                                    (evict_end - evict_start) as u64,
                                );
                            }
                        }

                        let dst_dev = DeviceMutPtr::from_raw_u64(
                            arena.offset_mut_ptr(seg.dst_off + seg_done) as u64,
                        );
                        ops_mem::pinned_ring_submit_h2d(
                            &ring,
                            slot_idx,
                            dst_dev,
                            this_len,
                            copy_stream,
                        )?;
                    }
                    seg_done += this_len;
                    payload_done += this_len;
                }
            }
            ring.sync_all()?;
            stream_sync(copy_stream)?;
            if low_ram_evict {
                actual_evict_bytes = file_data_bytes as u64;
            } else if ple_evict {
                if ple_retain_bytes == 0 {
                    ops_mem::fadvise_dontneed(&file, 0, 0);
                    actual_evict_bytes = file_data_bytes as u64;
                } else {
                    let tail_off = header.data_offset.saturating_add(ple_retain_bytes as u64);
                    ops_mem::fadvise_dontneed(&file, tail_off as i64, 0);
                    actual_evict_bytes = (file_data_bytes - ple_retain_bytes) as u64;
                }
            }
        }
        let pread_h2d_s = t_io.elapsed().as_secs_f64();

        // 2. Replicate shared tensors [0..replicated_bytes) from rank 0 over NVLink P2P
        let t_bcast = Instant::now();
        // Compacted prefix length from the offload plan (identical on every rank).
        let replicated_bytes = plan.replicated_bytes;
        let needs_broadcast = world_size > 1
            && replicated_bytes > 0
            && (header.flags & ONECW_FLAG_REPLICATED_OMITTED != 0
                || manifest.file_data_offset_in_arena > 0);
        if needs_broadcast {
            let comm = comm.ok_or_else(|| {
                anyhow::anyhow!(
                    "rank {rank} requires NVLink broadcast for {} replicated bytes, but Comm is None",
                    replicated_bytes
                )
            })?;
            let comm_stream = sess.comm_stream();
            ops_comm::broadcast(
                comm,
                DeviceMutPtr::from_buf(&arena),
                replicated_bytes,
                0,
                comm_stream,
            )?;
            stream_sync(comm_stream)?;
        }
        // 2b. Replicate the *host* arena's offloaded-replicated prefix (e.g. the input
        // embedding table): those tensors live only in rank 0's shard, so ranks > 0 would
        // otherwise read uninitialised host memory.
        if world_size > 1 && plan.host_replicated_bytes > 0 {
            let comm = comm.ok_or_else(|| {
                anyhow::anyhow!(
                    "rank {rank} requires NVLink broadcast for {} offloaded replicated bytes, but Comm is None",
                    plan.host_replicated_bytes
                )
            })?;
            let host = host_arena.as_ref().ok_or_else(|| {
                anyhow::anyhow!("rank {rank}: host replicated prefix without a host arena")
            })?;
            let comm_stream = sess.comm_stream();
            ops_comm::broadcast(
                comm,
                DeviceMutPtr::from_raw_u64(host.device_mut_ptr() as usize as u64),
                plan.host_replicated_bytes,
                0,
                comm_stream,
            )?;
            stream_sync(comm_stream)?;
        }
        let broadcast_s = t_bcast.elapsed().as_secs_f64();

        // 3. Build tensor lookup table
        let mut tensors = HashMap::with_capacity(manifest.tensors.len());
        for (ti, tm) in manifest.tensors.iter().enumerate() {
            // Unified offset space: `< split_base` = VRAM arena, `>= split_base` = host-DRAM arena.
            let offset = if let Some(h) = plan.host_offsets[ti] {
                (split_base + h) as u64
            } else if let Some(g) = plan.gpu_offsets[ti] {
                g as u64
            } else {
                tm.offset
            };
            let lt = LoadedTensor {
                name: tm.name.clone(),
                offset,
                nbytes: tm.nbytes,
                dtype: tm.parse_dtype()?,
                ggml_type: tm.parse_ggml_type(),
                layout: tm.parse_layout()?,
                shape: tm.shape.clone(),
                replicated: tm.replicated,
                global_scale: tm.global_scale,
                quant_group_size: 0,
            };
            tensors.insert(tm.name.clone(), lt);
        }
        infer_wna16_group_sizes(&manifest.tensors, &mut tensors);

        // 4. Optional GPU in-arena repacking for NVFP4_RAW -> QPN2 and WNA16 ROW_MAJOR -> AWQ_QPN
        let t_repack = Instant::now();
        let mut repacked_tensors = 0usize;
        if opts.repack_qpn2 {
            repacked_tensors = repack_nvfp4_in_arena(
                sess,
                &arena,
                host_arena.as_ref(),
                split_base,
                &manifest.tensors,
                &mut tensors,
                opts.strict_plan,
            )?;
            repacked_tensors += repack_wna16_in_arena(
                sess,
                &arena,
                host_arena.as_ref(),
                split_base,
                &manifest.tensors,
                &mut tensors,
                opts.strict_plan,
            )?;
        }
        let repack_s = t_repack.elapsed().as_secs_f64();

        let timings = LoadTimings {
            header_s,
            pread_h2d_s,
            broadcast_s,
            repack_s,
            total_load_s: t_total.elapsed().as_secs_f64(),
            file_bytes_read: header.data_bytes,
            arena_bytes: manifest.arena_bytes,
            replicated_bytes: manifest.replicated_bytes,
            repacked_tensors,
            host_arena_bytes: plan.host_arena_bytes as u64,
        };

        info!(
            rank,
            file_gb = format_args!("{:.2}", timings.file_bytes_read as f64 / 1e9),
            pread_h2d_s = format_args!("{:.3}", timings.pread_h2d_s),
            gb_per_s = format_args!("{:.2}", timings.gb_per_s()),
            broadcast_s = format_args!("{:.3}", timings.broadcast_s),
            repack_s = format_args!("{:.3}", timings.repack_s),
            repacked = timings.repacked_tensors,
            ple_evict,
            ple_evict_gb = format_args!("{:.2}", actual_evict_bytes as f64 / 1e9),
            ple_retain_gb = format_args!(
                "{:.2}",
                timings.file_bytes_read.saturating_sub(actual_evict_bytes) as f64 / 1e9
            ),
            vram_arena_gb = format_args!("{:.2}", arena.len() as f64 / 1e9),
            host_weights_gb = format_args!("{:.2}", timings.host_arena_bytes as f64 / 1e9),
            "loaded .1cw weight arena"
        );

        Ok(Self {
            arena,
            host: host_arena,
            split_base,
            pack_dir: pack_dir.to_path_buf(),
            header,
            manifest,
            tensors,
            timings,
        })
    }

    pub fn pack_dir(&self) -> &Path {
        &self.pack_dir
    }

    /// Resolves a unified weight offset to the pointer kernels read: VRAM arena below
    /// `split_base`, device-mapped host DRAM at or above it (zero-copy over NVLink2/PCIe).
    #[inline]
    pub fn offset_ptr(&self, byte_offset: usize) -> *const c_void {
        if byte_offset >= self.split_base
            && let Some(host) = self.host.as_ref()
        {
            return host.offset_ptr(byte_offset - self.split_base);
        }
        self.arena.offset_ptr(byte_offset)
    }

    /// True when `byte_offset` lives in the host DRAM arena (offloaded expert shard).
    #[inline]
    pub fn is_host_resident(&self, byte_offset: usize) -> bool {
        byte_offset >= self.split_base && self.host.is_some()
    }

    pub fn get(&self, name: &str) -> Result<(&LoadedTensor, *const c_void)> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("missing tensor '{name}' in .1cw WeightArena"))?;
        let ptr = self.offset_ptr(meta.offset as usize);
        Ok((meta, ptr))
    }

    pub fn get_opt(&self, name: &str) -> Option<(&LoadedTensor, *const c_void)> {
        self.tensors
            .get(name)
            .map(|meta| (meta, self.offset_ptr(meta.offset as usize)))
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// VRAM bytes actually held by the weight arena on this rank (excludes host-offloaded
    /// expert shards, so the KV budget sees the VRAM this offload freed).
    pub fn arena_bytes(&self) -> usize {
        self.arena.len()
    }

    /// Host DRAM bytes holding offloaded MoE expert shards (0 when offload is disabled).
    pub fn host_arena_bytes(&self) -> usize {
        self.host.as_ref().map_or(0, |h| h.len())
    }

    /// Largest per-MoE-layer host-resident expert shard in bytes (256B-aligned sum of that
    /// layer's offloaded `….mlp.experts.*` tensors); 0 when nothing is host-resident.
    /// Sizes the VRAM prefill staging buffer that copies one layer's shard once per forward.
    pub fn max_host_layer_stage_bytes(&self) -> usize {
        if self.host.is_none() {
            return 0;
        }
        let mut per_layer: HashMap<&str, usize> = HashMap::new();
        for (name, lt) in &self.tensors {
            if !self.is_host_resident(lt.offset as usize) {
                continue;
            }
            let Some(cut) = name.find(".mlp.experts.") else {
                continue;
            };
            let key = &name[..cut];
            let e = per_layer.entry(key).or_insert(0usize);
            *e = arena_align_up(*e + lt.nbytes as usize);
        }
        per_layer
            .values()
            .copied()
            .max()
            .map(|v| v + 4096)
            .unwrap_or(0)
    }
}

/// Resolves a recorded PLE sidecar path strictly inside `pack_dir`.
///
/// Supports both new packs that store a relative filename (`"ple_ngram_fp8.bin"`) and legacy packs
/// that embedded an absolute build-time path (`"/old/dir/ple_ngram_fp8.bin"`) by extracting the
/// sidecar filename and resolving it exclusively under `pack_dir`. Never opens external paths or
/// parent-directory traversals.
pub fn resolve_local_ple_sidecar_path(pack_dir: &Path, recorded_path: &str) -> Result<PathBuf> {
    use std::path::Component;

    let trimmed = recorded_path.trim();
    if trimmed.is_empty() {
        bail!("empty PLE sidecar path in pack metadata");
    }
    let raw = Path::new(trimmed);
    if raw.is_absolute() {
        let name = raw.file_name().ok_or_else(|| {
            anyhow::anyhow!("invalid absolute PLE sidecar path '{trimmed}' (missing filename)")
        })?;
        if name.is_empty() || name == "." || name == ".." {
            bail!("invalid PLE sidecar filename in '{trimmed}'");
        }
        return Ok(pack_dir.join(name));
    }
    let mut rel = PathBuf::new();
    for comp in raw.components() {
        match comp {
            Component::Normal(part) => rel.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!(
                    "PLE sidecar path '{trimmed}' escapes pack directory '{}'",
                    pack_dir.display()
                );
            }
        }
    }
    if rel.as_os_str().is_empty() {
        bail!("invalid relative PLE sidecar path '{trimmed}'");
    }
    Ok(pack_dir.join(rel))
}

/// Resolves and validates a pack-local PLE sidecar file before mmap.
///
/// Rejects missing local sidecars (never falling back to external legacy paths), non-files, and
/// truncated or size-mismatched tables before inference can fault or panic.
pub fn validate_local_ple_sidecar(
    pack_dir: &Path,
    recorded_path: &str,
    num_rows: usize,
    row_dim: usize,
) -> Result<PathBuf> {
    let expected_bytes = (num_rows as u64)
        .checked_mul(row_dim as u64)
        .filter(|&n| n > 0)
        .ok_or_else(|| anyhow::anyhow!("invalid PLE table dimensions {num_rows}x{row_dim}"))?;
    let local_path = resolve_local_ple_sidecar_path(pack_dir, recorded_path)?;
    let meta = std::fs::metadata(&local_path).with_context(|| {
        format!(
            "missing local PLE sidecar '{}' in pack directory '{}' (metadata recorded '{}'; refusing external fallback)",
            local_path.display(),
            pack_dir.display(),
            recorded_path
        )
    })?;
    if !meta.is_file() {
        bail!(
            "local PLE sidecar '{}' is not a regular file",
            local_path.display()
        );
    }
    if meta.len() != expected_bytes {
        bail!(
            "invalid local PLE sidecar '{}' size: got {} bytes, expected {} bytes ({} rows x {} dim)",
            local_path.display(),
            meta.len(),
            expected_bytes,
            num_rows,
            row_dim
        );
    }
    Ok(local_path)
}

const PLE_PAGE_CACHE_HEADROOM_BYTES: u64 = 8 * 1024 * 1024 * 1024; // 8 GiB vs total/cgroup limit
const PLE_AVAIL_HEADROOM_BYTES: u64 = 4 * 1024 * 1024 * 1024; // 4 GiB vs live MemAvailable
const LOW_RAM_CGROUP_LIMIT_BYTES: u64 = 32 * 1024 * 1024 * 1024; // 32 GiB
#[cfg(any(target_os = "linux", test))]
const CGROUP_UNLIMITED_SENTINEL: u64 = 1u64 << 60;

#[derive(Debug, Clone, Copy, Default)]
struct HostMemSnapshot {
    mem_total_bytes: u64,
    mem_available_bytes: Option<u64>,
    cgroup_limit_bytes: Option<u64>,
    cgroup_available_bytes: Option<u64>,
}

fn detect_ple_file_bytes(pack_dir: &Path) -> u64 {
    let meta_path = pack_dir.join("ple_meta.json");
    if let Ok(text) = std::fs::read_to_string(&meta_path)
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&text)
        && let Some(table_file) = val.get("table_file").and_then(|v| v.as_str())
        && let Ok(local) = resolve_local_ple_sidecar_path(pack_dir, table_file)
        && let Ok(meta) = std::fs::metadata(&local)
    {
        return meta.len();
    }
    std::fs::metadata(pack_dir.join("ple_ngram_fp8.bin"))
        .map(|m| m.len())
        .unwrap_or(0)
}

fn total_rank_file_bytes(pack_dir: &Path, world_size: usize, fallback_rank_bytes: u64) -> u64 {
    let mut sum = 0u64;
    for r in 0..world_size.max(1) {
        if let Ok(meta) = std::fs::metadata(WeightArena::rank_file_path(pack_dir, r)) {
            sum = sum.saturating_add(meta.len());
        }
    }
    if sum > 0 {
        sum
    } else {
        fallback_rank_bytes.saturating_mul(world_size.max(1) as u64)
    }
}

#[cfg(any(target_os = "linux", test))]
fn parse_meminfo_snapshot(text: &str) -> Option<(u64, Option<u64>)> {
    let mut total = None;
    let mut avail = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:")
            && let Some(kb) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
        {
            total = Some(kb.saturating_mul(1024));
        } else if let Some(rest) = line.strip_prefix("MemAvailable:")
            && let Some(kb) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
        {
            avail = Some(kb.saturating_mul(1024));
        }
    }
    total.map(|t| (t, avail))
}

#[cfg(any(target_os = "linux", test))]
fn parse_cgroup_limit_bytes(text: &str) -> Option<u64> {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed == "max" {
        return None;
    }
    let bytes = trimmed.parse::<u64>().ok()?;
    (bytes > 0 && bytes < CGROUP_UNLIMITED_SENTINEL).then_some(bytes)
}

#[cfg(any(target_os = "linux", test))]
fn parse_cgroup_reclaimable_file_bytes(stat_text: &str) -> u64 {
    let mut active_file = 0u64;
    let mut inactive_file = 0u64;
    let mut v1_total_cache = 0u64;
    let mut v1_cache = 0u64;
    for line in stat_text.lines() {
        let mut parts = line.split_whitespace();
        let (Some(k), Some(v)) = (parts.next(), parts.next()) else {
            continue;
        };
        let Ok(val) = v.parse::<u64>() else {
            continue;
        };
        match k {
            "active_file" => active_file = val,
            "inactive_file" => inactive_file = val,
            "total_cache" => v1_total_cache = val,
            "cache" => v1_cache = val,
            _ => {}
        }
    }
    let v2 = active_file.saturating_add(inactive_file);
    if v2 > 0 {
        v2
    } else if v1_total_cache > 0 {
        v1_total_cache
    } else {
        v1_cache
    }
}

#[cfg(target_os = "linux")]
fn read_cgroup_memory_limits() -> (Option<u64>, Option<u64>) {
    // Cgroup v2 first
    if let Ok(max_txt) = std::fs::read_to_string("/sys/fs/cgroup/memory.max")
        && let Some(limit) = parse_cgroup_limit_bytes(&max_txt)
    {
        let avail = std::fs::read_to_string("/sys/fs/cgroup/memory.current")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|cur| {
                let file_cache = std::fs::read_to_string("/sys/fs/cgroup/memory.stat")
                    .ok()
                    .map_or(0, |st| parse_cgroup_reclaimable_file_bytes(&st));
                limit.saturating_sub(cur.saturating_sub(file_cache))
            });
        return (Some(limit), avail);
    }
    // Cgroup v1 fallback
    if let Ok(lim_txt) = std::fs::read_to_string("/sys/fs/cgroup/memory/memory.limit_in_bytes")
        && let Some(limit) = parse_cgroup_limit_bytes(&lim_txt)
    {
        let avail = std::fs::read_to_string("/sys/fs/cgroup/memory/memory.usage_in_bytes")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|cur| {
                let file_cache = std::fs::read_to_string("/sys/fs/cgroup/memory/memory.stat")
                    .ok()
                    .map_or(0, |st| parse_cgroup_reclaimable_file_bytes(&st));
                limit.saturating_sub(cur.saturating_sub(file_cache))
            });
        return (Some(limit), avail);
    }
    (None, None)
}

#[cfg(target_os = "linux")]
fn read_host_mem_snapshot() -> Option<HostMemSnapshot> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let (mem_total_bytes, mem_available_bytes) = parse_meminfo_snapshot(&text)?;
    let (cgroup_limit_bytes, cgroup_available_bytes) = read_cgroup_memory_limits();
    Some(HostMemSnapshot {
        mem_total_bytes,
        mem_available_bytes,
        cgroup_limit_bytes,
        cgroup_available_bytes,
    })
}

#[cfg(not(target_os = "linux"))]
fn read_host_mem_snapshot() -> Option<HostMemSnapshot> {
    None
}

fn is_low_ram_cgroup() -> bool {
    read_host_mem_snapshot()
        .and_then(|s| s.cgroup_limit_bytes)
        .is_some_and(|lim| lim < LOW_RAM_CGROUP_LIMIT_BYTES)
}

/// Computes the proportional over-budget tail bytes of this rank's `.1cw` file to evict from
/// the OS page cache so host-resident PLE/Engram tables and OS safety headroom remain protected
/// while keeping every fitting prefix page hot across restarts (RSI-0072).
fn ple_evict_bytes_for_rank(
    mem: HostMemSnapshot,
    rank_file_total_bytes: u64,
    this_rank_file_bytes: u64,
    ple_bytes: u64,
) -> u64 {
    if ple_bytes == 0 || rank_file_total_bytes == 0 || this_rank_file_bytes == 0 {
        return 0;
    }
    let effective_total = match mem.cgroup_limit_bytes {
        Some(lim) if lim > 0 => mem.mem_total_bytes.min(lim),
        _ => mem.mem_total_bytes,
    };
    let total_headroom = PLE_PAGE_CACHE_HEADROOM_BYTES.max(ple_bytes / 4);
    let avail_headroom = PLE_AVAIL_HEADROOM_BYTES.max(ple_bytes / 6);
    let total_budget = effective_total.saturating_sub(total_headroom);
    let effective_avail = match (mem.mem_available_bytes, mem.cgroup_available_bytes) {
        (Some(a), Some(b)) => Some(a.min(b).min(effective_total)),
        (Some(a), None) | (None, Some(a)) => Some(a.min(effective_total)),
        (None, None) => None,
    };
    let cache_budget = match effective_avail {
        Some(avail) => total_budget.min(avail.saturating_sub(avail_headroom)),
        None => total_budget,
    };
    let retain_total = cache_budget.saturating_sub(ple_bytes);
    if retain_total >= rank_file_total_bytes {
        return 0;
    }
    let deficit = rank_file_total_bytes - retain_total;
    let share = ((deficit as u128) * (this_rank_file_bytes as u128))
        .div_ceil(rank_file_total_bytes as u128) as u64;
    let page_aligned = (share.saturating_add(4095)) & !4095u64;
    page_aligned.min(this_rank_file_bytes)
}

fn compute_ple_evict_bytes(pack_dir: &Path, world_size: usize, this_rank_bytes: u64) -> u64 {
    // Also protect host-resident Engram RAM slabs (`ONECAT_ENGRAM_LOCAL_ROWS` / `ONECAT_ENGRAM_SERVE`,
    // ~47 GiB/node) from being pushed into swap by stale `.1cw` OS page cache after H2D finishes.
    let engram_ram_active = std::env::var_os("ONECAT_ENGRAM_LOCAL_ROWS")
        .is_some_and(|v| !v.is_empty())
        || std::env::var_os("ONECAT_ENGRAM_SERVE").is_some_and(|v| !v.is_empty());
    let ple_bytes = detect_ple_file_bytes(pack_dir);
    let sidecar_bytes = if engram_ram_active {
        ple_bytes.max(48 * 1024 * 1024 * 1024)
    } else {
        ple_bytes
    };
    if sidecar_bytes == 0 || this_rank_bytes == 0 {
        return 0;
    }
    let Some(mem) = read_host_mem_snapshot() else {
        return 0;
    };
    let rank_total_bytes = total_rank_file_bytes(pack_dir, world_size, this_rank_bytes);
    ple_evict_bytes_for_rank(mem, rank_total_bytes, this_rank_bytes, sidecar_bytes)
}

#[cfg(test)]
mod tests {
    use super::{
        HostMemSnapshot, parse_cgroup_limit_bytes, parse_cgroup_reclaimable_file_bytes,
        parse_meminfo_snapshot, ple_evict_bytes_for_rank,
    };

    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    #[test]
    fn rsi_0072_partial_deficit_preserves_majority_of_35b_weights_and_ple() {
        // Exact 4x V100-32GB 35B FP8 geometry from RSI-0072:
        // MemTotal=67,095,113,728 B, MemAvailable=61,167,554,560 B,
        // 4x .1cw = 38,714,481,408 B, PLE = 20,480,458,752 B.
        let mem = HostMemSnapshot {
            mem_total_bytes: 67_095_113_728,
            mem_available_bytes: Some(61_167_554_560),
            cgroup_limit_bytes: None,
            cgroup_available_bytes: None,
        };
        let rank_total = 38_714_481_408u64;
        let this_rank = rank_total / 4;
        let ple = 20_480_458_752u64;
        let evict = ple_evict_bytes_for_rank(mem, rank_total, this_rank, ple);
        assert!(evict > 0 && evict < this_rank / 10);
        assert_eq!(evict % 4096, 0);
    }

    #[test]
    fn rsi_0072_handles_tight_host_ample_host_cgroup_and_non_ple() {
        let ev =
            |m: HostMemSnapshot, rt: u64, tr: u64, p: u64| ple_evict_bytes_for_rank(m, rt, tr, p);
        // Ample 256 GiB host keeps 100% of .1cw + PLE.
        let ample = HostMemSnapshot {
            mem_total_bytes: 256 * GIB,
            mem_available_bytes: Some(240 * GIB),
            ..Default::default()
        };
        assert_eq!(ev(ample, 40 * GIB, 10 * GIB, 20 * GIB), 0);

        // Non-PLE pack never triggers PLE eviction.
        let host62 = HostMemSnapshot {
            mem_total_bytes: 62 * GIB,
            mem_available_bytes: Some(57 * GIB),
            ..Default::default()
        };
        assert_eq!(ev(host62, 40 * GIB, 10 * GIB, 0), 0);

        // Flash-Next on 62 GiB host (84 GiB .1cw + 51 GiB PLE): evicts 100% of .1cw so
        // 51 GiB PLE stays resident with zero decode page faults, while 256 GiB host retains 100%.
        let evict_fn = ev(host62, 84 * GIB, 21 * GIB, 51 * GIB);
        assert_eq!(evict_fn, 21 * GIB);
        assert_eq!(ev(ample, 84 * GIB, 21 * GIB, 51 * GIB), 0);

        // Cgroup 48 GiB container cap overrides 256 GiB host total.
        let cg48 = HostMemSnapshot {
            mem_total_bytes: 256 * GIB,
            mem_available_bytes: Some(240 * GIB),
            cgroup_limit_bytes: Some(48 * GIB),
            cgroup_available_bytes: Some(46 * GIB),
        };
        assert_eq!(ev(cg48, 40 * GIB, 10 * GIB, 20 * GIB), 5 * GIB);

        // Live memory pressure (MemAvailable = 32 GiB): evicts 80% safely.
        let busy = HostMemSnapshot {
            mem_total_bytes: 62 * GIB,
            mem_available_bytes: Some(32 * GIB),
            ..Default::default()
        };
        assert_eq!(ev(busy, 40 * GIB, 10 * GIB, 20 * GIB), 8 * GIB);

        // Tight 26 GiB container with 20 GiB PLE: evicts 100% of .1cw.
        let tight = HostMemSnapshot {
            mem_total_bytes: 62 * GIB,
            mem_available_bytes: Some(58 * GIB),
            cgroup_limit_bytes: Some(26 * GIB),
            cgroup_available_bytes: Some(25 * GIB),
        };
        assert_eq!(ev(tight, 40 * GIB, 10 * GIB, 20 * GIB), 10 * GIB);

        assert_eq!(
            parse_meminfo_snapshot("MemTotal:       65522572 kB\nMemAvailable:   59733940 kB\n"),
            Some((65_522_572 * 1024, Some(59_733_940 * 1024)))
        );
        assert_eq!(parse_cgroup_limit_bytes("max\n"), None);
        assert_eq!(parse_cgroup_limit_bytes("9223372036854771712\n"), None);
        assert_eq!(parse_cgroup_limit_bytes("51539607552\n"), Some(48 * GIB));
        let stat = "anon 100\ninactive_file 1048576\nactive_file 2097152\n";
        assert_eq!(parse_cgroup_reclaimable_file_bytes(stat), 3 * MIB);
    }
}
