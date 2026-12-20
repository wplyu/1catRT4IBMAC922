// SPDX-License-Identifier: Apache-2.0
//! Uneven vocabulary-shard helpers for sampling (Qwen4 TP3: 248320 -> [82774, 82774, 82772]).
//!
//! `shard_vocab_range` and the SM70 `all_gather` both assume `vocab_size / world_size` per
//! rank, which is wrong once the LM head is packed with the packer's uneven vocab split: local
//! logits columns and vocab offsets shift by one or two ids, so sampling, local top-k shortlists
//! and `logit_bias`/grammar masks all address the wrong tokens. These helpers derive the real
//! per-rank widths and provide an uneven row gather that mirrors `all_gather`.

use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatStream};

/// Per-rank vocab widths when the sharded LM head uses an uneven split; `None` for unsharded
/// heads and even splits (uniform `all_gather` stays in use). Computed from the packer geometry
/// so every rank derives the identical schedule.
pub(super) fn uneven_shards(
    vocab_size: i32,
    world_size: usize,
    sharded: bool,
) -> Option<Vec<usize>> {
    if !sharded || world_size < 2 || vocab_size <= 0 {
        return None;
    }
    let total = vocab_size as usize;
    let widths = onecat_weights::tp3_shard::vocab_split(total, world_size).ok()?;
    if widths.len() != world_size || widths.iter().sum::<usize>() != total {
        return None;
    }
    if widths.iter().all(|&w| w == widths[0]) {
        return None;
    }
    Some(widths)
}

/// `(local_vocab, vocab_offset)` for this rank, honoring the packer's uneven shard geometry.
pub(super) fn vocab_range(
    shards: Option<&[usize]>,
    vocab_size: i32,
    rank: usize,
    world_size: usize,
    sharded: bool,
) -> (i32, i32) {
    if let Some(widths) = shards
        && rank < widths.len()
    {
        let off: usize = widths[..rank].iter().sum();
        return (widths[rank] as i32, off as i32);
    }
    super::shard_vocab_range(vocab_size, rank, world_size, sharded)
}

/// Widest shard width and padded row width for uneven vocab shards (`None` when uniform).
pub(super) fn padded_widths(shards: Option<&[usize]>, world_size: usize) -> Option<(usize, usize)> {
    let widths = shards?;
    let max_shard = widths.iter().copied().max().unwrap_or(0);
    if max_shard == 0 {
        return None;
    }
    Some((max_shard, max_shard * world_size))
}
