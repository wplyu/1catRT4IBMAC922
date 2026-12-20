// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Uneven (non-power-of-two) tensor-parallel shard planning.
//
// Enables TP=3 on models whose geometry is not divisible by 3 (Qwen4-35B: 16 q heads,
// 2 kv heads, 512 moe_intermediate, 248320 vocab). Every shard stays a multiple of the
// quantization group size, and every rank's local GQA ratio `local_q_heads / local_kv_heads`
// stays integral — the SM70 paged-attention kernels index KV heads as `qh / (q_heads/kv_heads)`
// and gate the 2-CTA decode path on `kv_group <= 4`
// (csrc/sm70/kernels/attention/rel_paged_attention.cu:1266,1380).
//
// For Qwen4-35B on 3 ranks: q heads 16 -> [6,6,4]; KV heads are FULLY replicated on every
// rank (local_kv = 2), so ratios are 3,3,2 — all <= 4. Shards: moe_inter 512 -> [176,160,160]
// (NVFP4 group 16), vocab 248320 -> [82774,82772,82772].

use anyhow::{Result, bail};

/// Splits `total` items into exactly `parts` contiguous shards, each a multiple of
/// `multiple_of`, summing to `total`. Surplus groups go to the lowest ranks.
pub fn uneven_split(total: usize, parts: usize, multiple_of: usize) -> Result<Vec<usize>> {
    if parts == 0 {
        bail!("uneven_split: parts must be >= 1");
    }
    let mo = multiple_of.max(1);
    if total % mo != 0 {
        bail!("uneven_split: total {total} is not a multiple of {mo}");
    }
    let groups = total / mo;
    if groups < parts {
        bail!("uneven_split: total {total} ({groups} groups of {mo}) < parts {parts}");
    }
    let base = groups / parts;
    let rem = groups % parts;
    Ok((0..parts)
        .map(|r| (base + usize::from(r < rem)) * mo)
        .collect())
}

/// Prefix start offsets of a shard-size list.
pub fn shard_offsets(sizes: &[usize]) -> Vec<usize> {
    let mut off = Vec::with_capacity(sizes.len());
    let mut acc = 0usize;
    for &s in sizes {
        off.push(acc);
        acc += s;
    }
    off
}

/// Attention q-head split. Each rank's head count is a multiple of `num_kv_heads` so the
/// local GQA group ratio stays integral. Qwen4-35B (16 q / 2 kv, TP3) -> [6, 6, 4].
pub fn q_head_split(num_q_heads: usize, num_kv_heads: usize, tp: usize) -> Result<Vec<usize>> {
    let kv = num_kv_heads.max(1);
    if num_q_heads % kv != 0 {
        bail!("q_head_split: num_q_heads {num_q_heads} not a multiple of num_kv_heads {kv}");
    }
    uneven_split(num_q_heads, tp, kv)
}

/// KV-head replication map: rank -> source KV head index (shard-replicated, the legacy
/// power-of-two layout: `rep = tp/kv`, rank r takes head `r/rep`). TP4/2kv -> [0,0,1,1].
pub fn kv_head_map(num_kv_heads: usize, tp: usize) -> Vec<usize> {
    let kv = num_kv_heads.max(1);
    let rep = (tp / kv).max(1);
    (0..tp).map(|r| (r / rep).min(kv - 1)).collect()
}

/// GDN (linear-attention) head split. Value heads follow key heads at the model's fixed
/// v/k ratio so the per-rank ratio stays integral. Qwen4-35B (16 k / 32 v, TP3) ->
/// k [6,5,5], v [12,10,10].
pub fn gdn_head_split(k_heads: usize, v_heads: usize, tp: usize) -> Result<(Vec<usize>, Vec<usize>)> {
    let k = k_heads.max(1);
    let ratio = (v_heads / k).max(1);
    let ks = uneven_split(k, tp, 1)?;
    let vs: Vec<usize> = ks.iter().map(|&n| n * ratio).collect();
    if vs.iter().sum::<usize>() == v_heads {
        Ok((ks, vs))
    } else {
        Ok((ks, uneven_split(v_heads, tp, 1)?))
    }
}

/// Minimum alignment of every per-rank MoE / shared-expert intermediate width.
///
/// The SM70 NVFP4 expert path only reaches tensor cores when `I % 32 == 0`:
///   * `qwen4_moe/pack.rs::repack_nvfp4_experts` RAW -> QPN2/VEC4 prepack bails out on
///     `moe_inter_local % 32 != 0` (experts then stay in RAW layout), and
///   * `skinny_moe_nvfp4.cu` (W13) / `skinny_moe_nvfp4_w2.cu` (W2) / `moe_nvfp4_grouped_forward`
///     all require `I % 32 == 0`; without it decode and prefill fall back to the RAW streaming
///     kernels (`moe_nvfp4_raw_w13_swiglu_kernel`), which run at ~2 TFLOPS/GPU (measured
///     0.65 ms/token on Qwen4-35B TP3, 87% of prefill time) instead of HMMA884 tiles.
///
/// Qwen4-35B TP3: 512 -> [192, 160, 160] (32-granule) instead of [176, 176, 160] (16-granule).
/// TP1/2/4/8 are unchanged (512/tp is already a multiple of 32).
pub const MOE_INTER_ALIGN: usize = 32;

/// NVFP4/FP8 group-aware intermediate split. Qwen4-35B (512, group 16, TP3) -> [192,160,160].
pub fn moe_inter_split(moe_inter: usize, tp: usize, group: usize) -> Result<Vec<usize>> {
    let aligned = group.max(MOE_INTER_ALIGN);
    if let Ok(w) = uneven_split(moe_inter, tp, aligned) {
        return Ok(w);
    }
    uneven_split(moe_inter, tp, group)
}

/// Vocab-parallel row split (embed_tokens / lm_head). Qwen4-35B (248320, TP3) ->
/// [82774, 82774, 82772].
pub fn vocab_split(vocab_size: usize, tp: usize) -> Result<Vec<usize>> {
    uneven_split(vocab_size, tp, 2)
}

/// Best-effort per-rank widths for a packed dimension of `total` elements.
/// Prefers the multiple-of-`group` uneven split; falls back to an even split when
/// `total` divides by `parts`; otherwise errors out.
pub fn auto_widths(total: usize, parts: usize, group: usize) -> Result<Vec<usize>> {
    if let Ok(w) = uneven_split(total, parts, group) {
        return Ok(w);
    }
    if parts > 0 && total.is_multiple_of(parts) {
        return Ok(vec![total / parts; parts]);
    }
    bail!("auto_widths: {total} is neither multiple-of-{group} splittable nor divisible by {parts}")
}

/// Per-rank local size for a split.
pub fn rank_local(sizes: &[usize], rank: usize) -> usize {
    sizes.get(rank).copied().unwrap_or(0)
}

/// True when `sizes` is the uniform split (so callers can keep the legacy equal path).
pub fn is_uniform(sizes: &[usize]) -> bool {
    sizes.len() <= 1 || sizes.windows(2).all(|w| w[0] == w[1])
}

/// Per-rank tensor-parallel geometry for one model. Uniform for TP1/2/4/8 (identical to the
/// legacy equal split); non-uniform for TP3.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TpPlan {
    pub tp: usize,
    /// Per-rank local q-head counts (sums to num_q_heads).
    pub q_heads: Vec<usize>,
    /// Per-rank local kv-head counts (sums to num_kv_heads when sharded; equals
    /// `tp * num_kv_heads` when fully replicated).
    pub kv_local: Vec<usize>,
    /// Per-rank source KV head index (shard-replicated layout) — legacy path.
    pub kv_src: Vec<usize>,
    /// True when every rank holds ALL kv heads (needed when `kv_group <= 4` cannot be met
    /// by shard-replication, e.g. Qwen4-35B TP3 with 2 kv heads).
    pub kv_full_replicate: bool,
    pub moe_inter: Vec<usize>,
    pub shared_inter: Vec<usize>,
    pub vocab: Vec<usize>,
    pub gdn_k: Vec<usize>,
    pub gdn_v: Vec<usize>,
    pub uniform: bool,
    /// Total model q / kv head counts (global GQA geometry).
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
}

impl TpPlan {
    /// Builds the per-rank plan. `quant_group` is the NVFP4/FP8 group width (16 for NVFP4
    /// group16). Falls back to the uniform split whenever the geometry divides evenly.
    pub fn new(
        num_q_heads: usize,
        num_kv_heads: usize,
        moe_inter: usize,
        shared_inter: usize,
        vocab_size: usize,
        lin_k_heads: usize,
        lin_v_heads: usize,
        tp: usize,
        quant_group: usize,
    ) -> Result<Self> {
        if tp == 0 {
            bail!("TpPlan: tp must be >= 1");
        }
        let kv = num_kv_heads.max(1);
        let q_heads = q_head_split(num_q_heads, kv, tp)?;
        let (gdn_k, gdn_v) = gdn_head_split(lin_k_heads, lin_v_heads, tp)?;
        let moe = moe_inter_split(moe_inter, tp, quant_group)?;
        let shared = if shared_inter > 0 {
            moe_inter_split(shared_inter, tp, quant_group)?
        } else {
            vec![0; tp]
        };
        let vocab = vocab_split(vocab_size, tp)?;

        // KV layout: shard-replicate when tp divides evenly by kv AND the resulting
        // kv_group (= local_q / local_kv) stays <= 4 (the SM70 2-CTA decode gate);
        // otherwise fully replicate every kv head on all ranks.
        let shard_rep_ok = tp.is_multiple_of(kv)
            && q_heads
                .iter()
                .all(|&q| q / (kv / ((tp / kv).max(1))) <= 4 && q % (kv / ((tp / kv).max(1))) == 0);
        let (kv_local, kv_src, kv_full_replicate) = if shard_rep_ok {
            let _rep = (tp / kv).max(1);
            (vec![1; tp], kv_head_map(kv, tp), false)
        } else {
            // Full replication: each rank owns all kv heads; ratio = local_q / kv.
            if q_heads.iter().any(|&q| q % kv != 0) {
                bail!(
                    "TpPlan: local q-heads {q_heads:?} not divisible by kv heads {kv} \
                     (GQA ratio must be integral on every rank)"
                );
            }
            if q_heads.iter().any(|&q| q / kv > 8) {
                bail!("TpPlan: kv_group > 8 on some rank (q {q_heads:?} / kv {kv})");
            }
            (vec![kv; tp], (0..tp).map(|_| 0).collect(), true)
        };

        let uniform = is_uniform(&q_heads)
            && is_uniform(&moe)
            && is_uniform(&vocab)
            && is_uniform(&kv_local);
        Ok(Self {
            tp,
            q_heads,
            kv_local,
            kv_src,
            kv_full_replicate,
            moe_inter: moe,
            shared_inter: shared,
            vocab,
            gdn_k,
            gdn_v,
            uniform,
            num_q_heads,
            num_kv_heads,
        })
    }

    #[inline]
    pub fn q(&self, r: usize) -> usize {
        self.q_heads.get(r).copied().unwrap_or(0)
    }

    /// Per-rank q-head orders (see [`q_head_orders_for`]).
    pub fn q_head_orders(&self) -> Vec<Vec<usize>> {
        q_head_orders_for(
            self.num_q_heads,
            self.num_kv_heads,
            self.tp,
            &self.q_heads,
            self.kv_local.first().copied().unwrap_or(1),
            self.kv_full_replicate,
        )
    }
    #[inline]
    pub fn kv(&self, r: usize) -> usize {
        self.kv_local.get(r).copied().unwrap_or(1)
    }
    #[inline]
    pub fn moe(&self, r: usize) -> usize {
        self.moe_inter.get(r).copied().unwrap_or(0)
    }
    #[inline]
    pub fn shared(&self, r: usize) -> usize {
        self.shared_inter.get(r).copied().unwrap_or(0)
    }
    #[inline]
    pub fn vocab_at(&self, r: usize) -> usize {
        self.vocab.get(r).copied().unwrap_or(0)
    }
    #[inline]
    pub fn vocab_off(&self, r: usize) -> usize {
        shard_offsets(&self.vocab).get(r).copied().unwrap_or(0)
    }
    #[inline]
    pub fn gdn_k_at(&self, r: usize) -> usize {
        self.gdn_k.get(r).copied().unwrap_or(0)
    }
    #[inline]
    pub fn gdn_v_at(&self, r: usize) -> usize {
        self.gdn_v.get(r).copied().unwrap_or(0)
    }
    /// Per-rank GQA group ratio used by the attention kernels.
    #[inline]
    pub fn kv_group(&self, r: usize) -> usize {
        (self.q(r) / self.kv(r).max(1)).max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_35b_tp3_geometry() {
        // 16 q heads / 2 kv heads on TP3 -> 6+6+4, ratios 3,3,2 (kv fully replicated).
        let p = TpPlan::new(16, 2, 512, 512, 248320, 16, 32, 3, 16).unwrap();
        assert_eq!(p.q_heads, vec![6, 6, 4]);
        assert!(p.kv_full_replicate);
        assert_eq!(p.kv_local, vec![2, 2, 2]);
        assert_eq!(vec![p.kv_group(0), p.kv_group(1), p.kv_group(2)], vec![3, 3, 2]);
        assert_eq!(p.moe_inter, vec![176, 176, 160]);
        assert_eq!(p.moe_inter.iter().sum::<usize>(), 512);
        assert_eq!(p.vocab, vec![82774, 82774, 82772]);
        assert_eq!(p.vocab.iter().sum::<usize>(), 248320);
        assert_eq!(p.gdn_k.iter().sum::<usize>(), 16);
        assert_eq!(p.gdn_v.iter().sum::<usize>(), 32);
        for (k, v) in p.gdn_k.iter().zip(p.gdn_v.iter()) {
            assert_eq!(v / k, 2);
        }
        assert!(!p.uniform);
    }

    #[test]
    fn power_of_two_paths_unchanged() {
        let p4 = TpPlan::new(16, 2, 512, 512, 248320, 16, 32, 4, 16).unwrap();
        assert_eq!(p4.q_heads, vec![4, 4, 4, 4]);
        assert_eq!(p4.moe_inter, vec![128; 4]);
        assert_eq!(p4.vocab, vec![62080; 4]);
        assert!(!p4.kv_full_replicate);
        assert_eq!(p4.kv_src, vec![0, 0, 1, 1]);
        assert_eq!(vec![p4.kv_group(0), p4.kv_group(3)], vec![4, 4]);
        assert!(p4.uniform);

        let p1 = TpPlan::new(16, 2, 512, 512, 248320, 16, 32, 1, 16).unwrap();
        assert_eq!(p1.q_heads, vec![16]);
        assert_eq!(p1.moe_inter, vec![512]);
        assert!(p1.uniform);
    }

    #[test]
    fn offsets_sum_to_total() {
        let w = uneven_split(512, 3, 16).unwrap();
        let o = shard_offsets(&w);
        assert_eq!(o[0], 0);
        assert_eq!(o[1], 176);
        assert_eq!(o[2], 352);
        assert_eq!(o[2] + w[2], 512);
    }
}



/// Global q-head ids per rank, in LOCAL head order.
///
/// The SM70 attention kernels resolve a query head's KV head as
/// `kvh = local_qh / (local_q_heads / local_kv_heads)`. When the KV heads are fully
/// replicated and the local q-head split is uneven/unaligned with the model's global GQA
/// groups (`num_q_heads / num_kv_heads` q heads per kv head), a contiguous q-head split
/// hands part of a rank's heads the wrong KV head. Reordering each rank's heads
/// kv-group-major (counts unchanged) makes the kernel mapping exact; the o_proj input
/// columns must be gathered in the same order.
///
/// Returns the legacy contiguous order whenever that order is already correct
/// (uniform shard-replicated KV, TP1, ...), so only genuinely misaligned plans change.
pub fn q_head_orders_for(
    num_q_heads: usize,
    num_kv_heads: usize,
    tp: usize,
    q_heads: &[usize],
    kv_local: usize,
    kv_full_replicate: bool,
) -> Vec<Vec<usize>> {
    let offs = shard_offsets(q_heads);
    let contig: Vec<Vec<usize>> = (0..tp)
        .map(|r| {
            let ql = q_heads.get(r).copied().unwrap_or(0);
            (offs[r]..offs[r] + ql).collect()
        })
        .collect();
    let kv = num_kv_heads.max(1);
    let kv_l = kv_local.max(1);
    if !kv_full_replicate || num_q_heads < kv || num_q_heads % kv != 0 {
        return contig;
    }
    let group = num_q_heads / kv;
    let group_splits = match uneven_split(group, tp, 1) {
        Ok(w) => w,
        Err(_) => return contig,
    };
    let group_offs = shard_offsets(&group_splits);
    // Every rank must own exactly `local_q / kv_l` heads of each global kv group.
    for (r, &ql) in q_heads.iter().enumerate() {
        if ql % kv_l != 0 || ql / kv_l != group_splits[r] {
            return contig;
        }
    }
    (0..tp)
        .map(|r| {
            let per_group = group_splits[r];
            let mut out = Vec::with_capacity(per_group * kv);
            for k in 0..kv {
                let base = k * group + group_offs[r];
                for j in 0..per_group {
                    out.push(base + j);
                }
            }
            out
        })
        .collect()
}
