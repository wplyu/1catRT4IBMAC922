// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — per-rank Qwen4-MoE geometry for uneven tensor parallelism
// (TP3 = 6+6+4 q-heads with fully replicated KV heads, 176/160/160 MoE width).

use anyhow::Result;
use onecat_plan::ModelConfig;
use onecat_weights::tp3_shard::TpPlan;

/// Per-rank geometry shared by every Qwen4 runner.
pub(super) struct RankGeom {
    pub(super) plan: TpPlan,
    pub(super) rank: usize,
}

impl RankGeom {
    pub(super) fn resolve(model_cfg: &ModelConfig, tp_size: usize, rank: usize) -> Result<Self> {
        let plan = TpPlan::new(
            model_cfg.num_attention_heads,
            model_cfg.num_key_value_heads,
            model_cfg.moe_intermediate_size,
            model_cfg.shared_expert_intermediate_size,
            model_cfg.vocab_size,
            model_cfg.linear_num_key_heads,
            model_cfg.linear_num_value_heads,
            tp_size,
            16,
        )?;
        Ok(Self { plan, rank })
    }

    #[inline]
    pub(super) fn local_q_heads(&self) -> usize {
        self.plan.q(self.rank).max(1)
    }
    /// Widest per-rank q-head count across the plan (the DCP padding target `hq_pad`).
    /// Equals `local_q_heads()` on even TP; on TP3 it is 6 for ranks 0/1 and rank 2.
    #[inline]
    pub(super) fn max_q_heads(&self) -> usize {
        self.plan.q_heads.iter().copied().max().unwrap_or(1).max(1)
    }
    #[inline]
    pub(super) fn local_kv_heads(&self) -> usize {
        self.plan.kv(self.rank).max(1)
    }
    #[inline]
    pub(super) fn local_moe_inter(&self) -> usize {
        self.plan.moe(self.rank).max(1)
    }
    #[inline]
    pub(super) fn local_shared_inter(&self) -> usize {
        self.plan.shared(self.rank)
    }
    #[inline]
    pub(super) fn local_dense_inter(&self, intermediate_size: usize) -> usize {
        crate::qwen4_moe::tp3_geom::uneven_inter(intermediate_size, self.plan.tp, self.rank)
    }
    #[inline]
    pub(super) fn local_gdn_k(&self) -> usize {
        self.plan.gdn_k_at(self.rank)
    }
    #[inline]
    pub(super) fn local_gdn_v(&self) -> usize {
        self.plan.gdn_v_at(self.rank)
    }
    #[inline]
    pub(super) fn local_vocab(&self) -> usize {
        self.plan.vocab_at(self.rank)
    }
    #[inline]
    pub(super) fn vocab_offset(&self) -> usize {
        self.plan.vocab_off(self.rank)
    }
}

/// MoE / shared-expert intermediate width for one rank, 32-aligned like the packer's
/// `tp3_shard::moe_inter_split` (Qwen4-35B TP3 -> [192,160,160]). The MTP layer must use the
/// same widths as the target layers: the draft MoE runs through the shared MLP path, which
/// reads `shared.moe_inter_local`, so a mismatch silently corrupts every draft token and
/// collapses MTP acceptance.
pub(super) fn moe_inter_rank(total: usize, tp: usize, rank: usize) -> usize {
    onecat_weights::tp3_shard::moe_inter_split(total, tp, 16)
        .map(|w| w.get(rank).copied().unwrap_or(0))
        .unwrap_or_else(|_| total / tp.max(1))
}

/// Even-or-uneven split of a dense FFN width (kept byte-identical to the packer).
pub(super) fn uneven_inter(total: usize, tp: usize, rank: usize) -> usize {
    onecat_weights::tp3_shard::uneven_split(total, tp, 16)
        .map(|w| w.get(rank).copied().unwrap_or(0))
        .unwrap_or_else(|_| total / tp.max(1))
}
