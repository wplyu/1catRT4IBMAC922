// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Standalone `dmtp` / `Qwen3.8-Flash-Next-MTP` & inline `Qwen3.5/3.6-MoE` MTP
// streaming `.1cw` weight packing helpers (zero unsafe).

use std::path::Path;

use anyhow::{Result, bail};
use serde_json::Value;

use crate::pack_ops::deinterleave_q_and_gate;
use crate::pack_qwen4::pack_qwen4_linear::read_tensor_fp16_if_fp8;
use crate::pack_qwen4::pack_qwen4_moe::{prepare_moe_or_dense_mlp, write_moe_payload_for_rank};
use crate::pack_qwen4::{
    Qwen4Spec, emit_fused_gate_up_fp16, emit_kv_sharded_fp16, emit_rep_fp16, emit_rep_raw,
    emit_sharded_fp16, opt_u,
};
use crate::pack_qwen4_aux::{packer_threads, row_slice_bytes, write_ranks_parallel};
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::{StreamingOnecwWriter, bytes_to_fp16_raw};

/// Resolved standalone or inline MTP source ready for replicated + sharded packing.
pub(crate) struct MtpPackSource {
    pub(crate) store: RawSafetensorsStore,
    pub(crate) prefix: String,
    pub(crate) num_layers: usize,
    pub(crate) num_steps: usize,
    pub(crate) use_hc: bool,
    pub(crate) num_q_heads: usize,
    pub(crate) num_kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) hidden_size: usize,
    pub(crate) num_experts: usize,
    pub(crate) moe_inter: usize,
    pub(crate) layer_index_offset: usize,
}

/// Returns `true` if `dir` looks like a DFlash2 draft checkpoint (as opposed to standalone `dmtp`).
pub(crate) fn is_dflash2_checkpoint(dir: &Path) -> bool {
    if let Ok(raw) = std::fs::read_to_string(dir.join("config.json"))
        && let Ok(v) = serde_json::from_str::<Value>(&raw)
        && (v.get("dflash_config").is_some()
            || v.get("architectures")
                .and_then(Value::as_array)
                .is_some_and(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .any(|s| s.to_ascii_lowercase().contains("dflash"))
                }))
    {
        return true;
    }
    if let Ok(st) = RawSafetensorsStore::open(dir) {
        return st.has("layers.0.attention_conv.base_kernel")
            || st.has("model.layers.0.attention_conv.base_kernel");
    }
    false
}

/// Detects standalone `dmtp` / `Flash-Next-MTP` or inline `mtp.*` weights and builds `MtpPackSource`.
pub(crate) fn resolve_mtp_source(
    dir: &Path,
    target_spec: &Qwen4Spec,
    is_inline: bool,
) -> Result<Option<MtpPackSource>> {
    let store = RawSafetensorsStore::open(dir)?;
    let cfg: Value = std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(Value::Null);
    let text = cfg.get("text_config").unwrap_or(&cfg);

    let candidates = if is_inline {
        vec![
            "mtp".to_string(),
            "model.mtp".to_string(),
            "model.language_model.mtp".to_string(),
            format!("{}.mtp", target_spec.prefix),
        ]
    } else {
        vec![
            "".to_string(),
            "mtp".to_string(),
            "model.mtp".to_string(),
            "model".to_string(),
            "model.language_model.mtp".to_string(),
            "model.language_model".to_string(),
        ]
    };

    let mut found_prefix: Option<String> = None;
    for p in candidates {
        let join = |sub: &str| {
            if p.is_empty() {
                sub.to_string()
            } else {
                format!("{p}.{sub}")
            }
        };
        if store.has(&join("fc_embedding.weight"))
            || store.has(&join("fc.weight"))
            || store.has(&join("pre_fc_norm_embedding.weight"))
        {
            found_prefix = Some(p);
            break;
        }
    }
    let Some(prefix) = found_prefix else {
        return Ok(None);
    };

    let join = |sub: &str| {
        if prefix.is_empty() {
            sub.to_string()
        } else {
            format!("{prefix}.{sub}")
        }
    };

    // Count MTP layers either at `layers.{0..N}` or `layers.{target_num_layers + d}`
    let mut num_layers = 0usize;
    let mut layer_index_offset = 0usize;
    while store.has(&join(&format!(
        "layers.{num_layers}.self_attn.q_proj.weight"
    ))) {
        num_layers += 1;
    }
    if num_layers == 0 {
        let off = target_spec.num_layers;
        while store.has(&join(&format!(
            "layers.{}.self_attn.q_proj.weight",
            off + num_layers
        ))) {
            num_layers += 1;
        }
        if num_layers > 0 {
            layer_index_offset = off;
        }
    }
    if num_layers == 0 {
        return Ok(None);
    }

    let use_hc = store.has(&join("fc_embedding.weight"))
        && (store.has(&join(&format!(
            "layers.{layer_index_offset}.attn_hyper_connection.hc_norm.weight"
        ))) || store.has(&join("hyper_connection_mixer.hc_norm.weight")));

    let num_steps = opt_u(text, "num_nextn_predict_layers")
        .or_else(|| opt_u(text, "mtp_num_hidden_layers"))
        .or_else(|| opt_u(text, "num_mtp_layers"))
        .unwrap_or(num_layers)
        .max(num_layers);

    Ok(Some(MtpPackSource {
        store,
        prefix,
        num_layers,
        num_steps,
        use_hc,
        num_q_heads: opt_u(text, "num_attention_heads").unwrap_or(target_spec.num_q_heads),
        num_kv_heads: opt_u(text, "num_key_value_heads").unwrap_or(target_spec.num_kv_heads),
        head_dim: opt_u(text, "head_dim").unwrap_or(target_spec.head_dim),
        hidden_size: opt_u(text, "hidden_size").unwrap_or(target_spec.hidden_size),
        num_experts: opt_u(text, "num_experts").unwrap_or(target_spec.num_experts),
        moe_inter: opt_u(text, "moe_intermediate_size").unwrap_or(target_spec.moe_inter),
        layer_index_offset,
    }))
}

fn mtp_key(prefix: &str, sub: &str) -> String {
    if prefix.is_empty() {
        sub.to_string()
    } else {
        format!("{prefix}.{sub}")
    }
}

/// Emits replicated MTP metadata, input projections, norms, HC mixers, routers, and indexers.
pub(crate) fn emit_mtp_replicated(
    writers: &mut [StreamingOnecwWriter],
    src: &MtpPackSource,
) -> Result<()> {
    let meta_i32 = [
        src.num_steps as i32,
        src.num_layers as i32,
        i32::from(src.use_hc),
        src.hidden_size as i32,
    ];
    let meta_bytes: Vec<u8> = meta_i32.iter().flat_map(|v| v.to_le_bytes()).collect();
    emit_rep_raw(
        writers,
        "mtp.config_meta",
        &meta_bytes,
        "int32",
        vec![meta_i32.len() as i64],
    )?;

    for sub in [
        "pre_fc_norm_embedding.weight",
        "pre_fc_norm_hidden.weight",
        "fc_embedding.weight",
        "fc_hidden.weight",
        "fc.weight",
        "norm.weight",
        "shared_head.norm.weight",
    ] {
        let sk = mtp_key(&src.prefix, sub);
        if src.store.has(&sk) {
            emit_rep_fp16(writers, &src.store, &sk, &format!("mtp.{sub}"))?;
        }
    }

    if src.use_hc {
        for sub in [
            "hc_norm.weight",
            "input_mix_weight_down.weight",
            "input_mix_weight_up.weight",
        ] {
            let sk = mtp_key(&src.prefix, &format!("hyper_connection_mixer.{sub}"));
            if src.store.has(&sk) {
                emit_rep_fp16(
                    writers,
                    &src.store,
                    &sk,
                    &format!("mtp.hyper_connection_mixer.{sub}"),
                )?;
            }
        }
    }

    for d in 0..src.num_layers {
        let src_idx = src.layer_index_offset + d;
        let lp = mtp_key(&src.prefix, &format!("layers.{src_idx}"));
        let cp = format!("mtp.layers.{d}");
        if src.use_hc
            && src
                .store
                .has(&format!("{lp}.attn_hyper_connection.hc_norm.weight"))
        {
            for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
                for sub in [
                    "hc_norm.weight",
                    "input_mix_weight_down.weight",
                    "input_mix_weight_up.weight",
                    "block_inject_weight.weight",
                ] {
                    emit_rep_fp16(
                        writers,
                        &src.store,
                        &format!("{lp}.{hc}.{sub}"),
                        &format!("{cp}.{hc}.{sub}"),
                    )?;
                }
            }
        } else {
            for sub in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
                emit_rep_fp16(
                    writers,
                    &src.store,
                    &format!("{lp}.{sub}"),
                    &format!("{cp}.{sub}"),
                )?;
            }
        }

        for sub in ["q_norm.weight", "k_norm.weight"] {
            let sk = format!("{lp}.self_attn.{sub}");
            if src.store.has(&sk) {
                emit_rep_fp16(writers, &src.store, &sk, &format!("{cp}.self_attn.{sub}"))?;
            }
        }
        if src
            .store
            .has(&format!("{lp}.self_attn.indexer.index_qk_proj.weight"))
        {
            for sub in [
                "index_qk_proj.weight",
                "q_layernorm.weight",
                "k_layernorm.weight",
            ] {
                emit_rep_fp16(
                    writers,
                    &src.store,
                    &format!("{lp}.self_attn.indexer.{sub}"),
                    &format!("{cp}.self_attn.indexer.{sub}"),
                )?;
            }
        }
        let gate_k = format!("{lp}.mlp.gate.weight");
        if src.store.has(&gate_k) {
            emit_rep_fp16(
                writers,
                &src.store,
                &gate_k,
                &format!("{cp}.mlp.gate.weight"),
            )?;
        }
        let sg_k = format!("{lp}.mlp.shared_expert_gate.weight");
        if src.store.has(&sg_k) {
            emit_rep_fp16(
                writers,
                &src.store,
                &sg_k,
                &format!("{cp}.mlp.shared_expert_gate.weight"),
            )?;
        }
    }
    Ok(())
}

/// Emits TP-sharded MTP attention, polymorphic MoE / Dense MLP, shared experts, and optional LM head.
pub(crate) fn emit_mtp_sharded(
    writers: &mut [StreamingOnecwWriter],
    src: &MtpPackSource,
    tp: usize,
) -> Result<()> {
    let threads = packer_threads();
    for d in 0..src.num_layers {
        let src_idx = src.layer_index_offset + d;
        let lp = mtp_key(&src.prefix, &format!("layers.{src_idx}"));
        let cp = format!("mtp.layers.{d}");

        let qk = format!("{lp}.self_attn.q_proj.weight");
        let qm = src
            .store
            .meta(&qk)
            .ok_or_else(|| anyhow::anyhow!("missing MTP '{qk}'"))?;
        // Per-rank q widths (TP3: 6/6/4 for num_q_heads=16, kv=2).
        let qh_locals = crate::tp3_shard::q_head_split(src.num_q_heads, src.num_kv_heads, tp)?;
        let qh_offs = crate::tp3_shard::shard_offsets(&qh_locals);
        let q_cols_widths: Vec<usize> = qh_locals.iter().map(|h| h * src.head_dim).collect();
        // TP3 GQA fix: same per-rank q-head order as the main layers (o_proj columns too).
        let kv_full_rep = !tp.is_multiple_of(src.num_kv_heads.max(1));
        let q_head_orders = crate::tp3_shard::q_head_orders_for(
            src.num_q_heads,
            src.num_kv_heads,
            tp,
            &qh_locals,
            if kv_full_rep { src.num_kv_heads.max(1) } else { 1 },
            kv_full_rep,
        );
        let q_head_permuted = q_head_orders.iter().enumerate().any(|(r, hs)| {
            hs.len() != qh_locals[r]
                || hs.iter().enumerate().any(|(j, &h)| h != qh_offs[r] + j)
        });
        if qm.shape[0] == 2 * src.num_q_heads * src.head_dim {
            let (q_dtype, raw) = read_tensor_fp16_if_fp8(&src.store, &qk)?;
            let eb = q_dtype.elem_bytes();
            let mut q_per_rank = Vec::with_capacity(tp);
            let mut g_per_rank = Vec::with_capacity(tp);
            for r in 0..tp {
                let local_qh = qh_locals[r];
                let blocks: Vec<(usize, usize)> = q_head_orders[r]
                    .iter()
                    .map(|&h| (h * 2 * src.head_dim, 2 * src.head_dim))
                    .collect();
                let gathered = crate::pack_qwen4::pack_qwen4_linear::row_blocks_gather_bytes(
                    &raw,
                    qm.shape[0] as usize,
                    qm.shape[1] as usize,
                    eb,
                    &blocks,
                )?;
                let fp16 = bytes_to_fp16_raw(q_dtype, &gathered)?;
                let (q_only, q_gate) =
                    deinterleave_q_and_gate(&fp16, local_qh, src.head_dim, src.hidden_size * 2)?;
                q_per_rank.push(q_only);
                g_per_rank.push(q_gate);
            }
            let sh = vec![q_cols_widths[0] as i64, src.hidden_size as i64];
            let sh_per: Vec<Vec<i64>> = q_cols_widths
                .iter()
                .map(|w| vec![*w as i64, src.hidden_size as i64])
                .collect();
            write_ranks_parallel(writers, |r, w| {
                w.add_tensor(
                    format!("{cp}.self_attn.q_proj.weight"),
                    Some(&q_per_rank[r]),
                    "fp16",
                    "row_major",
                    sh_per[r].clone(),
                    q_per_rank[r].len() as u64,
                    false,
                    1.0,
                    false,
                )?;
                w.add_tensor(
                    format!("{cp}.self_attn.q_gate_proj.weight"),
                    Some(&g_per_rank[r]),
                    "fp16",
                    "row_major",
                    sh_per[r].clone(),
                    g_per_rank[r].len() as u64,
                    false,
                    1.0,
                    false,
                )
            })?;
        } else if qm.shape[0] == src.num_q_heads * src.head_dim {
            if q_head_permuted {
                crate::pack_qwen4::pack_qwen4_linear::emit_head_gathered_fp16_w(
                    writers,
                    &src.store,
                    &qk,
                    &format!("{cp}.self_attn.q_proj.weight"),
                    0,
                    &q_head_orders,
                    src.head_dim,
                )?;
            } else {
                crate::pack_qwen4::pack_qwen4_linear::emit_sharded_fp16_w(
                    writers,
                    &src.store,
                    &qk,
                    &format!("{cp}.self_attn.q_proj.weight"),
                    0,
                    Some(&q_cols_widths),
                )?;
            }
        } else {
            bail!(
                "MTP '{qk}' unexpected dim0={} for q_heads={}, head_dim={}",
                qm.shape[0],
                src.num_q_heads,
                src.head_dim
            );
        }

        emit_kv_sharded_fp16(
            writers,
            &src.store,
            &format!("{lp}.self_attn.k_proj.weight"),
            &format!("{cp}.self_attn.k_proj.weight"),
            src.num_kv_heads,
            src.head_dim,
        )?;
        emit_kv_sharded_fp16(
            writers,
            &src.store,
            &format!("{lp}.self_attn.v_proj.weight"),
            &format!("{cp}.self_attn.v_proj.weight"),
            src.num_kv_heads,
            src.head_dim,
        )?;
        if q_head_permuted {
            crate::pack_qwen4::pack_qwen4_linear::emit_head_gathered_fp16_w(
                writers,
                &src.store,
                &format!("{lp}.self_attn.o_proj.weight"),
                &format!("{cp}.self_attn.o_proj.weight"),
                1,
                &q_head_orders,
                src.head_dim,
            )?;
        } else {
            crate::pack_qwen4::pack_qwen4_linear::emit_sharded_fp16_w(
                writers,
                &src.store,
                &format!("{lp}.self_attn.o_proj.weight"),
                &format!("{cp}.self_attn.o_proj.weight"),
                1,
                Some(&q_cols_widths),
            )?;
        }

        let mlp_payload = prepare_moe_or_dense_mlp(
            &src.store,
            &format!("{lp}.mlp"),
            &format!("{cp}.mlp"),
            src.num_experts,
            src.hidden_size,
            src.moe_inter,
            tp,
            threads,
        )?;
        write_ranks_parallel(writers, |r, w| {
            write_moe_payload_for_rank(w, &mlp_payload, r)
        })?;

        let sh_g = format!("{lp}.mlp.shared_expert.gate_proj.weight");
        let sh_u = format!("{lp}.mlp.shared_expert.up_proj.weight");
        let sh_d = format!("{lp}.mlp.shared_expert.down_proj.weight");
        if src.store.has(&sh_g) && src.store.has(&sh_u) && src.store.has(&sh_d) {
            // Shared-expert widths follow the same multiple-of-16 uneven split as moe_inter.
            let sm = src
                .store
                .meta(&sh_g)
                .ok_or_else(|| anyhow::anyhow!("missing MTP '{sh_g}'"))?;
            let shared_inter = sm.shape[0];
            let shared_w = crate::tp3_shard::moe_inter_split(shared_inter, tp, 16)
                .or_else(|_| crate::tp3_shard::auto_widths(shared_inter, tp, 16))?;
            let sh_w_opt = if crate::tp3_shard::is_uniform(&shared_w) {
                None
            } else {
                Some(shared_w.clone())
            };
            crate::pack_qwen4::pack_qwen4_linear::emit_fused_gate_up_fp16_w(
                writers,
                &src.store,
                &sh_g,
                &sh_u,
                &format!("{cp}.mlp.shared_expert.gate_up_proj.weight"),
                sh_w_opt.as_deref(),
            )?;
            crate::pack_qwen4::pack_qwen4_linear::emit_sharded_fp16_w(
                writers,
                &src.store,
                &sh_d,
                &format!("{cp}.mlp.shared_expert.down_proj.weight"),
                1,
                Some(&shared_w),
            )?;
        }
    }

    for (sub_name, canon) in [
        ("lm_head.weight", "mtp.lm_head.weight"),
        ("shared_head.head.weight", "mtp.shared_head.head.weight"),
    ] {
        let sk = mtp_key(&src.prefix, sub_name);
        if src.store.has(&sk) {
            let m = src
                .store
                .meta(&sk)
                .ok_or_else(|| anyhow::anyhow!("missing MTP '{sk}'"))?;
            let vocab_w = crate::tp3_shard::vocab_split(m.shape[0], tp)?;
            crate::pack_qwen4::pack_qwen4_linear::emit_sharded_fp16_w(
                writers,
                &src.store,
                &sk,
                canon,
                0,
                Some(&vocab_w),
            )?;
        }
    }
    Ok(())
}
