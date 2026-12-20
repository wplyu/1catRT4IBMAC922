// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Polymorphic MoE layer packing for Qwen4 / Qwen3.8-Flash-Next / Qwen3.5/3.6-MoE:
//   - Per-expert FP8 block (block128 / block32)
//   - Per-expert NVFP4 (Compressed-Tensors `weight_packed` + ModelOpt `weight` + `weight_scale_2`)
//   - Per-expert Dense BF16 / FP16
//   - 3D packed experts (`experts.gate_up_proj` + `experts.down_proj`: BF16 / FP16 / FP8 / NVFP4)
//   - Optional dense MLP fallback layer (when a layer has no routed experts)

use anyhow::{Result, bail};

use crate::pack_ops::rescale_fp8_e4m3_inplace;
use crate::pack_qwen4::pack_qwen4_moe_3d::{
    prepare_dense_mlp_only, prepare_packed3d_dense, prepare_packed3d_fp8, prepare_packed3d_nvfp4,
    prepare_per_expert_dense,
};
pub(crate) use crate::pack_qwen4::pack_qwen4_moe_write::write_moe_payload_for_rank;
use crate::pack_qwen4_aux::{append_col_split_tp_w, row_slice_bytes};
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::bytes_to_f32_raw;

/// Detected MoE expert checkpoint layout on a single decoder/MTP layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Qwen4MoeSourceFmt {
    PerExpertFp8,
    PerExpertNvfp4Ct,
    PerExpertNvfp4Modelopt,
    PerExpertDense,
    Packed3dDense,
    Packed3dFp8,
    Packed3dNvfp4,
    DenseMlpOnly,
}

/// Detects the MoE expert storage format under `mlp_prefix` (e.g. `model.layers.0.mlp`).
pub(crate) fn detect_moe_source_fmt(
    store: &RawSafetensorsStore,
    mlp_prefix: &str,
) -> Qwen4MoeSourceFmt {
    let e0 = format!("{mlp_prefix}.experts.0");
    if store.has(&format!("{e0}.gate_proj.weight_packed"))
        && store.has(&format!("{e0}.gate_proj.weight_scale"))
    {
        return Qwen4MoeSourceFmt::PerExpertNvfp4Ct;
    }
    if store.has(&format!("{e0}.gate_proj.weight"))
        && store.has(&format!("{e0}.gate_proj.weight_scale_2"))
        && store.has(&format!("{e0}.gate_proj.weight_scale"))
    {
        return Qwen4MoeSourceFmt::PerExpertNvfp4Modelopt;
    }
    if store.has(&format!("{e0}.gate_proj.weight"))
        && store.has(&format!("{e0}.gate_proj.weight_scale_inv"))
    {
        return Qwen4MoeSourceFmt::PerExpertFp8;
    }
    if store.has(&format!("{e0}.gate_proj.weight")) {
        return Qwen4MoeSourceFmt::PerExpertDense;
    }
    // 3D packed experts (`Qwen3.5/3.6-MoE`: `experts.gate_up_proj` or `experts.gate_up_proj.weight`)
    let gu3 = format!("{mlp_prefix}.experts.gate_up_proj");
    if store.has(&format!("{gu3}_packed")) || store.has(&format!("{gu3}.weight_packed")) {
        return Qwen4MoeSourceFmt::Packed3dNvfp4;
    }
    if store.has(&format!("{gu3}_scale_inv")) || store.has(&format!("{gu3}.weight_scale_inv")) {
        return Qwen4MoeSourceFmt::Packed3dFp8;
    }
    if store.has(&gu3) || store.has(&format!("{gu3}.weight")) {
        return Qwen4MoeSourceFmt::Packed3dDense;
    }
    Qwen4MoeSourceFmt::DenseMlpOnly
}

#[derive(Clone)]
pub(crate) struct Fp8MoeDims {
    pub(crate) num_experts: usize,
    pub(crate) tp: usize,
    pub(crate) hidden_size: usize,
    pub(crate) moe_inter: usize,
    /// Per-rank intermediate widths (uniform for TP1/2/4, uneven for TP3: 176/160/160).
    pub(crate) inter_locals: Vec<usize>,
    pub(crate) nb_locals: Vec<usize>,
    pub(crate) kb_h: usize,
    pub(crate) nb_h: usize,
    pub(crate) kb_locals: Vec<usize>,
    pub(crate) w13_nbytes: Vec<u64>,
    pub(crate) w2_nbytes: Vec<u64>,
}

pub(crate) struct Fp8MoeChunk {
    pub(crate) w13_w: Vec<Vec<u8>>,
    pub(crate) w13_s: Vec<Vec<u8>>,
    pub(crate) w2_w: Vec<Vec<u8>>,
    pub(crate) w2_s: Vec<Vec<u8>>,
}

#[derive(Clone)]
pub(crate) struct Nvfp4MoeDims {
    pub(crate) num_experts: usize,
    pub(crate) tp: usize,
    pub(crate) hidden_size: usize,
    pub(crate) moe_inter: usize,
    /// Per-rank intermediate widths (uniform for TP1/2/4, uneven for TP3: 176/160/160).
    pub(crate) inter_locals: Vec<usize>,
    pub(crate) w13_c_nbytes: Vec<u64>,
    pub(crate) w13_s_nbytes: Vec<u64>,
    pub(crate) w2_c_nbytes: Vec<u64>,
    pub(crate) w2_s_nbytes: Vec<u64>,
}

pub(crate) struct Nvfp4MoeChunk {
    pub(crate) w13_c: Vec<Vec<u8>>,
    pub(crate) w13_s: Vec<Vec<u8>>,
    pub(crate) w13_g: Vec<f32>,
    pub(crate) w2_c: Vec<Vec<u8>>,
    pub(crate) w2_s: Vec<Vec<u8>>,
    pub(crate) w2_g: Vec<f32>,
}

pub(crate) struct DenseMoeData {
    pub(crate) num_experts: usize,
    pub(crate) hidden_size: usize,
    pub(crate) inter_locals: Vec<usize>,
    pub(crate) w13_per_rank: Vec<Vec<u8>>,
    pub(crate) w2_per_rank: Vec<Vec<u8>>,
}

/// Prepared polymorphic MoE (or Dense MLP) payload ready for streaming per-rank `.1cw` emission.
pub(crate) enum PreparedMoePayload {
    Fp8Block {
        canon_prefix: String,
        dims: Fp8MoeDims,
        chunks: Vec<Fp8MoeChunk>,
    },
    Nvfp4 {
        canon_prefix: String,
        dims: Nvfp4MoeDims,
        chunks: Vec<Nvfp4MoeChunk>,
    },
    DenseExperts {
        canon_prefix: String,
        data: DenseMoeData,
    },
    DenseMlp {
        canon_prefix: String,
        inter_locals: Vec<usize>,
        hidden_size: usize,
        gate_up_per_rank: Vec<Vec<u8>>,
        down_per_rank: Vec<Vec<u8>>,
    },
}

fn read_scalar_f32_raw(store: &RawSafetensorsStore, key: &str) -> Result<f32> {
    let meta = store
        .meta(key)
        .ok_or_else(|| anyhow::anyhow!("missing scalar tensor '{key}'"))?;
    let f32_bytes = bytes_to_f32_raw(meta.dtype, &store.read_tensor(key)?)?;
    if f32_bytes.len() < 4 {
        bail!("scalar tensor '{key}' has {} bytes < 4", f32_bytes.len());
    }
    let mut best = 0.0f32;
    for chunk in f32_bytes.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(*chunk);
        if v.abs() > best.abs() {
            best = v;
        }
    }
    Ok(best)
}

fn read_nvfp4_eff_scale(store: &RawSafetensorsStore, prefix: &str, is_ct: bool) -> Result<f32> {
    if is_ct {
        let k = format!("{prefix}.weight_global_scale");
        if store.has(&k) {
            let raw = read_scalar_f32_raw(store, &k)?;
            Ok(if raw != 0.0 { 1.0 / raw } else { 1.0 })
        } else {
            Ok(1.0)
        }
    } else {
        let k = format!("{prefix}.weight_scale_2");
        if store.has(&k) {
            read_scalar_f32_raw(store, &k)
        } else {
            Ok(1.0)
        }
    }
}

fn prepare_fp8_chunk(
    store: &RawSafetensorsStore,
    base: &str,
    e_start: usize,
    e_end: usize,
    d: Fp8MoeDims,
) -> Result<Fp8MoeChunk> {
    let count = e_end - e_start;
    let mut w13_w: Vec<Vec<u8>> = (0..d.tp)
        .map(|r| Vec::with_capacity(count * 2 * d.inter_locals[r] * d.hidden_size))
        .collect();
    let mut w13_s: Vec<Vec<u8>> = (0..d.tp)
        .map(|r| Vec::with_capacity(count * 2 * d.nb_locals[r] * d.kb_h * 4))
        .collect();
    let mut w2_w: Vec<Vec<u8>> = (0..d.tp)
        .map(|r| Vec::with_capacity(count * d.hidden_size * d.inter_locals[r]))
        .collect();
    let mut w2_s: Vec<Vec<u8>> = (0..d.tp)
        .map(|r| Vec::with_capacity(count * d.nb_h * d.kb_locals[r] * 4))
        .collect();
    let inter_off = crate::tp3_shard::shard_offsets(&d.inter_locals);
    let nb_off = crate::tp3_shard::shard_offsets(&d.nb_locals);

    for e in e_start..e_end {
        let gwk = format!("{base}.{e}.gate_proj.weight");
        let uwk = format!("{base}.{e}.up_proj.weight");
        let gsk = format!("{base}.{e}.gate_proj.weight_scale_inv");
        let usk = format!("{base}.{e}.up_proj.weight_scale_inv");
        let dwk = format!("{base}.{e}.down_proj.weight");
        let dsk = format!("{base}.{e}.down_proj.weight_scale_inv");
        let meta_req = |k: &str| {
            store
                .meta(k)
                .ok_or_else(|| anyhow::anyhow!("missing '{k}'"))
        };
        let (gwm, uwm, gsm, usm, dsm) = (
            meta_req(&gwk)?,
            meta_req(&uwk)?,
            meta_req(&gsk)?,
            meta_req(&usk)?,
            meta_req(&dsk)?,
        );
        let gw_raw = store.read_tensor(&gwk)?;
        let uw_raw = store.read_tensor(&uwk)?;
        let gs_f32 = bytes_to_f32_raw(gsm.dtype, &store.read_tensor(&gsk)?)?;
        let us_f32 = bytes_to_f32_raw(usm.dtype, &store.read_tensor(&usk)?)?;
        let (g_eb, u_eb) = (gwm.dtype.elem_bytes(), uwm.dtype.elem_bytes());
        for r in 0..d.tp {
            let (r_inter, r_nb) = (inter_off[r], nb_off[r]);
            w13_w[r].extend_from_slice(row_slice_bytes(
                &gw_raw,
                &gwm.shape,
                g_eb,
                r_inter,
                d.inter_locals[r],
            )?);
            w13_w[r].extend_from_slice(row_slice_bytes(
                &uw_raw,
                &uwm.shape,
                u_eb,
                r_inter,
                d.inter_locals[r],
            )?);
            w13_s[r].extend_from_slice(row_slice_bytes(
                &gs_f32,
                &gsm.shape,
                4,
                r_nb,
                d.nb_locals[r],
            )?);
            w13_s[r].extend_from_slice(row_slice_bytes(
                &us_f32,
                &usm.shape,
                4,
                r_nb,
                d.nb_locals[r],
            )?);
        }
        let dw_raw = store.read_tensor(&dwk)?;
        append_col_split_tp_w(
            &dw_raw,
            d.hidden_size,
            d.moe_inter,
            1,
            &mut w2_w,
            &d.inter_locals,
        )?;
        let ds_f32 = bytes_to_f32_raw(dsm.dtype, &store.read_tensor(&dsk)?)?;
        let kb_total: usize = d.kb_locals.iter().sum();
        append_col_split_tp_w(&ds_f32, d.nb_h, kb_total, 4, &mut w2_s, &d.kb_locals)?;
    }

    Ok(Fp8MoeChunk {
        w13_w,
        w13_s,
        w2_w,
        w2_s,
    })
}

fn prepare_nvfp4_chunk(
    store: &RawSafetensorsStore,
    base: &str,
    e_start: usize,
    e_end: usize,
    d: Nvfp4MoeDims,
    is_ct: bool,
) -> Result<Nvfp4MoeChunk> {
    let count = e_end - e_start;
    let h_half = d.hidden_size / 2;
    let h_grp = d.hidden_size / 16;
    let i_halves: Vec<usize> = d.inter_locals.iter().map(|v| v / 2).collect();
    let i_grps: Vec<usize> = d.inter_locals.iter().map(|v| v / 16).collect();

    let mut w13_c: Vec<Vec<u8>> = (0..d.tp)
        .map(|r| Vec::with_capacity(count * 2 * d.inter_locals[r] * h_half))
        .collect();
    let mut w13_s: Vec<Vec<u8>> = (0..d.tp)
        .map(|r| Vec::with_capacity(count * 2 * d.inter_locals[r] * h_grp))
        .collect();
    let mut w13_g = Vec::with_capacity(count);
    let mut w2_c: Vec<Vec<u8>> = (0..d.tp)
        .map(|r| Vec::with_capacity(count * d.hidden_size * i_halves[r]))
        .collect();
    let mut w2_s: Vec<Vec<u8>> = (0..d.tp)
        .map(|r| Vec::with_capacity(count * d.hidden_size * i_grps[r]))
        .collect();
    let inter_off = crate::tp3_shard::shard_offsets(&d.inter_locals);
    let mut w2_g = Vec::with_capacity(count);

    let code_suf = if is_ct { "weight_packed" } else { "weight" };
    for e in e_start..e_end {
        let gp = format!("{base}.{e}.gate_proj");
        let up = format!("{base}.{e}.up_proj");
        let dp = format!("{base}.{e}.down_proj");

        let gck = format!("{gp}.{code_suf}");
        let uck = format!("{up}.{code_suf}");
        let gsk = format!("{gp}.weight_scale");
        let usk = format!("{up}.weight_scale");
        let dck = format!("{dp}.{code_suf}");
        let dsk = format!("{dp}.weight_scale");

        let gcm = store
            .meta(&gck)
            .ok_or_else(|| anyhow::anyhow!("missing '{gck}'"))?;
        let ucm = store
            .meta(&uck)
            .ok_or_else(|| anyhow::anyhow!("missing '{uck}'"))?;
        let gsm = store
            .meta(&gsk)
            .ok_or_else(|| anyhow::anyhow!("missing '{gsk}'"))?;
        let usm = store
            .meta(&usk)
            .ok_or_else(|| anyhow::anyhow!("missing '{usk}'"))?;

        let gc_raw = store.read_tensor(&gck)?;
        let uc_raw = store.read_tensor(&uck)?;
        let mut gs_raw = store.read_tensor(&gsk)?;
        let mut us_raw = store.read_tensor(&usk)?;
        let sg = read_nvfp4_eff_scale(store, &gp, is_ct)?;
        let su = read_nvfp4_eff_scale(store, &up, is_ct)?;
        let common = sg.abs().max(su.abs()).max(1e-30);
        if (sg - common).abs() > 1e-12 {
            rescale_fp8_e4m3_inplace(&mut gs_raw, sg / common);
        }
        if (su - common).abs() > 1e-12 {
            rescale_fp8_e4m3_inplace(&mut us_raw, su / common);
        }
        w13_g.push(common);

        for r in 0..d.tp {
            let r_inter = inter_off[r];
            let w = d.inter_locals[r];
            w13_c[r].extend_from_slice(row_slice_bytes(&gc_raw, &gcm.shape, 1, r_inter, w)?);
            w13_c[r].extend_from_slice(row_slice_bytes(&uc_raw, &ucm.shape, 1, r_inter, w)?);
            w13_s[r].extend_from_slice(row_slice_bytes(&gs_raw, &gsm.shape, 1, r_inter, w)?);
            w13_s[r].extend_from_slice(row_slice_bytes(&us_raw, &usm.shape, 1, r_inter, w)?);
        }

        let dc_raw = store.read_tensor(&dck)?;
        let ds_raw = store.read_tensor(&dsk)?;
        let half_total: usize = i_halves.iter().sum();
        let grp_total: usize = i_grps.iter().sum();
        append_col_split_tp_w(&dc_raw, d.hidden_size, half_total, 1, &mut w2_c, &i_halves)?;
        append_col_split_tp_w(&ds_raw, d.hidden_size, grp_total, 1, &mut w2_s, &i_grps)?;
        w2_g.push(read_nvfp4_eff_scale(store, &dp, is_ct)?);
    }

    Ok(Nvfp4MoeChunk {
        w13_c,
        w13_s,
        w13_g,
        w2_c,
        w2_s,
        w2_g,
    })
}

/// Prepares one MoE (or Dense MLP) layer under `src_mlp_prefix` into canonical `canon_mlp_prefix`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_moe_or_dense_mlp(
    store: &RawSafetensorsStore,
    src_mlp_prefix: &str,
    canon_mlp_prefix: &str,
    num_experts: usize,
    hidden_size: usize,
    moe_inter: usize,
    tp: usize,
    expert_threads: usize,
) -> Result<PreparedMoePayload> {
    let fmt = detect_moe_source_fmt(store, src_mlp_prefix);
    let base = format!("{src_mlp_prefix}.experts");
    // Uneven-TP aware intermediate widths (TP3: 192/160/160 for moe_inter=512, 32-aligned so
    // the NVFP4 QPN2/VEC4 prepack + tensor-core prefill kernels are eligible — see
    // `tp3_shard::MOE_INTER_ALIGN`).
    let inter_locals = crate::tp3_shard::moe_inter_split(moe_inter, tp, 16)
        .unwrap_or_else(|_| vec![moe_inter / tp; tp]);

    match fmt {
        Qwen4MoeSourceFmt::PerExpertFp8 => {
            let gs0 = store
                .meta(&format!("{base}.0.gate_proj.weight_scale_inv"))
                .ok_or_else(|| anyhow::anyhow!("missing '{base}.0.gate_proj.weight_scale_inv'"))?;
            let block_n = moe_inter / gs0.shape[0].max(1);
            let block_k = hidden_size / gs0.shape[1].max(1);
            if inter_locals.iter().any(|v| !v.is_multiple_of(block_n))
                || !hidden_size.is_multiple_of(block_k)
            {
                bail!(
                    "FP8 MoE dims ({inter_locals:?}, {hidden_size}) not divisible by block ({block_n}, {block_k})"
                );
            }
            let dims = Fp8MoeDims {
                num_experts,
                tp,
                hidden_size,
                moe_inter,
                inter_locals: inter_locals.clone(),
                nb_locals: inter_locals.iter().map(|v| v / block_n).collect(),
                kb_h: hidden_size / block_k,
                nb_h: hidden_size / block_n,
                kb_locals: inter_locals.iter().map(|v| v / block_k).collect(),
                w13_nbytes: inter_locals
                    .iter()
                    .map(|v| (num_experts * 2 * v * hidden_size) as u64)
                    .collect(),
                w2_nbytes: inter_locals
                    .iter()
                    .map(|v| (num_experts * hidden_size * v) as u64)
                    .collect(),
            };
            let n_chunks = expert_threads.min(num_experts.max(1));
            let chunk_size = num_experts.div_ceil(n_chunks);
            let chunks = std::thread::scope(|s| -> Result<Vec<Fp8MoeChunk>> {
                let base_r = base.as_str();
                let mut handles = Vec::with_capacity(n_chunks);
                let mut start = 0usize;
                while start < num_experts {
                    let end = (start + chunk_size).min(num_experts);
                    let dims_r = dims.clone();
                    handles
                        .push(s.spawn(move || prepare_fp8_chunk(store, base_r, start, end, dims_r)));
                    start = end;
                }
                let mut out = Vec::with_capacity(handles.len());
                for h in handles {
                    out.push(
                        h.join()
                            .map_err(|_| anyhow::anyhow!("FP8 MoE worker panicked"))??,
                    );
                }
                Ok(out)
            })?;
            Ok(PreparedMoePayload::Fp8Block {
                canon_prefix: canon_mlp_prefix.to_string(),
                dims,
                chunks,
            })
        }
        Qwen4MoeSourceFmt::PerExpertNvfp4Ct | Qwen4MoeSourceFmt::PerExpertNvfp4Modelopt => {
            if !hidden_size.is_multiple_of(16) || inter_locals.iter().any(|v| !v.is_multiple_of(16)) {
                bail!(
                    "NVFP4 MoE requires hidden_size ({hidden_size}) and inter_locals ({inter_locals:?}) divisible by 16"
                );
            }
            let is_ct = fmt == Qwen4MoeSourceFmt::PerExpertNvfp4Ct;
            let dims = Nvfp4MoeDims {
                num_experts,
                tp,
                hidden_size,
                moe_inter,
                inter_locals: inter_locals.clone(),
                w13_c_nbytes: inter_locals
                    .iter()
                    .map(|v| (num_experts * 2 * v * (hidden_size / 2)) as u64)
                    .collect(),
                w13_s_nbytes: inter_locals
                    .iter()
                    .map(|v| (num_experts * 2 * v * (hidden_size / 16)) as u64)
                    .collect(),
                w2_c_nbytes: inter_locals
                    .iter()
                    .map(|v| (num_experts * hidden_size * (v / 2)) as u64)
                    .collect(),
                w2_s_nbytes: inter_locals
                    .iter()
                    .map(|v| (num_experts * hidden_size * (v / 16)) as u64)
                    .collect(),
            };
            let n_chunks = expert_threads.min(num_experts.max(1));
            let chunk_size = num_experts.div_ceil(n_chunks);
            let chunks = std::thread::scope(|s| -> Result<Vec<Nvfp4MoeChunk>> {
                let base_r = base.as_str();
                let mut handles = Vec::with_capacity(n_chunks);
                let mut start = 0usize;
                while start < num_experts {
                    let end = (start + chunk_size).min(num_experts);
                    let dims_r = dims.clone();
                    handles.push(s.spawn(move || {
                        prepare_nvfp4_chunk(store, base_r, start, end, dims_r, is_ct)
                    }));
                    start = end;
                }
                let mut out = Vec::with_capacity(handles.len());
                for h in handles {
                    out.push(
                        h.join()
                            .map_err(|_| anyhow::anyhow!("NVFP4 MoE worker panicked"))??,
                    );
                }
                Ok(out)
            })?;
            Ok(PreparedMoePayload::Nvfp4 {
                canon_prefix: canon_mlp_prefix.to_string(),
                dims,
                chunks,
            })
        }
        Qwen4MoeSourceFmt::PerExpertDense => prepare_per_expert_dense(
            store,
            &base,
            canon_mlp_prefix,
            num_experts,
            hidden_size,
            moe_inter,
            tp,
        ),
        Qwen4MoeSourceFmt::Packed3dDense => prepare_packed3d_dense(
            store,
            &base,
            canon_mlp_prefix,
            num_experts,
            hidden_size,
            moe_inter,
            tp,
        ),
        Qwen4MoeSourceFmt::Packed3dFp8 => prepare_packed3d_fp8(
            store,
            &base,
            canon_mlp_prefix,
            num_experts,
            hidden_size,
            moe_inter,
            tp,
        ),
        Qwen4MoeSourceFmt::Packed3dNvfp4 => prepare_packed3d_nvfp4(
            store,
            &base,
            canon_mlp_prefix,
            num_experts,
            hidden_size,
            moe_inter,
            tp,
        ),
        Qwen4MoeSourceFmt::DenseMlpOnly => {
            prepare_dense_mlp_only(store, src_mlp_prefix, canon_mlp_prefix, hidden_size, tp)
        }
    }
}
