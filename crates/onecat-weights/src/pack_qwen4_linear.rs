// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Sharded FP16 & NVFP4 linear projection packing helpers for Qwen4-MoE.

use anyhow::{Result, bail};

use crate::pack_ops::{concat_rows, dequant_fp8_block_to_fp16, rescale_fp8_e4m3_inplace};
use crate::pack_qwen4_aux::{
    packer_threads, parallel_bytes_to_fp16_with_threads, row_slice_bytes, split_cols_tp,
    write_ranks_parallel,
};
use crate::st_reader::{RawSafetensorsStore, RawStDtype};
use crate::stream_writer::{StreamingOnecwWriter, bytes_to_f32_raw, bytes_to_fp16_raw};

const PARALLEL_WRITE_THRESHOLD: usize = 256 * 1024;

pub(crate) struct ShardedTensor {
    pub(crate) canon: String,
    pub(crate) dtype: &'static str,
    pub(crate) layout: &'static str,
    pub(crate) global_scale: f32,
    pub(crate) shape: Vec<i64>,
    pub(crate) per_rank: Vec<Vec<u8>>,
    /// Per-rank shapes for uneven TP (e.g. the TP3 q-head split 6/6/4). Empty means
    /// every rank uses `shape`; index `r` overrides rank `r` only.
    pub(crate) per_shape: Vec<Vec<i64>>,
}

pub(crate) fn write_rank_tensor(
    w: &mut StreamingOnecwWriter,
    t: &ShardedTensor,
    r: usize,
) -> Result<()> {
    let payload = &t.per_rank[r];
    let shape = t
        .per_shape
        .get(r)
        .filter(|s| !s.is_empty())
        .unwrap_or(&t.shape)
        .clone();
    w.add_tensor(
        &t.canon,
        Some(payload),
        t.dtype,
        t.layout,
        shape,
        payload.len() as u64,
        false,
        t.global_scale,
        false,
    )
}

pub(crate) fn write_sharded_tensor(
    writers: &mut [StreamingOnecwWriter],
    t: &ShardedTensor,
) -> Result<()> {
    let per_rank_bytes = t.per_rank.first().map_or(0, Vec::len);
    if writers.len() > 1 && per_rank_bytes >= PARALLEL_WRITE_THRESHOLD {
        write_ranks_parallel(writers, |r, w| write_rank_tensor(w, t, r))
    } else {
        for (r, w) in writers.iter_mut().enumerate() {
            write_rank_tensor(w, t, r)?;
        }
        Ok(())
    }
}

pub(crate) fn nvfp4_linear_info(
    store: &RawSafetensorsStore,
    prefix: &str,
) -> Result<Option<(String, String, f32)>> {
    let pk = format!("{prefix}.weight_packed");
    let sk = format!("{prefix}.weight_scale");
    if store.has(&pk) && store.has(&sk) {
        let gsk = format!("{prefix}.weight_global_scale");
        let eff = if let Some(m) = store.meta(&gsk) {
            let b = bytes_to_f32_raw(m.dtype, &store.read_tensor(&gsk)?)?;
            let raw = b
                .get(..4)
                .and_then(|s| s.try_into().ok())
                .map_or(1.0f32, f32::from_le_bytes);
            if raw != 0.0 { 1.0 / raw } else { 1.0 }
        } else {
            1.0
        };
        return Ok(Some((pk, sk, eff)));
    }
    let wk = format!("{prefix}.weight");
    let ws2 = format!("{prefix}.weight_scale_2");
    if store.has(&wk) && store.has(&sk) && store.has(&ws2) {
        let m = store
            .meta(&ws2)
            .ok_or_else(|| anyhow::anyhow!("missing '{ws2}'"))?;
        let b = bytes_to_f32_raw(m.dtype, &store.read_tensor(&ws2)?)?;
        let eff = b
            .get(..4)
            .and_then(|s| s.try_into().ok())
            .map_or(1.0f32, f32::from_le_bytes);
        return Ok(Some((wk, sk, eff)));
    }
    Ok(None)
}

pub(crate) fn read_tensor_fp16_if_fp8(
    store: &RawSafetensorsStore,
    src_key: &str,
) -> Result<(RawStDtype, Vec<u8>)> {
    let meta = store
        .meta(src_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_key}'"))?;
    let raw = store.read_tensor(src_key)?;
    if meta.dtype != RawStDtype::Fp8E4m3 {
        return Ok((meta.dtype, raw));
    }
    if meta.shape.len() != 2 {
        bail!(
            "FP8 block dequant requires 2D tensor for '{src_key}', got {:?}",
            meta.shape
        );
    }
    let scale_key = if let Some(prefix) = src_key.strip_suffix(".weight") {
        let inv = format!("{prefix}.weight_scale_inv");
        if store.has(&inv) {
            inv
        } else {
            format!("{prefix}.weight_scale")
        }
    } else {
        format!("{src_key}_scale_inv")
    };
    let sm = store
        .meta(&scale_key)
        .ok_or_else(|| anyhow::anyhow!("missing FP8 scale '{scale_key}' for '{src_key}'"))?;
    let s_f32 = bytes_to_f32_raw(sm.dtype, &store.read_tensor(&scale_key)?)?;
    let (s_rows, s_cols) = match sm.shape.as_slice() {
        [sr, sc] => (*sr, *sc),
        [sr] => (*sr, 1),
        [] => (1, 1),
        other => bail!("unsupported FP8 scale shape {other:?} for '{scale_key}'"),
    };
    let fp16 =
        dequant_fp8_block_to_fp16(&raw, &s_f32, meta.shape[0], meta.shape[1], s_rows, s_cols)?;
    Ok((RawStDtype::F16, fp16))
}

pub(crate) fn prepare_sharded_fp16(
    store: &RawSafetensorsStore,
    src_key: &str,
    canon: String,
    axis: usize,
    tp: usize,
    max_threads: usize,
    widths: Option<&[usize]>,
) -> Result<ShardedTensor> {
    let meta = store
        .meta(src_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_key}'"))?;
    if meta.shape.len() != 2 {
        bail!("expected 2D tensor for '{src_key}', got {:?}", meta.shape);
    }
    let (rows, cols) = (meta.shape[0], meta.shape[1]);
    let (dtype, raw) = read_tensor_fp16_if_fp8(store, src_key)?;
    let eb = dtype.elem_bytes();
    let budget = max_threads.max(1);
    let total = if axis == 0 { rows } else { cols };
    let ws: Vec<usize> = match widths {
        Some(w) => {
            if w.len() != tp {
                bail!("'{src_key}' widths len {} != tp {tp}", w.len());
            }
            if w.iter().sum::<usize>() != total {
                bail!("'{src_key}' widths {w:?} do not sum to {total}");
            }
            w.to_vec()
        }
        None => {
            if !total.is_multiple_of(tp) {
                bail!("'{src_key}' dim {total} not divisible by tp={tp}");
            }
            vec![total / tp; tp]
        }
    };
    let offs = crate::tp3_shard::shard_offsets(&ws);
    let uniform = crate::tp3_shard::is_uniform(&ws);

    if axis == 0 {
        let per_rank = if tp > 1 && budget > 1 && raw.len() >= 2 * 1024 * 1024 {
            let sub_threads = (budget / tp).max(1);
            std::thread::scope(|s| -> Result<Vec<Vec<u8>>> {
                let mut handles = Vec::with_capacity(tp);
                for r in 0..tp {
                    let slice = row_slice_bytes(&raw, &meta.shape, eb, offs[r], ws[r])?;
                    handles.push(s.spawn(move || {
                        parallel_bytes_to_fp16_with_threads(dtype, slice, sub_threads)
                    }));
                }
                let mut out = Vec::with_capacity(tp);
                for h in handles {
                    out.push(
                        h.join()
                            .map_err(|_| anyhow::anyhow!("sharded fp16 worker panicked"))??,
                    );
                }
                Ok(out)
            })?
        } else {
            (0..tp)
                .map(|r| {
                    let sl = row_slice_bytes(&raw, &meta.shape, eb, offs[r], ws[r])?;
                    parallel_bytes_to_fp16_with_threads(dtype, sl, budget)
                })
                .collect::<Result<Vec<_>>>()?
        };
        Ok(ShardedTensor {
            canon,
            dtype: "fp16",
            layout: "row_major",
            global_scale: 1.0,
            shape: vec![ws[0] as i64, cols as i64],
            per_rank,
            per_shape: if uniform {
                Vec::new()
            } else {
                ws.iter()
                    .map(|w| vec![*w as i64, cols as i64])
                    .collect()
            },
        })
    } else {
        let per_rank = crate::pack_qwen4_aux::split_cols_tp_w(&raw, rows, cols, eb, &ws)?
            .into_iter()
            .map(|sh| parallel_bytes_to_fp16_with_threads(dtype, &sh, budget))
            .collect::<Result<Vec<_>>>()?;
        Ok(ShardedTensor {
            canon,
            dtype: "fp16",
            layout: "row_major",
            global_scale: 1.0,
            shape: vec![rows as i64, ws[0] as i64],
            per_rank,
            per_shape: if uniform {
                Vec::new()
            } else {
                ws.iter()
                    .map(|w| vec![rows as i64, *w as i64])
                    .collect()
            },
        })
    }
}

pub(crate) fn prepare_sharded_linear(
    store: &RawSafetensorsStore,
    src_prefix: &str,
    canon_prefix: &str,
    axis: usize,
    tp: usize,
    max_threads: usize,
    widths: Option<&[usize]>,
) -> Result<Vec<ShardedTensor>> {
    if let Some((ck, sk, eff)) = nvfp4_linear_info(store, src_prefix)? {
        let cm = store
            .meta(&ck)
            .ok_or_else(|| anyhow::anyhow!("missing '{ck}'"))?;
        let sm = store
            .meta(&sk)
            .ok_or_else(|| anyhow::anyhow!("missing '{sk}'"))?;
        let c_raw = store.read_tensor(&ck)?;
        let s_raw = store.read_tensor(&sk)?;
        let (rows, c_cols, s_cols) = (cm.shape[0], cm.shape[1], sm.shape[1]);
        let total = if axis == 0 { rows } else { c_cols };
        let ws: Vec<usize> = match widths {
            Some(w) => {
                if w.len() != tp {
                    bail!("NVFP4 '{ck}' widths len {} != tp {tp}", w.len());
                }
                if w.iter().sum::<usize>() != total {
                    bail!("NVFP4 '{ck}' widths {w:?} do not sum to {total}");
                }
                w.to_vec()
            }
            None => {
                if !total.is_multiple_of(tp) {
                    bail!("NVFP4 tensor '{ck}' dim {total} is not divisible by tp={tp}");
                }
                vec![total / tp; tp]
            }
        };
        let offs = crate::tp3_shard::shard_offsets(&ws);
        let uniform = crate::tp3_shard::is_uniform(&ws);
        if axis == 0 {
            let c_per_rank = (0..tp)
                .map(|r| Ok(row_slice_bytes(&c_raw, &cm.shape, 1, offs[r], ws[r])?.to_vec()))
                .collect::<Result<Vec<_>>>()?;
            let s_per_rank = (0..tp)
                .map(|r| Ok(row_slice_bytes(&s_raw, &sm.shape, 1, offs[r], ws[r])?.to_vec()))
                .collect::<Result<Vec<_>>>()?;
            return Ok(vec![
                ShardedTensor {
                    canon: format!("{canon_prefix}.weight_packed"),
                    dtype: "nvfp4_e2m1",
                    layout: "nvfp4_raw",
                    global_scale: eff,
                    shape: vec![ws[0] as i64, c_cols as i64],
                    per_rank: c_per_rank,
                    per_shape: if uniform {
                        Vec::new()
                    } else {
                        ws.iter().map(|w| vec![*w as i64, c_cols as i64]).collect()
                    },
                },
                ShardedTensor {
                    canon: format!("{canon_prefix}.weight_scale"),
                    dtype: "fp8_e4m3",
                    layout: "nvfp4_raw",
                    global_scale: eff,
                    shape: vec![ws[0] as i64, s_cols as i64],
                    per_rank: s_per_rank,
                    per_shape: if uniform {
                        Vec::new()
                    } else {
                        ws.iter().map(|w| vec![*w as i64, s_cols as i64]).collect()
                    },
                },
            ]);
        }
        // axis == 1: column split. NVFP4 scales are grouped 16 columns per scale, so each
        // per-rank width must be a multiple of 16 and the scale width is width / 16.
        let sws: Vec<usize> = if s_cols * 16 == c_cols {
            let mut v = Vec::with_capacity(tp);
            for &w in &ws {
                if !w.is_multiple_of(16) {
                    bail!("NVFP4 '{ck}' width {w} is not a multiple of 16");
                }
                v.push(w / 16);
            }
            v
        } else if s_cols == c_cols {
            ws.clone()
        } else {
            bail!(
                "NVFP4 '{ck}' unsupported scale ratio: c_cols={c_cols}, s_cols={s_cols}"
            );
        };
        let c_per_rank = crate::pack_qwen4_aux::split_cols_tp_w(&c_raw, rows, c_cols, 1, &ws)?;
        let s_per_rank = crate::pack_qwen4_aux::split_cols_tp_w(&s_raw, rows, s_cols, 1, &sws)?;
        return Ok(vec![
            ShardedTensor {
                canon: format!("{canon_prefix}.weight_packed"),
                dtype: "nvfp4_e2m1",
                layout: "nvfp4_raw",
                global_scale: eff,
                shape: vec![rows as i64, ws[0] as i64],
                per_rank: c_per_rank,
                per_shape: if uniform {
                    Vec::new()
                } else {
                    ws.iter().map(|w| vec![rows as i64, *w as i64]).collect()
                },
            },
            ShardedTensor {
                canon: format!("{canon_prefix}.weight_scale"),
                dtype: "fp8_e4m3",
                layout: "nvfp4_raw",
                global_scale: eff,
                shape: vec![rows as i64, sws[0] as i64],
                per_rank: s_per_rank,
                per_shape: if uniform {
                    Vec::new()
                } else {
                    sws.iter().map(|w| vec![rows as i64, *w as i64]).collect()
                },
            },
        ]);
    }
    Ok(vec![prepare_sharded_fp16(
        store,
        &format!("{src_prefix}.weight"),
        format!("{canon_prefix}.weight"),
        axis,
        tp,
        max_threads,
        widths,
    )?])
}

pub(crate) fn prepare_kv_sharded_linear(
    store: &RawSafetensorsStore,
    src_prefix: &str,
    canon_prefix: &str,
    num_kv_heads: usize,
    head_dim: usize,
    tp: usize,
    max_threads: usize,
) -> Result<Vec<ShardedTensor>> {
    if num_kv_heads >= tp {
        return prepare_sharded_linear(
            store,
            src_prefix,
            canon_prefix,
            0,
            tp,
            max_threads,
            None,
        );
    }
    // Even TP (kv distributed) vs uneven TP (every rank holds ALL kv heads).
    let full_rep = !tp.is_multiple_of(num_kv_heads);
    let rep = (tp / num_kv_heads).max(1);
    let local_rows = if full_rep {
        num_kv_heads * head_dim
    } else {
        head_dim
    };
    if let Some((ck, sk, eff)) = nvfp4_linear_info(store, src_prefix)? {
        let cm = store
            .meta(&ck)
            .ok_or_else(|| anyhow::anyhow!("missing '{ck}'"))?;
        let sm = store
            .meta(&sk)
            .ok_or_else(|| anyhow::anyhow!("missing '{sk}'"))?;
        let c_raw = store.read_tensor(&ck)?;
        let s_raw = store.read_tensor(&sk)?;
        let mut c_heads = Vec::with_capacity(num_kv_heads);
        let mut s_heads = Vec::with_capacity(num_kv_heads);
        for h in 0..num_kv_heads {
            c_heads.push(row_slice_bytes(&c_raw, &cm.shape, 1, h * head_dim, head_dim)?.to_vec());
            s_heads.push(row_slice_bytes(&s_raw, &sm.shape, 1, h * head_dim, head_dim)?.to_vec());
        }
        let (c_ranks, s_ranks): (Vec<Vec<u8>>, Vec<Vec<u8>>) = if full_rep {
            let cp: Vec<&[u8]> = c_heads.iter().map(|v| v.as_slice()).collect();
            let sp: Vec<&[u8]> = s_heads.iter().map(|v| v.as_slice()).collect();
            let all_c = crate::pack_ops::concat_rows(&cp);
            let all_s = crate::pack_ops::concat_rows(&sp);
            ((0..tp).map(|_| all_c.clone()).collect(), (0..tp).map(|_| all_s.clone()).collect())
        } else {
            (
                (0..tp).map(|r| c_heads[r / rep].clone()).collect(),
                (0..tp).map(|r| s_heads[r / rep].clone()).collect(),
            )
        };
        return Ok(vec![
            ShardedTensor {
                canon: format!("{canon_prefix}.weight_packed"),
                dtype: "nvfp4_e2m1",
                layout: "nvfp4_raw",
                global_scale: eff,
                shape: vec![local_rows as i64, cm.shape[1] as i64],
                per_rank: c_ranks,
                per_shape: Vec::new(),
            },
            ShardedTensor {
                canon: format!("{canon_prefix}.weight_scale"),
                dtype: "fp8_e4m3",
                layout: "nvfp4_raw",
                global_scale: eff,
                shape: vec![local_rows as i64, sm.shape[1] as i64],
                per_rank: s_ranks,
                per_shape: Vec::new(),
            },
        ]);
    }
    Ok(vec![prepare_kv_sharded_fp16(
        store,
        &format!("{src_prefix}.weight"),
        format!("{canon_prefix}.weight"),
        num_kv_heads,
        head_dim,
        tp,
        max_threads,
    )?])
}

pub(crate) fn prepare_kv_sharded_fp16(
    store: &RawSafetensorsStore,
    src_key: &str,
    canon: String,
    num_kv_heads: usize,
    head_dim: usize,
    tp: usize,
    max_threads: usize,
) -> Result<ShardedTensor> {
    if num_kv_heads >= tp {
        return prepare_sharded_fp16(store, src_key, canon, 0, tp, max_threads, None);
    }
    let full_rep = !tp.is_multiple_of(num_kv_heads);
    let rep = (tp / num_kv_heads).max(1);
    let meta = store
        .meta(src_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_key}'"))?;
    let cols = meta.shape[1];
    let (dtype, raw) = read_tensor_fp16_if_fp8(store, src_key)?;
    let eb = dtype.elem_bytes();
    let mut head_fp16 = Vec::with_capacity(num_kv_heads);
    for h in 0..num_kv_heads {
        let slice = row_slice_bytes(&raw, &meta.shape, eb, h * head_dim, head_dim)?;
        head_fp16.push(bytes_to_fp16_raw(dtype, slice)?);
    }
    let (per_rank, local_rows): (Vec<Vec<u8>>, usize) = if full_rep {
        let parts: Vec<&[u8]> = head_fp16.iter().map(|v| v.as_slice()).collect();
        let all = crate::pack_ops::concat_rows(&parts);
        ((0..tp).map(|_| all.clone()).collect(), num_kv_heads * head_dim)
    } else {
        (
            (0..tp).map(|r| head_fp16[r / rep].clone()).collect(),
            head_dim,
        )
    };
    Ok(ShardedTensor {
        canon,
        dtype: "fp16",
        layout: "row_major",
        global_scale: 1.0,
        shape: vec![local_rows as i64, cols as i64],
        per_rank,
        per_shape: Vec::new(),
    })
}

pub(crate) fn prepare_prefused_gate_up_linear(
    store: &RawSafetensorsStore,
    src_prefix: &str,
    canon_prefix: &str,
    tp: usize,
    widths: Option<&[usize]>,
) -> Result<Vec<ShardedTensor>> {
    if let Some((ck, sk, eff)) = nvfp4_linear_info(store, src_prefix)? {
        let cm = store
            .meta(&ck)
            .ok_or_else(|| anyhow::anyhow!("missing '{ck}'"))?;
        let sm = store
            .meta(&sk)
            .ok_or_else(|| anyhow::anyhow!("missing '{sk}'"))?;
        if cm.shape.len() != 2 || sm.shape.len() != 2 || cm.shape[0] != sm.shape[0] {
            bail!(
                "invalid pre-fused NVFP4 gate_up shapes codes={:?}, scales={:?}",
                cm.shape,
                sm.shape
            );
        }
        let inter = cm.shape[0] / 2;
        let ws: Vec<usize> = match widths {
            Some(w) => {
                if w.len() != tp || w.iter().sum::<usize>() != inter {
                    bail!("pre-fused NVFP4 '{ck}' widths {w:?} invalid for inter {inter}");
                }
                w.to_vec()
            }
            None => {
                if !inter.is_multiple_of(tp) {
                    bail!("pre-fused NVFP4 '{ck}' inter={inter} not divisible by tp={tp}");
                }
                vec![inter / tp; tp]
            }
        };
        let offs = crate::tp3_shard::shard_offsets(&ws);
        let uniform = crate::tp3_shard::is_uniform(&ws);
        let c_raw = store.read_tensor(&ck)?;
        let s_raw = store.read_tensor(&sk)?;
        let (mut c_ranks, mut s_ranks) = (Vec::with_capacity(tp), Vec::with_capacity(tp));
        for r in 0..tp {
            let gcr = row_slice_bytes(&c_raw, &cm.shape, 1, offs[r], ws[r])?;
            let ucr = row_slice_bytes(&c_raw, &cm.shape, 1, inter + offs[r], ws[r])?;
            let gsr = row_slice_bytes(&s_raw, &sm.shape, 1, offs[r], ws[r])?;
            let usr = row_slice_bytes(&s_raw, &sm.shape, 1, inter + offs[r], ws[r])?;
            c_ranks.push(concat_rows(&[gcr, ucr]));
            s_ranks.push(concat_rows(&[gsr, usr]));
        }
        return Ok(vec![
            ShardedTensor {
                canon: format!("{canon_prefix}.weight_packed"),
                dtype: "nvfp4_e2m1",
                layout: "nvfp4_raw",
                global_scale: eff,
                shape: vec![(2 * ws[0]) as i64, cm.shape[1] as i64],
                per_rank: c_ranks,
                per_shape: if uniform {
                    Vec::new()
                } else {
                    ws.iter()
                        .map(|w| vec![(2 * w) as i64, cm.shape[1] as i64])
                        .collect()
                },
            },
            ShardedTensor {
                canon: format!("{canon_prefix}.weight_scale"),
                dtype: "fp8_e4m3",
                layout: "nvfp4_raw",
                global_scale: eff,
                shape: vec![(2 * ws[0]) as i64, sm.shape[1] as i64],
                per_rank: s_ranks,
                per_shape: if uniform {
                    Vec::new()
                } else {
                    ws.iter()
                        .map(|w| vec![(2 * w) as i64, sm.shape[1] as i64])
                        .collect()
                },
            },
        ]);
    }
    let w_key = format!("{src_prefix}.weight");
    let meta = store
        .meta(&w_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{w_key}'"))?;
    if meta.shape.len() != 2 {
        bail!("pre-fused '{w_key}' shape {:?} not 2D", meta.shape);
    }
    let inter = meta.shape[0] / 2;
    let ws: Vec<usize> = match widths {
        Some(w) => {
            if w.len() != tp || w.iter().sum::<usize>() != inter {
                bail!("pre-fused '{w_key}' widths {w:?} invalid for inter {inter}");
            }
            w.to_vec()
        }
        None => {
            if !inter.is_multiple_of(tp) {
                bail!("pre-fused '{w_key}' inter={inter} not divisible by tp={tp}");
            }
            vec![inter / tp; tp]
        }
    };
    let offs = crate::tp3_shard::shard_offsets(&ws);
    let uniform = crate::tp3_shard::is_uniform(&ws);
    let cols = meta.shape[1];
    let (dtype, raw) = read_tensor_fp16_if_fp8(store, &w_key)?;
    let eb = dtype.elem_bytes();
    let mut per_rank = Vec::with_capacity(tp);
    for r in 0..tp {
        let g = bytes_to_fp16_raw(
            dtype,
            row_slice_bytes(&raw, &meta.shape, eb, offs[r], ws[r])?,
        )?;
        let u = bytes_to_fp16_raw(
            dtype,
            row_slice_bytes(&raw, &meta.shape, eb, inter + offs[r], ws[r])?,
        )?;
        per_rank.push(concat_rows(&[&g, &u]));
    }
    Ok(vec![ShardedTensor {
        canon: format!("{canon_prefix}.weight"),
        dtype: "fp16",
        layout: "row_major",
        global_scale: 1.0,
        shape: vec![(2 * ws[0]) as i64, cols as i64],
        per_rank,
        per_shape: if uniform {
            Vec::new()
        } else {
            ws.iter().map(|w| vec![(2 * w) as i64, cols as i64]).collect()
        },
    }])
}

pub(crate) fn prepare_fused_gate_up_linear(
    store: &RawSafetensorsStore,
    gate_prefix: &str,
    up_prefix: &str,
    canon_prefix: &str,
    tp: usize,
    widths: Option<&[usize]>,
) -> Result<Vec<ShardedTensor>> {
    if let (Some((gck, gsk, sg)), Some((uck, usk, su))) = (
        nvfp4_linear_info(store, gate_prefix)?,
        nvfp4_linear_info(store, up_prefix)?,
    ) {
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
        if gcm.shape[0] != ucm.shape[0] || gsm.shape[0] != usm.shape[0] {
            bail!(
                "fused NVFP4 gate/up mismatch: gate {:?}/{:?}, up {:?}/{:?}",
                gcm.shape,
                gsm.shape,
                ucm.shape,
                usm.shape
            );
        }
        let inter = gcm.shape[0];
        let ws: Vec<usize> = match widths {
            Some(w) => {
                if w.len() != tp || w.iter().sum::<usize>() != inter {
                    bail!("fused NVFP4 widths {w:?} invalid for inter {inter}");
                }
                w.to_vec()
            }
            None => {
                if !inter.is_multiple_of(tp) {
                    bail!("fused NVFP4 inter={inter} not divisible by tp={tp}");
                }
                vec![inter / tp; tp]
            }
        };
        let offs = crate::tp3_shard::shard_offsets(&ws);
        let uniform = crate::tp3_shard::is_uniform(&ws);
        let (gc, uc) = (store.read_tensor(&gck)?, store.read_tensor(&uck)?);
        let (mut gs, mut us) = (store.read_tensor(&gsk)?, store.read_tensor(&usk)?);
        let common = sg.abs().max(su.abs()).max(1e-30);
        if (sg - common).abs() > 1e-12 {
            rescale_fp8_e4m3_inplace(&mut gs, sg / common);
        }
        if (su - common).abs() > 1e-12 {
            rescale_fp8_e4m3_inplace(&mut us, su / common);
        }
        let (mut c_ranks, mut s_ranks) = (Vec::with_capacity(tp), Vec::with_capacity(tp));
        for r in 0..tp {
            let gcr = row_slice_bytes(&gc, &gcm.shape, 1, offs[r], ws[r])?;
            let ucr = row_slice_bytes(&uc, &ucm.shape, 1, offs[r], ws[r])?;
            let gsr = row_slice_bytes(&gs, &gsm.shape, 1, offs[r], ws[r])?;
            let usr = row_slice_bytes(&us, &usm.shape, 1, offs[r], ws[r])?;
            c_ranks.push(concat_rows(&[gcr, ucr]));
            s_ranks.push(concat_rows(&[gsr, usr]));
        }
        return Ok(vec![
            ShardedTensor {
                canon: format!("{canon_prefix}.weight_packed"),
                dtype: "nvfp4_e2m1",
                layout: "nvfp4_raw",
                global_scale: common,
                shape: vec![(2 * ws[0]) as i64, gcm.shape[1] as i64],
                per_rank: c_ranks,
                per_shape: if uniform {
                    Vec::new()
                } else {
                    ws.iter()
                        .map(|w| vec![(2 * w) as i64, gcm.shape[1] as i64])
                        .collect()
                },
            },
            ShardedTensor {
                canon: format!("{canon_prefix}.weight_scale"),
                dtype: "fp8_e4m3",
                layout: "nvfp4_raw",
                global_scale: common,
                shape: vec![(2 * ws[0]) as i64, gsm.shape[1] as i64],
                per_rank: s_ranks,
                per_shape: if uniform {
                    Vec::new()
                } else {
                    ws.iter()
                        .map(|w| vec![(2 * w) as i64, gsm.shape[1] as i64])
                        .collect()
                },
            },
        ]);
    }
    Ok(vec![prepare_fused_gate_up_fp16(
        store,
        &format!("{gate_prefix}.weight"),
        &format!("{up_prefix}.weight"),
        format!("{canon_prefix}.weight"),
        tp,
        widths,
    )?])
}

pub(crate) fn prepare_fused_gate_up_fp16(
    store: &RawSafetensorsStore,
    gate_key: &str,
    up_key: &str,
    canon: String,
    tp: usize,
    widths: Option<&[usize]>,
) -> Result<ShardedTensor> {
    let gm = store
        .meta(gate_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{gate_key}'"))?;
    let um = store
        .meta(up_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{up_key}'"))?;
    let inter = gm.shape[0];
    let ws: Vec<usize> = match widths {
        Some(w) => {
            if w.len() != tp || w.iter().sum::<usize>() != inter {
                bail!("fused gate/up widths {w:?} invalid for inter {inter}");
            }
            w.to_vec()
        }
        None => {
            if !inter.is_multiple_of(tp) {
                bail!("gate/up rows not divisible by tp={tp}");
            }
            vec![inter / tp; tp]
        }
    };
    let offs = crate::tp3_shard::shard_offsets(&ws);
    let uniform = crate::tp3_shard::is_uniform(&ws);
    let cols = gm.shape[1];
    let (g_dtype, g_raw) = read_tensor_fp16_if_fp8(store, gate_key)?;
    let (u_dtype, u_raw) = read_tensor_fp16_if_fp8(store, up_key)?;
    let (geb, ueb) = (g_dtype.elem_bytes(), u_dtype.elem_bytes());
    let mut per_rank = Vec::with_capacity(tp);
    for r in 0..tp {
        let g = bytes_to_fp16_raw(
            g_dtype,
            row_slice_bytes(&g_raw, &gm.shape, geb, offs[r], ws[r])?,
        )?;
        let u = bytes_to_fp16_raw(
            u_dtype,
            row_slice_bytes(&u_raw, &um.shape, ueb, offs[r], ws[r])?,
        )?;
        per_rank.push(concat_rows(&[&g, &u]));
    }
    Ok(ShardedTensor {
        canon,
        dtype: "fp16",
        layout: "row_major",
        global_scale: 1.0,
        shape: vec![(2 * ws[0]) as i64, cols as i64],
        per_rank,
        per_shape: if uniform {
            Vec::new()
        } else {
            ws.iter().map(|w| vec![(2 * w) as i64, cols as i64]).collect()
        },
    })
}

pub(crate) fn emit_sharded_fp16(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    src_key: &str,
    canon: &str,
    axis: usize,
) -> Result<()> {
    emit_sharded_fp16_w(writers, store, src_key, canon, axis, None)
}

/// Uneven-TP aware variant of [`emit_sharded_fp16`].

/// Concatenates whole row blocks `(start_row, n_rows)` of a row-major raw tensor.
pub(crate) fn row_blocks_gather_bytes(
    raw: &[u8],
    rows: usize,
    cols: usize,
    eb: usize,
    blocks: &[(usize, usize)],
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for (idx, &(start, n)) in blocks.iter().enumerate() {
        let s = start * cols * eb;
        let bytes = n * cols * eb;
        if start + n > rows || s + bytes > raw.len() {
            bail!(
                "row gather block {idx} [{start}, +{n}) out of range (rows={rows}, bytes={})",
                raw.len()
            );
        }
        out.extend_from_slice(&raw[s..s + bytes]);
    }
    Ok(out)
}

/// Concatenates whole column blocks `(start_col, n_cols)` of every row of a raw tensor.
pub(crate) fn col_blocks_gather_bytes(
    raw: &[u8],
    rows: usize,
    cols: usize,
    eb: usize,
    blocks: &[(usize, usize)],
) -> Result<Vec<u8>> {
    let out_cols: usize = blocks.iter().map(|&(_, w)| w).sum();
    if out_cols == 0 {
        bail!("col gather: empty block list");
    }
    let src_stride = cols * eb;
    let dst_stride = out_cols * eb;
    if raw.len() < rows * src_stride {
        bail!(
            "col gather: truncated source ({}, need {})",
            raw.len(),
            rows * src_stride
        );
    }
    let mut out = vec![0u8; rows * dst_stride];
    for r in 0..rows {
        let srow = &raw[r * src_stride..(r + 1) * src_stride];
        let drow = &mut out[r * dst_stride..(r + 1) * dst_stride];
        let mut c = 0usize;
        for &(start, w) in blocks {
            if start + w > cols {
                bail!("col gather: block [{start}, +{w}) > cols={cols}");
            }
            drow[c * eb..(c + w) * eb].copy_from_slice(&srow[start * eb..(start + w) * eb]);
            c += w;
        }
    }
    Ok(out)
}

/// FP16 sharded linear whose per-rank slice is a head-order GATHER instead of a
/// contiguous slice. `axis == 0` gathers `block` rows per head (output features),
/// `axis == 1` gathers `block` columns per head (reduced features).
pub(crate) fn prepare_head_gathered_fp16(
    store: &RawSafetensorsStore,
    src_key: &str,
    canon: String,
    axis: usize,
    per_rank_heads: &[Vec<usize>],
    block: usize,
) -> Result<ShardedTensor> {
    let meta = store
        .meta(src_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_key}'"))?;
    if meta.shape.len() != 2 {
        bail!("expected 2D tensor for '{src_key}', got {:?}", meta.shape);
    }
    let (rows, cols) = (meta.shape[0], meta.shape[1]);
    let (dtype, raw) = read_tensor_fp16_if_fp8(store, src_key)?;
    let eb = dtype.elem_bytes();
    let tp = per_rank_heads.len();
    let mut per_rank = Vec::with_capacity(tp);
    let mut shapes = Vec::with_capacity(tp);
    for heads in per_rank_heads {
        let blocks: Vec<(usize, usize)> = heads.iter().map(|&h| (h * block, block)).collect();
        let gathered = if axis == 0 {
            row_blocks_gather_bytes(&raw, rows, cols, eb, &blocks)?
        } else {
            col_blocks_gather_bytes(&raw, rows, cols, eb, &blocks)?
        };
        let w = heads.len() * block;
        per_rank.push(bytes_to_fp16_raw(dtype, &gathered)?);
        shapes.push(if axis == 0 {
            vec![w as i64, cols as i64]
        } else {
            vec![rows as i64, w as i64]
        });
    }
    let uniform = shapes.windows(2).all(|p| p[0] == p[1]);
    Ok(ShardedTensor {
        canon,
        dtype: "fp16",
        layout: "row_major",
        global_scale: 1.0,
        shape: shapes[0].clone(),
        per_rank,
        per_shape: if uniform { Vec::new() } else { shapes },
    })
}

/// Writer-based variant of [`prepare_head_gathered_fp16`].
pub(crate) fn emit_head_gathered_fp16_w(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    src_key: &str,
    canon: &str,
    axis: usize,
    per_rank_heads: &[Vec<usize>],
    block: usize,
) -> Result<()> {
    write_sharded_tensor(
        writers,
        &prepare_head_gathered_fp16(
            store,
            src_key,
            canon.to_string(),
            axis,
            per_rank_heads,
            block,
        )?,
    )
}

pub(crate) fn emit_sharded_fp16_w(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    src_key: &str,
    canon: &str,
    axis: usize,
    widths: Option<&[usize]>,
) -> Result<()> {
    write_sharded_tensor(
        writers,
        &prepare_sharded_fp16(
            store,
            src_key,
            canon.to_string(),
            axis,
            writers.len(),
            packer_threads(),
            widths,
        )?,
    )
}

pub(crate) fn emit_kv_sharded_fp16(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    src_key: &str,
    canon: &str,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<()> {
    write_sharded_tensor(
        writers,
        &prepare_kv_sharded_fp16(
            store,
            src_key,
            canon.to_string(),
            num_kv_heads,
            head_dim,
            writers.len(),
            packer_threads(),
        )?,
    )
}

pub(crate) fn emit_fused_gate_up_fp16(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    gate_key: &str,
    up_key: &str,
    canon: &str,
) -> Result<()> {
    emit_fused_gate_up_fp16_w(writers, store, gate_key, up_key, canon, None)
}

/// Uneven-TP aware variant of [`emit_fused_gate_up_fp16`].
pub(crate) fn emit_fused_gate_up_fp16_w(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    gate_key: &str,
    up_key: &str,
    canon: &str,
    widths: Option<&[usize]>,
) -> Result<()> {
    write_sharded_tensor(
        writers,
        &prepare_fused_gate_up_fp16(
            store,
            gate_key,
            up_key,
            canon.to_string(),
            writers.len(),
            widths,
        )?,
    )
}
