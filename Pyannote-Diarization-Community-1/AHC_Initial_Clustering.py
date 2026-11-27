import argparse
import io
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import onnx
from onnx import TensorProto
import torch
import torch.nn.functional as F


METADATA_KEY = "pyannote.community1"
MODEL_ID = "pyannote/speaker-diarization-community-1"
AHC_SPLIT_MODEL_NAME = "ahc.onnx"
AHC_MODEL_NAME = "ahc_initial_clustering.onnx"
DEFAULT_OPSET = 20
DEFAULT_EMBEDDING_DIMENSION = 256
DEFAULT_AHC_THRESHOLD = 0.6
DEFAULT_DISTANCE_BLOCK_ROWS = 64

_SUPPORTED_COMPUTE_DTYPES = {
    "float32": torch.float32,
}


def _iter_all_graphs(graph: onnx.GraphProto):
    yield graph
    for node in graph.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                yield from _iter_all_graphs(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for child in attr.graphs:
                    yield from _iter_all_graphs(child)


def _register_ahc_onnx_ops() -> None:
    """Register reload-safe standard ai.onnx symbolics accepting native int32 indices."""
    if "idiv_i32" in dir(torch.ops.ahc_onnx):
        return

    @torch.library.custom_op("ahc_onnx::scatter1d", mutates_args=())
    def scatter1d(
        data: torch.Tensor, indices: torch.Tensor, updates: torch.Tensor
    ) -> torch.Tensor:
        return data.scatter(0, indices.to(torch.int64), updates)

    @scatter1d.register_fake
    def _(data, indices, updates):
        return torch.empty_like(data)

    @torch.library.custom_op("ahc_onnx::scatter2d_0", mutates_args=())
    def scatter2d_0(
        data: torch.Tensor, indices: torch.Tensor, updates: torch.Tensor
    ) -> torch.Tensor:
        return data.scatter(0, indices.to(torch.int64), updates)

    @scatter2d_0.register_fake
    def _(data, indices, updates):
        return torch.empty_like(data)

    @torch.library.custom_op("ahc_onnx::scatter2d_1", mutates_args=())
    def scatter2d_1(
        data: torch.Tensor, indices: torch.Tensor, updates: torch.Tensor
    ) -> torch.Tensor:
        return data.scatter(1, indices.to(torch.int64), updates)

    @scatter2d_1.register_fake
    def _(data, indices, updates):
        return torch.empty_like(data)

    @torch.library.custom_op("ahc_onnx::gather2d_1", mutates_args=())
    def gather2d_1(data: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        return data.gather(1, indices.to(torch.int64))

    @gather2d_1.register_fake
    def _(data, indices):
        return torch.empty_like(indices, dtype=data.dtype)

    @torch.library.custom_op("ahc_onnx::slice_axis0", mutates_args=())
    def slice_axis0(
        data: torch.Tensor,
        start_1d: torch.Tensor,
        end_1d: torch.Tensor,
        zero_1d: torch.Tensor,
    ) -> torch.Tensor:
        return data[int(start_1d[0]) : int(end_1d[0])].clone()

    @slice_axis0.register_fake
    def _(data, start_1d, end_1d, zero_1d):
        return data[:1].clone()

    @torch.library.custom_op("ahc_onnx::idiv_i32", mutates_args=())
    def idiv_i32(numer: torch.Tensor, denom: torch.Tensor) -> torch.Tensor:
        return torch.div(numer, denom, rounding_mode="trunc")

    @idiv_i32.register_fake
    def _(numer, denom):
        return torch.empty_like(numer)

    @torch.library.custom_op("ahc_onnx::range_i32", mutates_args=())
    def range_i32(
        start: torch.Tensor, limit: torch.Tensor, delta: torch.Tensor
    ) -> torch.Tensor:
        return torch.arange(
            int(start),
            int(limit),
            int(delta),
            dtype=torch.int32,
            device=start.device,
        )

    @range_i32.register_fake
    def _(start, limit, delta):
        return torch.empty((1,), dtype=torch.int32, device=start.device)

    torch.onnx.register_custom_op_symbolic(
        "ahc_onnx::scatter1d",
        lambda g, d, i, u: g.op("ScatterElements", d, i, u, axis_i=0).setType(
            d.type()
        ),
        11,
    )
    torch.onnx.register_custom_op_symbolic(
        "ahc_onnx::scatter2d_0",
        lambda g, d, i, u: g.op("ScatterElements", d, i, u, axis_i=0).setType(
            d.type()
        ),
        11,
    )
    torch.onnx.register_custom_op_symbolic(
        "ahc_onnx::scatter2d_1",
        lambda g, d, i, u: g.op("ScatterElements", d, i, u, axis_i=1).setType(
            d.type()
        ),
        11,
    )
    torch.onnx.register_custom_op_symbolic(
        "ahc_onnx::gather2d_1",
        lambda g, d, i: g.op("GatherElements", d, i, axis_i=1).setType(
            d.type().with_sizes([None, 1])
        ),
        11,
    )
    torch.onnx.register_custom_op_symbolic(
        "ahc_onnx::slice_axis0",
        lambda g, d, s, e, z: g.op("Slice", d, s, e, z).setType(
            d.type().with_sizes([None] * (d.type().dim() or 1))
        ),
        11,
    )
    torch.onnx.register_custom_op_symbolic(
        "ahc_onnx::idiv_i32",
        lambda g, a, b: g.op("Div", a, b).setType(a.type()),
        11,
    )
    torch.onnx.register_custom_op_symbolic(
        "ahc_onnx::range_i32",
        lambda g, s, l, d: g.op("Range", s, l, d).setType(
            s.type().with_sizes([None])
        ),
        11,
    )


_register_ahc_onnx_ops()


@torch.jit.script
def _hole_sift_up(
    values: torch.Tensor,
    key_by_index: torch.Tensor,
    index_by_key: torch.Tensor,
    idx_1d: torch.Tensor,
    new_val_1d: torch.Tensor,
    key_1d: torch.Tensor,
    zero_1d: torch.Tensor,
    one_1d: torch.Tensor,
    two_1d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    parent_1d = torch.ops.ahc_onnx.idiv_i32(
        torch.maximum(idx_1d - one_1d, zero_1d), two_1d
    )
    vp_1d = values.index_select(0, parent_1d)
    keep = bool(((idx_1d > zero_1d) & (vp_1d > new_val_1d))[0])
    while keep:
        pkey_1d = key_by_index.index_select(0, parent_1d)
        values = torch.ops.ahc_onnx.scatter1d(values, idx_1d, vp_1d)
        key_by_index = torch.ops.ahc_onnx.scatter1d(
            key_by_index, idx_1d, pkey_1d
        )
        index_by_key = torch.ops.ahc_onnx.scatter1d(
            index_by_key, pkey_1d, idx_1d
        )
        idx_1d = parent_1d
        parent_1d = torch.ops.ahc_onnx.idiv_i32(
            torch.maximum(idx_1d - one_1d, zero_1d), two_1d
        )
        vp_1d = values.index_select(0, parent_1d)
        keep = bool(((idx_1d > zero_1d) & (vp_1d > new_val_1d))[0])
    values = torch.ops.ahc_onnx.scatter1d(values, idx_1d, new_val_1d)
    key_by_index = torch.ops.ahc_onnx.scatter1d(key_by_index, idx_1d, key_1d)
    index_by_key = torch.ops.ahc_onnx.scatter1d(index_by_key, key_1d, idx_1d)
    return values, key_by_index, index_by_key


@torch.jit.script
def _hole_sift_down(
    values: torch.Tensor,
    key_by_index: torch.Tensor,
    index_by_key: torch.Tensor,
    heap_size_1d: torch.Tensor,
    idx_1d: torch.Tensor,
    val_1d: torch.Tensor,
    key_1d: torch.Tensor,
    one_1d: torch.Tensor,
    two_1d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    child_1d = idx_1d * two_1d + one_1d
    has_child = child_1d < heap_size_1d
    safe_l = torch.where(has_child, child_1d, idx_1d)
    right_1d = child_1d + one_1d
    has_r = right_1d < heap_size_1d
    safe_r = torch.where(has_r, right_1d, safe_l)
    vl = values.index_select(0, safe_l)
    vr = values.index_select(0, safe_r)
    best_c = torch.where(has_r & (vr < vl), safe_r, safe_l)
    vbest = values.index_select(0, best_c)
    keep = bool((has_child & (val_1d > vbest))[0])
    while keep:
        ckey = key_by_index.index_select(0, best_c)
        values = torch.ops.ahc_onnx.scatter1d(values, idx_1d, vbest)
        key_by_index = torch.ops.ahc_onnx.scatter1d(key_by_index, idx_1d, ckey)
        index_by_key = torch.ops.ahc_onnx.scatter1d(index_by_key, ckey, idx_1d)
        idx_1d = best_c
        child_1d = idx_1d * two_1d + one_1d
        has_child = child_1d < heap_size_1d
        safe_l = torch.where(has_child, child_1d, idx_1d)
        right_1d = child_1d + one_1d
        has_r = right_1d < heap_size_1d
        safe_r = torch.where(has_r, right_1d, safe_l)
        vl = values.index_select(0, safe_l)
        vr = values.index_select(0, safe_r)
        best_c = torch.where(has_r & (vr < vl), safe_r, safe_l)
        vbest = values.index_select(0, best_c)
        keep = bool((has_child & (val_1d > vbest))[0])
    values = torch.ops.ahc_onnx.scatter1d(values, idx_1d, val_1d)
    key_by_index = torch.ops.ahc_onnx.scatter1d(key_by_index, idx_1d, key_1d)
    index_by_key = torch.ops.ahc_onnx.scatter1d(index_by_key, key_1d, idx_1d)
    return values, key_by_index, index_by_key


@torch.jit.script
def _heap_change_value(
    values: torch.Tensor,
    key_by_index: torch.Tensor,
    index_by_key: torch.Tensor,
    heap_size_1d: torch.Tensor,
    key_1d: torch.Tensor,
    new_val_1d: torch.Tensor,
    zero_1d: torch.Tensor,
    one_1d: torch.Tensor,
    two_1d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx_1d = index_by_key.index_select(0, key_1d)
    old_val_1d = values.index_select(0, idx_1d)
    if bool((new_val_1d < old_val_1d)[0]):
        return _hole_sift_up(
            values,
            key_by_index,
            index_by_key,
            idx_1d,
            new_val_1d,
            key_1d,
            zero_1d,
            one_1d,
            two_1d,
        )
    return _hole_sift_down(
        values,
        key_by_index,
        index_by_key,
        heap_size_1d,
        idx_1d,
        new_val_1d,
        key_1d,
        one_1d,
        two_1d,
    )


@torch.jit.script
def _nearest_upper_row(
    dist_sq: torch.Tensor,
    size: torch.Tensor,
    row_1d: torch.Tensor,
    col_arange: torch.Tensor,
    zero_1d: torch.Tensor,
    neg_one_1d: torch.Tensor,
    inf_val: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    row_d = dist_sq[int(row_1d[0])]
    cand = torch.where((col_arange > row_1d) & (size > zero_1d), row_d, inf_val)
    best_idx_1d = torch.argmin(cand, dim=0, keepdim=True).to(torch.int32)
    best_d_1d = cand.index_select(0, best_idx_1d)
    best_idx_1d = torch.where(best_d_1d < inf_val, best_idx_1d, neg_one_1d)
    return best_idx_1d, best_d_1d


@torch.jit.script
def _cut_dendrogram_branchless(
    z_left: torch.Tensor,
    z_right: torch.Tensor,
    z_cut: torch.Tensor,
    n_i32: torch.Tensor,
    n_i64: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Branchless single-pass (2N-1)-trip pure int32/bool SciPy cluster_dist traversal.
    zero_1d = torch.tensor([0], dtype=torch.int32, device=z_left.device)
    one_1d = torch.tensor([1], dtype=torch.int32, device=z_left.device)
    two_1d = torch.tensor([2], dtype=torch.int32, device=z_left.device)
    one_i64 = torch.tensor(1, dtype=torch.int64, device=z_left.device)

    n_1d = n_i32.unsqueeze(0)
    n_plus_1_i64 = n_i64 + one_i64
    labels = torch.zeros((int(n_i64),), dtype=torch.int32, device=z_left.device)
    stk_node = torch.zeros(
        (int(n_plus_1_i64),), dtype=torch.int32, device=z_left.device
    )
    stk_lbl = torch.full(
        (int(n_plus_1_i64),), -1, dtype=torch.int32, device=z_left.device
    )
    two_n_1d = two_1d * n_1d
    stk_node = torch.ops.ahc_onnx.scatter1d(
        stk_node, zero_1d, two_n_1d - two_1d
    )

    sp_1d = one_1d
    count_1d = zero_1d
    trips_1d = two_n_1d - one_1d
    t_step_1d = zero_1d
    keep_t = bool((t_step_1d < trips_1d)[0])
    while keep_t:
        top_1d = sp_1d - one_1d
        curr_1d = stk_node.index_select(0, top_1d)
        lbl_1d = stk_lbl.index_select(0, top_1d)
        is_leaf_1d = curr_1d < n_1d
        r_safe_1d = torch.maximum(curr_1d - n_1d, zero_1d)
        unassigned_1d = lbl_1d < zero_1d
        need_inc_1d = unassigned_1d & (
            is_leaf_1d | z_cut.index_select(0, r_safe_1d)
        )
        eff_lbl_1d = torch.where(need_inc_1d, count_1d, lbl_1d)
        count_1d = count_1d + need_inc_1d.to(torch.int32)

        leaf_idx_1d = torch.where(is_leaf_1d, curr_1d, zero_1d)
        old_lbl_1d = labels.index_select(0, leaf_idx_1d)
        labels = torch.ops.ahc_onnx.scatter1d(
            labels,
            leaf_idx_1d,
            torch.where(is_leaf_1d, eff_lbl_1d, old_lbl_1d),
        )

        lc_1d = z_left.index_select(0, r_safe_1d)
        rc_1d = z_right.index_select(0, r_safe_1d)
        sw_1d = (lc_1d < n_1d) & (rc_1d >= n_1d)
        first_1d = torch.where(sw_1d, rc_1d, lc_1d)
        second_1d = torch.where(sw_1d, lc_1d, rc_1d)
        pair_idx = torch.cat([top_1d, sp_1d], dim=0)
        stk_node = torch.ops.ahc_onnx.scatter1d(
            stk_node, pair_idx, torch.cat([second_1d, first_1d], dim=0)
        )
        stk_lbl = torch.ops.ahc_onnx.scatter1d(
            stk_lbl, pair_idx, torch.cat([eff_lbl_1d, eff_lbl_1d], dim=0)
        )
        sp_1d = torch.where(is_leaf_1d, top_1d, sp_1d + one_1d)

        t_step_1d = t_step_1d + one_1d
        keep_t = bool((t_step_1d < trips_1d)[0])

    return labels, count_1d[0]


@torch.jit.script
def _linkage_fast_flat_sq(
    dist_sq: torch.Tensor,
    neighbor: torch.Tensor,
    min_dist: torch.Tensor,
    n_i32: torch.Tensor,
    n_i64: torch.Tensor,
    col_arange: torch.Tensor,
    m_arange: torch.Tensor,
    t_val: torch.Tensor,
    inf_val: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Subgraph-free vectorized fast path in squared Euclidean distances with FP16-safe convex weights.
    zero = torch.tensor(0, dtype=torch.int32, device=dist_sq.device)
    one = torch.tensor(1, dtype=torch.int32, device=dist_sq.device)
    zero_1d = torch.tensor([0], dtype=torch.int32, device=dist_sq.device)
    one_1d = torch.tensor([1], dtype=torch.int32, device=dist_sq.device)
    one_i64 = torch.tensor(1, dtype=torch.int64, device=dist_sq.device)
    one_f = torch.tensor(1.0, dtype=dist_sq.dtype, device=dist_sq.device)

    n_1d = n_i32.unsqueeze(0)
    m_i32 = n_i32 - one
    m_1d = m_i32.unsqueeze(0)
    m_i64 = n_i64 - one_i64

    size = torch.ones((int(n_i64),), dtype=torch.int32, device=dist_sq.device)
    zero_row = torch.zeros(
        (1, int(n_i64)), dtype=torch.int32, device=dist_sq.device
    )
    zero_col = torch.zeros(
        (int(n_i64), 1), dtype=torch.int32, device=dist_sq.device
    )
    cluster_id = torch.ops.ahc_onnx.range_i32(zero, n_i32, one)
    slot_ok = torch.ones((int(n_i64),), dtype=torch.bool, device=dist_sq.device)
    z_left = torch.zeros((int(m_i64),), dtype=torch.int32, device=dist_sq.device)
    z_right = torch.zeros(
        (int(m_i64),), dtype=torch.int32, device=dist_sq.device
    )
    z_cut = torch.zeros((int(m_i64),), dtype=torch.bool, device=dist_sq.device)

    tie_detected = torch.tensor(False, dtype=torch.bool, device=dist_sq.device)
    k_1d = zero_1d
    keep_k = bool((k_1d < m_1d)[0])
    while keep_k:
        a_1d = torch.argmin(min_dist, dim=0, keepdim=True).to(torch.int32)
        s_ab_1d = min_dist.index_select(0, a_1d)
        min_ties = torch.sum((min_dist == s_ab_1d).to(torch.int32)) > one
        tie_detected = tie_detected | min_ties

        b_1d = neighbor.index_select(0, a_1d)
        a_0d = a_1d[0]
        b_0d = b_1d[0]

        id_a_1d = cluster_id.index_select(0, a_1d)
        id_b_1d = cluster_id.index_select(0, b_1d)
        z_left = torch.ops.ahc_onnx.scatter1d(
            z_left, k_1d, torch.minimum(id_a_1d, id_b_1d)
        )
        z_right = torch.ops.ahc_onnx.scatter1d(
            z_right, k_1d, torch.maximum(id_a_1d, id_b_1d)
        )

        cut_1d = (
            slot_ok.index_select(0, a_1d)
            & slot_ok.index_select(0, b_1d)
            & (torch.sqrt(s_ab_1d) <= t_val)
        )
        z_cut = torch.ops.ahc_onnx.scatter1d(z_cut, k_1d, cut_1d)
        slot_ok = torch.ops.ahc_onnx.scatter1d(slot_ok, b_1d, cut_1d)

        n_a_1d = size.index_select(0, a_1d)
        n_b_1d = size.index_select(0, b_1d)
        n_ab_1d = n_a_1d + n_b_1d
        size = torch.ops.ahc_onnx.scatter1d(
            size,
            torch.cat([a_1d, b_1d], dim=0),
            torch.cat([zero_1d, n_ab_1d], dim=0),
        )
        cluster_id = torch.ops.ahc_onnx.scatter1d(
            cluster_id, b_1d, n_1d + k_1d
        )

        f_a = n_a_1d.to(dtype=dist_sq.dtype)
        f_b = n_b_1d.to(dtype=dist_sq.dtype)
        inv_ab = one_f / (f_a + f_b)
        w_a = f_a * inv_ab
        w_b = f_b * inv_ab
        corr = (w_a * w_b) * s_ab_1d

        s_wa = dist_sq[int(a_0d)]
        s_wb = dist_sq[int(b_0d)]
        new_s = F.relu(s_wa * w_a + s_wb * w_b - corr)
        active_w = (size > zero) & (col_arange != b_0d)
        new_s_masked = torch.where(active_w, new_s, inf_val)

        dist_sq = torch.ops.ahc_onnx.scatter2d_0(
            dist_sq, b_0d + zero_row, new_s_masked.unsqueeze(0)
        )
        dist_sq = torch.ops.ahc_onnx.scatter2d_1(
            dist_sq, b_0d + zero_col, new_s_masked.unsqueeze(1)
        )

        old_md = torch.ops.ahc_onnx.scatter1d(min_dist, a_1d, inf_val)
        old_nb = neighbor
        size_m = torch.ops.ahc_onnx.slice_axis0(size, zero_1d, m_1d, zero_1d)
        active_m = size_m > zero
        dist_vb = torch.ops.ahc_onnx.slice_axis0(
            new_s_masked, zero_1d, m_1d, zero_1d
        )

        closer = active_m & (m_arange < b_0d) & (
            (dist_vb < old_md) | ((dist_vb == old_md) & (b_0d < old_nb))
        )
        neighbor = torch.where(closer, b_0d, old_nb)
        min_dist = torch.where(closer, dist_vb, old_md)

        stay_b = active_m & (old_nb == b_0d) & (dist_vb <= old_md)
        min_dist = torch.where(stay_b, dist_vb, min_dist)
        stale_mask = active_m & (
            (m_arange == b_0d)
            | ((old_nb == a_0d) & (~closer))
            | ((old_nb == b_0d) & (dist_vb > old_md))
        )

        stale_rows = torch.nonzero(stale_mask).to(torch.int32).squeeze(1)
        num_stale_1d = torch._shape_as_tensor(stale_rows).to(torch.int32)
        padded_rows = torch.cat([stale_rows, zero_1d], dim=0)
        sub_rows = dist_sq.index_select(0, padded_rows)
        valid_upper = (col_arange.unsqueeze(0) > padded_rows.unsqueeze(1)) & (
            size.unsqueeze(0) > zero
        )
        sub_cand = torch.where(valid_upper, sub_rows, inf_val)
        new_nb_pad = torch.argmin(sub_cand, dim=1).to(torch.int32)
        new_md_pad = torch.ops.ahc_onnx.gather2d_1(
            sub_cand, new_nb_pad.unsqueeze(1)
        ).squeeze(1)
        new_nb = torch.ops.ahc_onnx.slice_axis0(
            new_nb_pad, zero_1d, num_stale_1d, zero_1d
        )
        new_md = torch.ops.ahc_onnx.slice_axis0(
            new_md_pad, zero_1d, num_stale_1d, zero_1d
        )
        neighbor = torch.ops.ahc_onnx.scatter1d(neighbor, stale_rows, new_nb)
        min_dist = torch.ops.ahc_onnx.scatter1d(min_dist, stale_rows, new_md)

        k_1d = k_1d + one_1d
        keep_k = bool((k_1d < m_1d)[0] & (~tie_detected))

    return z_left, z_right, z_cut, tie_detected


@torch.jit.script
def _linkage_heap_sq(
    dist_sq: torch.Tensor,
    neighbor: torch.Tensor,
    min_dist: torch.Tensor,
    n_i32: torch.Tensor,
    n_i64: torch.Tensor,
    col_arange: torch.Tensor,
    m_arange: torch.Tensor,
    t_val: torch.Tensor,
    inf_val: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Exact SciPy binary-heap tie ordering using hole-sifting + batch closer fast-skip.
    zero = torch.tensor(0, dtype=torch.int32, device=dist_sq.device)
    one = torch.tensor(1, dtype=torch.int32, device=dist_sq.device)
    zero_1d = torch.tensor([0], dtype=torch.int32, device=dist_sq.device)
    one_1d = torch.tensor([1], dtype=torch.int32, device=dist_sq.device)
    two_1d = torch.tensor([2], dtype=torch.int32, device=dist_sq.device)
    neg_one_1d = torch.tensor([-1], dtype=torch.int32, device=dist_sq.device)
    one_i64 = torch.tensor(1, dtype=torch.int64, device=dist_sq.device)
    one_f = torch.tensor(1.0, dtype=dist_sq.dtype, device=dist_sq.device)

    n_1d = n_i32.unsqueeze(0)
    m_i32 = n_i32 - one
    m_1d = m_i32.unsqueeze(0)
    m_i64 = n_i64 - one_i64

    heap_values = min_dist.clone()
    heap_size_1d = m_1d
    key_by_index = torch.ops.ahc_onnx.range_i32(zero, m_i32, one)
    index_by_key = torch.ops.ahc_onnx.range_i32(zero, m_i32, one)

    half_m_1d = torch.ops.ahc_onnx.idiv_i32(m_1d, two_1d)
    init_idx_1d = half_m_1d - one_1d
    keep_h = bool((init_idx_1d >= zero_1d)[0])
    while keep_h:
        heap_values, key_by_index, index_by_key = _hole_sift_down(
            heap_values,
            key_by_index,
            index_by_key,
            heap_size_1d,
            init_idx_1d,
            heap_values.index_select(0, init_idx_1d),
            key_by_index.index_select(0, init_idx_1d),
            one_1d,
            two_1d,
        )
        init_idx_1d = init_idx_1d - one_1d
        keep_h = bool((init_idx_1d >= zero_1d)[0])

    size = torch.ones((int(n_i64),), dtype=torch.int32, device=dist_sq.device)
    zero_row = torch.zeros(
        (1, int(n_i64)), dtype=torch.int32, device=dist_sq.device
    )
    zero_col = torch.zeros(
        (int(n_i64), 1), dtype=torch.int32, device=dist_sq.device
    )
    cluster_id = torch.ops.ahc_onnx.range_i32(zero, n_i32, one)
    slot_ok = torch.ones((int(n_i64),), dtype=torch.bool, device=dist_sq.device)
    z_left = torch.zeros((int(m_i64),), dtype=torch.int32, device=dist_sq.device)
    z_right = torch.zeros(
        (int(m_i64),), dtype=torch.int32, device=dist_sq.device
    )
    z_cut = torch.zeros((int(m_i64),), dtype=torch.bool, device=dist_sq.device)

    k_1d = zero_1d
    keep_k = bool((k_1d < m_1d)[0])
    while keep_k:
        a_1d = key_by_index.index_select(0, zero_1d)
        s_ab_1d = heap_values.index_select(0, zero_1d)
        b_1d = neighbor.index_select(0, a_1d)
        row_a = dist_sq[int(a_1d[0])]
        cur_sab_1d = row_a.index_select(0, b_1d)
        b_active = size.index_select(0, b_1d) > zero_1d

        max_retries_1d = n_1d - k_1d
        retry_1d = zero_1d
        need_retry = bool((~(b_active & (s_ab_1d == cur_sab_1d)))[0])
        while need_retry:
            b_1d, s_ab_1d = _nearest_upper_row(
                dist_sq, size, a_1d, col_arange, zero_1d, neg_one_1d, inf_val
            )
            neighbor = torch.ops.ahc_onnx.scatter1d(neighbor, a_1d, b_1d)
            min_dist = torch.ops.ahc_onnx.scatter1d(min_dist, a_1d, s_ab_1d)
            heap_values, key_by_index, index_by_key = _heap_change_value(
                heap_values,
                key_by_index,
                index_by_key,
                heap_size_1d,
                a_1d,
                s_ab_1d,
                zero_1d,
                one_1d,
                two_1d,
            )
            retry_1d = retry_1d + one_1d
            a_1d = key_by_index.index_select(0, zero_1d)
            s_ab_1d = heap_values.index_select(0, zero_1d)
            b_1d = neighbor.index_select(0, a_1d)
            row_a = dist_sq[int(a_1d[0])]
            cur_sab_1d = row_a.index_select(0, b_1d)
            b_active = size.index_select(0, b_1d) > zero_1d
            need_retry = bool(
                (
                    (~(b_active & (s_ab_1d == cur_sab_1d)))
                    & (retry_1d < max_retries_1d)
                )[0]
            )

        last_pos_1d = heap_size_1d - one_1d
        heap_size_1d = last_pos_1d
        safe_last_1d = torch.maximum(last_pos_1d, zero_1d)
        heap_values, key_by_index, index_by_key = _hole_sift_down(
            heap_values,
            key_by_index,
            index_by_key,
            heap_size_1d,
            zero_1d,
            heap_values.index_select(0, safe_last_1d),
            key_by_index.index_select(0, safe_last_1d),
            one_1d,
            two_1d,
        )

        a_0d = a_1d[0]
        b_0d = b_1d[0]
        id_a_1d = cluster_id.index_select(0, a_1d)
        id_b_1d = cluster_id.index_select(0, b_1d)
        z_left = torch.ops.ahc_onnx.scatter1d(
            z_left, k_1d, torch.minimum(id_a_1d, id_b_1d)
        )
        z_right = torch.ops.ahc_onnx.scatter1d(
            z_right, k_1d, torch.maximum(id_a_1d, id_b_1d)
        )

        cut_1d = (
            slot_ok.index_select(0, a_1d)
            & slot_ok.index_select(0, b_1d)
            & (torch.sqrt(s_ab_1d) <= t_val)
        )
        z_cut = torch.ops.ahc_onnx.scatter1d(z_cut, k_1d, cut_1d)
        slot_ok = torch.ops.ahc_onnx.scatter1d(slot_ok, b_1d, cut_1d)

        n_a_1d = size.index_select(0, a_1d)
        n_b_1d = size.index_select(0, b_1d)
        n_ab_1d = n_a_1d + n_b_1d
        size = torch.ops.ahc_onnx.scatter1d(
            size,
            torch.cat([a_1d, b_1d], dim=0),
            torch.cat([zero_1d, n_ab_1d], dim=0),
        )
        cluster_id = torch.ops.ahc_onnx.scatter1d(
            cluster_id, b_1d, n_1d + k_1d
        )

        f_a = n_a_1d.to(dtype=dist_sq.dtype)
        f_b = n_b_1d.to(dtype=dist_sq.dtype)
        inv_ab = one_f / (f_a + f_b)
        w_a = f_a * inv_ab
        w_b = f_b * inv_ab
        corr = (w_a * w_b) * s_ab_1d

        s_wa = dist_sq[int(a_0d)]
        s_wb = dist_sq[int(b_0d)]
        new_s = F.relu(s_wa * w_a + s_wb * w_b - corr)
        active_w = (size > zero) & (col_arange != b_0d)
        new_s_masked = torch.where(active_w, new_s, inf_val)

        dist_sq = torch.ops.ahc_onnx.scatter2d_0(
            dist_sq, b_0d + zero_row, new_s_masked.unsqueeze(0)
        )
        dist_sq = torch.ops.ahc_onnx.scatter2d_1(
            dist_sq, b_0d + zero_col, new_s_masked.unsqueeze(1)
        )

        size_m = torch.ops.ahc_onnx.slice_axis0(size, zero_1d, m_1d, zero_1d)
        active_m = size_m > zero
        redir_mask = (m_arange < a_0d) & active_m & (neighbor == a_0d)
        neighbor = torch.where(redir_mask, b_0d, neighbor)

        dist_vb = torch.ops.ahc_onnx.slice_axis0(
            new_s_masked, zero_1d, m_1d, zero_1d
        )
        closer_mask = (m_arange < b_0d) & active_m & (dist_vb < min_dist)
        neighbor = torch.where(closer_mask, b_0d, neighbor)
        min_dist = torch.where(closer_mask, dist_vb, min_dist)
        closer_indices = torch.nonzero(closer_mask).to(torch.int32).squeeze(1)
        num_closer_1d = torch._shape_as_tensor(closer_indices).to(torch.int32)

        if bool((num_closer_1d > zero_1d)[0]):
            c_hidx = index_by_key.index_select(0, closer_indices)
            c_vals = dist_vb.index_select(0, closer_indices)
            c_parents = torch.ops.ahc_onnx.idiv_i32(
                torch.maximum(c_hidx - one_1d, zero_1d), two_1d
            )
            sift_cand = (c_hidx > zero_1d) & (
                heap_values.index_select(0, c_parents) > c_vals
            )
            if bool(torch.any(sift_cand)):
                first_sift_1d = torch.nonzero(sift_cand).to(torch.int32)[0]
                if bool((first_sift_1d > zero_1d)[0]):
                    pre_hidx = torch.ops.ahc_onnx.slice_axis0(
                        c_hidx, zero_1d, first_sift_1d, zero_1d
                    )
                    pre_vals = torch.ops.ahc_onnx.slice_axis0(
                        c_vals, zero_1d, first_sift_1d, zero_1d
                    )
                    heap_values = torch.ops.ahc_onnx.scatter1d(
                        heap_values, pre_hidx, pre_vals
                    )

                c_idx_1d = first_sift_1d
                keep_c = True
                while keep_c:
                    v_key_1d = closer_indices.index_select(0, c_idx_1d)
                    v_val_1d = c_vals.index_select(0, c_idx_1d)
                    v_hidx_1d = index_by_key.index_select(0, v_key_1d)
                    heap_values, key_by_index, index_by_key = _hole_sift_up(
                        heap_values,
                        key_by_index,
                        index_by_key,
                        v_hidx_1d,
                        v_val_1d,
                        v_key_1d,
                        zero_1d,
                        one_1d,
                        two_1d,
                    )
                    c_idx_1d = c_idx_1d + one_1d
                    keep_c = bool((c_idx_1d < num_closer_1d)[0])
            else:
                heap_values = torch.ops.ahc_onnx.scatter1d(
                    heap_values, c_hidx, c_vals
                )

        if bool((b_1d < m_1d)[0]):
            nb_idx_1d, nb_val_1d = _nearest_upper_row(
                dist_sq, size, b_1d, col_arange, zero_1d, neg_one_1d, inf_val
            )
            if bool((nb_idx_1d >= zero_1d)[0]):
                neighbor = torch.ops.ahc_onnx.scatter1d(
                    neighbor, b_1d, nb_idx_1d
                )
                min_dist = torch.ops.ahc_onnx.scatter1d(
                    min_dist, b_1d, nb_val_1d
                )
                heap_values, key_by_index, index_by_key = _heap_change_value(
                    heap_values,
                    key_by_index,
                    index_by_key,
                    heap_size_1d,
                    b_1d,
                    nb_val_1d,
                    zero_1d,
                    one_1d,
                    two_1d,
                )

        k_1d = k_1d + one_1d
        keep_k = bool((k_1d < m_1d)[0])

    return z_left, z_right, z_cut


@torch.jit.script
def _compute_pairwise_sq(
    x: torch.Tensor, n_i32: torch.Tensor, n_i64: torch.Tensor, block_rows: int
) -> torch.Tensor:
    blk = torch.tensor(block_rows, dtype=torch.int32, device=x.device)
    if bool(n_i32 <= blk):
        diff = x.unsqueeze(1) - x.unsqueeze(0)
        return torch.sum(diff * diff, dim=2)

    zero = torch.tensor(0, dtype=torch.int32, device=x.device)
    one = torch.tensor(1, dtype=torch.int32, device=x.device)
    zero_1d = torch.tensor([0], dtype=torch.int32, device=x.device)
    dist_sq = torch.zeros(
        (int(n_i64), int(n_i64)), dtype=x.dtype, device=x.device
    )
    zero_row = torch.zeros(
        (1, int(n_i64)), dtype=torch.int32, device=x.device
    )
    b_start = zero
    keep_blk = bool(b_start < n_i32)
    while keep_blk:
        b_end = torch.minimum(b_start + blk, n_i32)
        x_blk = torch.ops.ahc_onnx.slice_axis0(
            x, b_start.unsqueeze(0), b_end.unsqueeze(0), zero_1d
        )
        diff = x_blk.unsqueeze(1) - x.unsqueeze(0)
        s_blk = torch.sum(diff * diff, dim=2)
        blk_idx = torch.ops.ahc_onnx.range_i32(b_start, b_end, one)
        row_idx_2d = blk_idx.unsqueeze(1) + zero_row
        dist_sq = torch.ops.ahc_onnx.scatter2d_0(dist_sq, row_idx_2d, s_blk)
        b_start = b_end
        keep_blk = bool(b_start < n_i32)
    return dist_sq


def _build_scripted_ahc_core(compute_dtype: torch.dtype):
    if compute_dtype != torch.float32:
        raise ValueError(
            f"Unsupported compute_dtype={compute_dtype!r}; only torch.float32 is permitted."
        )

    class _ScriptableAHCCore(torch.nn.Module):
        def __init__(self, distance_block_rows: int):
            super().__init__()
            self.distance_block_rows = int(distance_block_rows)
            self.register_buffer(
                "inf_val", torch.tensor([float("inf")], dtype=torch.float32)
            )

        def forward(
            self,
            normalized_train_embeddings: torch.Tensor,
            threshold: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            zero = torch.tensor(
                0, dtype=torch.int32, device=normalized_train_embeddings.device
            )
            one = torch.tensor(
                1, dtype=torch.int32, device=normalized_train_embeddings.device
            )
            two = torch.tensor(
                2, dtype=torch.int32, device=normalized_train_embeddings.device
            )
            zero_1d = torch.tensor(
                [0],
                dtype=torch.int32,
                device=normalized_train_embeddings.device,
            )

            n_i64 = torch._shape_as_tensor(normalized_train_embeddings)[0]
            n_i32 = n_i64.to(torch.int32)
            t_val = threshold[int(zero)]
            valid = (
                (n_i32 >= two)
                & torch.all(
                    torch.abs(normalized_train_embeddings) < self.inf_val
                )
                & (t_val == t_val)
            )
            if bool(valid):
                dist_sq = _compute_pairwise_sq(
                    normalized_train_embeddings,
                    n_i32,
                    n_i64,
                    self.distance_block_rows,
                )
                if bool(torch.all(dist_sq < self.inf_val)):
                    col_arange = torch.ops.ahc_onnx.range_i32(
                        zero, n_i32, one
                    )
                    dist_sq = torch.where(
                        col_arange.unsqueeze(1) == col_arange.unsqueeze(0),
                        self.inf_val,
                        dist_sq,
                    )

                    m_i32 = n_i32 - one
                    m_arange = torch.ops.ahc_onnx.range_i32(zero, m_i32, one)
                    dist_m = torch.ops.ahc_onnx.slice_axis0(
                        dist_sq, zero_1d, m_i32.unsqueeze(0), zero_1d
                    )
                    upper_cand = torch.where(
                        col_arange.unsqueeze(0) > m_arange.unsqueeze(1),
                        dist_m,
                        self.inf_val,
                    )
                    neighbor = torch.argmin(upper_cand, dim=1).to(torch.int32)
                    min_dist = torch.ops.ahc_onnx.gather2d_1(
                        upper_cand, neighbor.unsqueeze(1)
                    ).squeeze(1)

                    z_left, z_right, z_cut, tie_detected = (
                        _linkage_fast_flat_sq(
                            dist_sq,
                            neighbor,
                            min_dist,
                            n_i32,
                            n_i64,
                            col_arange,
                            m_arange,
                            t_val,
                            self.inf_val,
                        )
                    )
                    if bool(tie_detected):
                        z_left, z_right, z_cut = _linkage_heap_sq(
                            dist_sq,
                            neighbor,
                            min_dist,
                            n_i32,
                            n_i64,
                            col_arange,
                            m_arange,
                            t_val,
                            self.inf_val,
                        )

                    initial_clusters, num_clusters = (
                        _cut_dendrogram_branchless(
                            z_left, z_right, z_cut, n_i32, n_i64
                        )
                    )
                else:
                    initial_clusters = torch.ops.ahc_onnx.range_i32(
                        zero, n_i32, one
                    )
                    num_clusters = n_i32
            else:
                initial_clusters = torch.ops.ahc_onnx.range_i32(
                    zero, n_i32, one
                )
                num_clusters = n_i32

            initial_cluster_ids = torch.ops.ahc_onnx.range_i32(
                zero, num_clusters, one
            )
            return initial_clusters, initial_cluster_ids

    return _ScriptableAHCCore


class AHCInitialClusteringONNX(torch.nn.Module):
    """ONNX-exportable SciPy-equivalent centroid-linkage AHC + distance fcluster."""

    def __init__(
        self,
        embedding_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
        default_threshold: float = DEFAULT_AHC_THRESHOLD,
        compute_dtype: str = "float32",
        distance_block_rows: int = DEFAULT_DISTANCE_BLOCK_ROWS,
    ):
        super().__init__()
        if isinstance(embedding_dimension, bool) or embedding_dimension < 1:
            raise ValueError("embedding_dimension must be a positive integer.")
        if not math.isfinite(default_threshold) or default_threshold <= 0.0:
            raise ValueError("default_threshold must be finite and positive.")
        if compute_dtype not in _SUPPORTED_COMPUTE_DTYPES:
            raise ValueError(
                f"Unsupported compute_dtype={compute_dtype!r}; "
                f"expected one of {tuple(_SUPPORTED_COMPUTE_DTYPES)}."
            )
        if isinstance(distance_block_rows, bool) or distance_block_rows < 1:
            raise ValueError("distance_block_rows must be a positive integer.")

        self.embedding_dimension = int(embedding_dimension)
        self.default_threshold = float(default_threshold)
        self.compute_dtype_name = compute_dtype
        self.compute_dtype = _SUPPORTED_COMPUTE_DTYPES[compute_dtype]
        self.distance_block_rows = int(distance_block_rows)
        self.register_buffer(
            "default_threshold_tensor",
            torch.tensor([self.default_threshold], dtype=torch.float32),
        )
        core_cls = _build_scripted_ahc_core(self.compute_dtype)
        self.core = core_cls(self.distance_block_rows)

    def scripted_core(self) -> torch.jit.ScriptModule:
        return torch.jit.script(self.core.eval())

    def forward(
        self,
        normalized_train_embeddings: torch.Tensor,
        threshold: torch.Tensor | float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if threshold is None:
            threshold_tensor = self.default_threshold_tensor.to(
                device=normalized_train_embeddings.device
            )
        elif not isinstance(threshold, torch.Tensor):
            threshold_tensor = torch.tensor(
                [float(threshold)],
                dtype=torch.float32,
                device=normalized_train_embeddings.device,
            )
        else:
            threshold_tensor = threshold.to(
                dtype=torch.float32, device=normalized_train_embeddings.device
            )
        return self.core(
            normalized_train_embeddings.to(dtype=torch.float32),
            threshold_tensor,
        )


def _replace_names_in_subgraph(
    graph: onnx.GraphProto, mapping: dict[str, str]
) -> None:
    if not mapping:
        return
    shadow = {v.name for v in graph.input} | {v.name for v in graph.initializer}
    active = {k: v for k, v in mapping.items() if k not in shadow}
    if not active:
        return
    for node in graph.node:
        for idx, name in enumerate(node.input):
            if name in active:
                node.input[idx] = active[name]
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                _replace_names_in_subgraph(attr.g, active)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for child in attr.graphs:
                    _replace_names_in_subgraph(child, active)
    for out in graph.output:
        if out.name in active:
            out.name = active[out.name]


def _fold_redundant_casts(
    graph: onnx.GraphProto,
    outer_types: dict[str, int],
    outer_origins: dict[str, tuple[str, int]],
) -> int:
    types = dict(outer_types)
    origins = dict(outer_origins)
    for value in (
        list(graph.input) + list(graph.value_info) + list(graph.output)
    ):
        if (
            value.type.HasField("tensor_type")
            and value.type.tensor_type.elem_type
        ):
            types[value.name] = value.type.tensor_type.elem_type
    for init in graph.initializer:
        types[init.name] = init.data_type
    for node in graph.node:
        if node.op_type == "Constant" and len(node.output) == 1:
            for attr in node.attribute:
                if attr.name == "value" and attr.HasField("t"):
                    types[node.output[0]] = attr.t.data_type

    public_outputs = {out.name for out in graph.output}
    remap: dict[str, str] = {}

    def resolve(name: str) -> str:
        while name in remap:
            name = remap[name]
        return name

    kept_nodes = []
    removed = 0
    for node in graph.node:
        for idx, inp in enumerate(node.input):
            if inp:
                node.input[idx] = resolve(inp)
        if (
            node.op_type == "Cast"
            and len(node.input) == 1
            and len(node.output) == 1
            and node.output[0] not in public_outputs
        ):
            to_dt = next(
                (attr.i for attr in node.attribute if attr.name == "to"), 0
            )
            src_name = node.input[0]
            src_dt = types.get(src_name, 0)
            if to_dt and src_dt == to_dt:
                remap[node.output[0]] = src_name
                removed += 1
                continue
            orig_entry = origins.get(src_name)
            if (
                to_dt
                and orig_entry is not None
                and orig_entry[1] == to_dt
                and ({src_dt, to_dt} <= {TensorProto.INT32, TensorProto.INT64})
            ):
                remap[node.output[0]] = resolve(orig_entry[0])
                removed += 1
                continue
            if to_dt:
                types[node.output[0]] = to_dt
                if src_dt:
                    origins[node.output[0]] = (
                        orig_entry if orig_entry is not None else (src_name, src_dt)
                    )
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                if remap:
                    resolved_map = {k: resolve(v) for k, v in remap.items()}
                    _replace_names_in_subgraph(attr.g, resolved_map)
                removed += _fold_redundant_casts(attr.g, types, origins)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for child in attr.graphs:
                    if remap:
                        resolved_map = {k: resolve(v) for k, v in remap.items()}
                        _replace_names_in_subgraph(child, resolved_map)
                    removed += _fold_redundant_casts(child, types, origins)
        kept_nodes.append(node)

    del graph.node[:]
    graph.node.extend(kept_nodes)
    for out in graph.output:
        if out.name in remap:
            out.name = resolve(out.name)
    return removed


def _localize_subgraph_constants(model: onnx.ModelProto) -> None:
    """Keep top-level initializers used by top-level nodes and localize subgraph-only constants."""
    top_used = {
        inp
        for node in model.graph.node
        if node.op_type != "Constant"
        for inp in node.input
        if inp
    }
    top_used.update(out.name for out in model.graph.output if out.name)

    sub_only_tensors: dict[str, TensorProto] = {}
    kept_top_nodes = []
    for node in model.graph.node:
        if node.op_type == "Constant" and len(node.output) == 1:
            out_name = node.output[0]
            val_attrs = [
                attr
                for attr in node.attribute
                if attr.name == "value" and attr.HasField("t")
            ]
            if len(val_attrs) == 1:
                tensor = TensorProto()
                tensor.CopyFrom(val_attrs[0].t)
                tensor.name = out_name
                if (
                    out_name in top_used
                    and tensor.data_type == TensorProto.FLOAT
                ):
                    model.graph.initializer.append(tensor)
                    continue
                if out_name not in top_used:
                    sub_only_tensors[out_name] = tensor
                    continue
        kept_top_nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(kept_top_nodes)

    kept_inits = []
    for init in model.graph.initializer:
        if init.name in top_used:
            kept_inits.append(init)
        else:
            tensor = TensorProto()
            tensor.CopyFrom(init)
            sub_only_tensors[init.name] = tensor
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_inits)

    if not sub_only_tensors:
        return

    counter = 0
    for graph_idx, graph in enumerate(_iter_all_graphs(model.graph)):
        if graph_idx == 0:
            continue
        local_defs = (
            {init.name for init in graph.initializer}
            | {inp.name for inp in graph.input}
            | {out for node in graph.node for out in node.output}
        )
        direct_refs = sorted(
            (
                {inp for node in graph.node for inp in node.input}
                | {out.name for out in graph.output}
            )
            & sub_only_tensors.keys()
            - local_defs
        )
        if not direct_refs:
            continue
        prepended = []
        remap: dict[str, str] = {}
        for old_name in direct_refs:
            counter += 1
            new_name = f"ahc_local_const_{counter}"
            remap[old_name] = new_name
            tensor = TensorProto()
            tensor.CopyFrom(sub_only_tensors[old_name])
            tensor.name = new_name
            prepended.append(
                onnx.helper.make_node(
                    "Constant",
                    [],
                    [new_name],
                    name=f"Constant_ahc_local_{counter}",
                    value=tensor,
                )
            )
        for node in graph.node:
            for idx, inp in enumerate(node.input):
                if inp in remap:
                    node.input[idx] = remap[inp]
        for out in graph.output:
            if out.name in remap:
                out.name = remap[out.name]
        merged_nodes = prepended + list(graph.node)
        del graph.node[:]
        graph.node.extend(merged_nodes)


def deduplicate_subgraph_initializer_names(model: onnx.ModelProto) -> int:
    """Ensure globally unique initializer names across subgraphs for pure-FP16 converters."""
    seen = {init.name for init in model.graph.initializer}
    counter = 0
    renamed = 0
    for graph_idx, graph in enumerate(_iter_all_graphs(model.graph)):
        if graph_idx == 0:
            continue
        remap: dict[str, str] = {}
        for init in graph.initializer:
            if init.name in seen:
                counter += 1
                new_name = f"{init.name}_sg{counter}"
                while new_name in seen:
                    counter += 1
                    new_name = f"{init.name}_sg{counter}"
                remap[init.name] = new_name
                init.name = new_name
                renamed += 1
            seen.add(init.name)
        if remap:
            for node in graph.node:
                for idx, inp in enumerate(node.input):
                    if inp in remap:
                        node.input[idx] = remap[inp]
                for attr in node.attribute:
                    if attr.type == onnx.AttributeProto.GRAPH:
                        _replace_names_in_subgraph(attr.g, remap)
                    elif attr.type == onnx.AttributeProto.GRAPHS:
                        for child in attr.graphs:
                            _replace_names_in_subgraph(child, remap)
            for out in graph.output:
                if out.name in remap:
                    out.name = remap[out.name]
    return renamed


def _graph_statistics_from_model(model: onnx.ModelProto) -> dict[str, Any]:
    operators: Counter[str] = Counter()
    for graph in _iter_all_graphs(model.graph):
        operators.update(node.op_type for node in graph.node)
    return {
        "node_count": sum(operators.values()),
        "top_level_node_count": len(model.graph.node),
        "initializer_count": len(model.graph.initializer),
        "operator_histogram": dict(sorted(operators.items())),
    }


def graph_statistics(path: Path) -> dict[str, Any]:
    model = onnx.load(path, load_external_data=False)
    return _graph_statistics_from_model(model)


def _audit_ahc_model(
    model: onnx.ModelProto, label: str, embedding_dimension: int
) -> None:
    onnx.checker.check_model(model)
    inferred = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(inferred)

    expected_inputs = {
        "normalized_train_embeddings": TensorProto.FLOAT,
        "threshold": TensorProto.FLOAT,
    }
    actual_inputs = {
        value.name: value.type.tensor_type.elem_type
        for value in inferred.graph.input
    }
    if actual_inputs != expected_inputs:
        raise RuntimeError(
            f"Unexpected inputs for {label}: {actual_inputs} != {expected_inputs}."
        )

    emb_dims = inferred.graph.input[0].type.tensor_type.shape.dim
    thr_dims = inferred.graph.input[1].type.tensor_type.shape.dim
    if (
        len(emb_dims) != 2
        or emb_dims[1].dim_value != embedding_dimension
        or len(thr_dims) != 1
        or thr_dims[0].dim_value != 1
    ):
        raise RuntimeError(f"Unexpected input tensor shapes in {label}.")

    expected_outputs = {
        "initial_clusters": TensorProto.INT32,
        "initial_cluster_ids": TensorProto.INT32,
    }
    actual_outputs = {
        value.name: value.type.tensor_type.elem_type
        for value in inferred.graph.output
    }
    if actual_outputs != expected_outputs:
        raise RuntimeError(
            f"Unexpected outputs for {label}: {actual_outputs} != {expected_outputs}."
        )

    for graph in _iter_all_graphs(inferred.graph):
        for init in graph.initializer:
            if init.data_type == TensorProto.DOUBLE:
                raise RuntimeError(
                    f"Forbidden float64 initializer {init.name!r} in {label}."
                )
        for value in (
            list(graph.input) + list(graph.output) + list(graph.value_info)
        ):
            if (
                value.type.HasField("tensor_type")
                and value.type.tensor_type.elem_type == TensorProto.DOUBLE
            ):
                raise RuntimeError(
                    f"Forbidden float64 value_info {value.name!r} in {label}."
                )
        for node in graph.node:
            if node.domain not in ("", "ai.onnx"):
                raise RuntimeError(
                    f"Unexpected custom ONNX node in {label}: "
                    f"{node.domain}::{node.op_type}"
                )
            if node.op_type == "Constant":
                for attr in node.attribute:
                    if (
                        attr.HasField("t")
                        and attr.t.data_type == TensorProto.DOUBLE
                    ):
                        raise RuntimeError(
                            f"Forbidden float64 Constant {node.name!r} in {label}."
                        )
            elif node.op_type == "Cast":
                for attr in node.attribute:
                    if attr.name == "to" and attr.i == TensorProto.DOUBLE:
                        raise RuntimeError(
                            f"Forbidden Cast(to=DOUBLE) {node.name!r} in {label}."
                        )


def audit_ahc_graph(path: Path, embedding_dimension: int) -> None:
    model = onnx.load(path, load_external_data=False)
    _audit_ahc_model(model, path.name, embedding_dimension)


def _apply_ahc_metadata(
    model: onnx.ModelProto, metadata: dict[str, Any]
) -> None:
    model.producer_name = "Standalone Community-1 ONNX exporter"
    model.doc_string = (
        "Device-resident centroid-linkage AHC initial clustering stage of "
        "pyannote/speaker-diarization-community-1."
    )
    del model.metadata_props[:]
    entry = model.metadata_props.add()
    entry.key = METADATA_KEY
    entry.value = json.dumps(metadata, sort_keys=True, separators=(",", ":"))
    onnx.checker.check_model(model)


def stamp_ahc_metadata(path: Path, metadata: dict[str, Any]) -> None:
    model = onnx.load(path)
    _apply_ahc_metadata(model, metadata)
    onnx.save(model, path)


def export_ahc_initial_clustering(
    output_path: Path,
    opset: int = DEFAULT_OPSET,
    embedding_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
    ahc_threshold: float = DEFAULT_AHC_THRESHOLD,
    compute_dtype: str = "float32",
    pipeline_stage: int = 2,
) -> dict[str, Any]:
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = AHCInitialClusteringONNX(
        embedding_dimension=embedding_dimension,
        default_threshold=ahc_threshold,
        compute_dtype=compute_dtype,
    ).eval()

    dummy_embeddings = torch.zeros(
        (8, embedding_dimension), dtype=torch.float32
    )
    for idx in range(8):
        dummy_embeddings[idx, 0] = float(idx % 2)
        if embedding_dimension > 1:
            dummy_embeddings[idx, 1] = float((idx // 2) % 2)
        if embedding_dimension > 2:
            dummy_embeddings[idx, 2] = float(idx // 4)
    dummy_threshold = torch.tensor([ahc_threshold], dtype=torch.float32)

    input_names = ["normalized_train_embeddings", "threshold"]
    output_names = ["initial_clusters", "initial_cluster_ids"]
    dynamic_axes = {
        "normalized_train_embeddings": {0: "num_training_embeddings"},
        "initial_clusters": {0: "num_training_embeddings"},
        "initial_cluster_ids": {0: "num_initial_clusters"},
    }

    buffer = io.BytesIO()
    with torch.inference_mode():
        scripted = wrapper.scripted_core()
        torch.onnx.export(
            scripted,
            (dummy_embeddings, dummy_threshold),
            buffer,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            export_params=True,
            do_constant_folding=True,
            keep_initializers_as_inputs=False,
            training=torch.onnx.TrainingMode.EVAL,
            dynamo=False,
        )

    model = onnx.shape_inference.infer_shapes(
        onnx.load_from_string(buffer.getvalue())
    )
    _fold_redundant_casts(model.graph, {}, {})
    _localize_subgraph_constants(model)
    deduplicate_subgraph_initializer_names(model)
    model = onnx.shape_inference.infer_shapes(model)
    _audit_ahc_model(model, output_path.name, embedding_dimension)

    metadata: dict[str, Any] = {
        "component": "ahc",
        "pipeline_stage": pipeline_stage,
        "format_version": 5,
        "model_id": MODEL_ID,
        "dynamic_training_count": True,
        "dynamic_cluster_count": True,
        "input_names": input_names,
        "output_names": output_names,
        "embedding_dimension": int(embedding_dimension),
        "ahc_threshold": float(ahc_threshold),
        "linkage_method": "centroid",
        "distance_metric": "euclidean",
        "fcluster_criterion": "distance",
        "compute_dtype": compute_dtype,
        "non_finite_policy": "singleton_arange",
        "logical_integer_dtype": "int32",
        "graph": _graph_statistics_from_model(model),
    }
    _apply_ahc_metadata(model, metadata)

    with tempfile.TemporaryDirectory(
        prefix=".ahc_export_", dir=output_path.parent
    ) as staging_dir:
        staged_path = Path(staging_dir) / output_path.name
        onnx.save(model, staged_path)
        audit_ahc_graph(staged_path, embedding_dimension)
        os.replace(staged_path, output_path)
    return metadata


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export Community-1 centroid-linkage AHC initial clustering to ONNX."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent
        / "Pyannote_Community1_ONNX"
        / AHC_MODEL_NAME,
    )
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    parser.add_argument(
        "--embedding-dimension",
        type=int,
        default=DEFAULT_EMBEDDING_DIMENSION,
    )
    parser.add_argument(
        "--ahc-threshold",
        type=float,
        default=DEFAULT_AHC_THRESHOLD,
    )
    parser.add_argument(
        "--compute-dtype",
        choices=tuple(_SUPPORTED_COMPUTE_DTYPES),
        default="float32",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    exported_meta = export_ahc_initial_clustering(
        output_path=args.output,
        opset=args.opset,
        embedding_dimension=args.embedding_dimension,
        ahc_threshold=args.ahc_threshold,
        compute_dtype=args.compute_dtype,
    )
    print(
        f"Exported {args.output} "
        f"(compute_dtype={exported_meta['compute_dtype']}, "
        f"nodes={exported_meta['graph']['node_count']})"
    )
