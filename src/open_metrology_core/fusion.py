"""Volumetric 3D reconstruction, surfel fusion, and symmetric surface-evaluation primitives."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def voxel_grid_fusion(
    pts: np.ndarray,
    nrms: np.ndarray,
    conf: np.ndarray | None = None,
    voxel_size: float = 0.6,
    weighted: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniform or confidence-weighted voxel-grid surfel fusion.

    Returns ``(fused_pts, fused_normals, weight_sums)`` as float32 arrays.
    """
    pts_a = np.asarray(pts, dtype=np.float64)
    nrm_a = np.asarray(nrms, dtype=np.float64)
    if len(pts_a) == 0:
        empty = np.zeros((0, 3), dtype=np.float32)
        return empty, empty, np.zeros((0,), dtype=np.float32)

    idx = np.floor(pts_a / voxel_size).astype(np.int64)
    mins = idx.min(axis=0)
    shifted = idx - mins
    dims = shifted.max(axis=0) + 1
    keys = shifted[:, 0] * (dims[1] * dims[2]) + shifted[:, 1] * dims[2] + shifted[:, 2]

    order = np.argsort(keys)
    s_keys = keys[order]
    s_pts = pts_a[order]
    s_nrm = nrm_a[order]
    if weighted and conf is not None:
        s_w = np.maximum(np.asarray(conf, dtype=np.float64)[order], 1e-6)
    else:
        s_w = np.ones(len(pts_a), dtype=np.float64)

    uniq_mask = np.empty(len(s_keys), dtype=bool)
    uniq_mask[0] = True
    uniq_mask[1:] = s_keys[1:] != s_keys[:-1]
    starts = np.flatnonzero(uniq_mask)

    w_sum = np.add.reduceat(s_w, starts)
    fused_pts = np.add.reduceat(s_pts * s_w[:, None], starts, axis=0) / w_sum[:, None]
    fused_nrm = np.add.reduceat(s_nrm * s_w[:, None], starts, axis=0)
    nl = np.linalg.norm(fused_nrm, axis=1, keepdims=True)
    fused_nrm = np.divide(fused_nrm, nl, out=np.zeros_like(fused_nrm), where=nl > 0)
    return fused_pts.astype(np.float32), fused_nrm.astype(np.float32), w_sum.astype(np.float32)


def robust_consensus_fusion(
    pts: np.ndarray,
    nrms: np.ndarray,
    conf: np.ndarray | None = None,
    voxel_size: float = 0.6,
    mad_k: float = 2.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Confidence-weighted voxel fusion with MAD normal-projection outlier gating.

    Builds the reference consensus surface from multi-observation voxels so isolated
    outlier spikes cannot self-validate in singleton voxels.
    """
    pts_a = np.asarray(pts, dtype=np.float64)
    nrm_a = np.asarray(nrms, dtype=np.float64)
    conf_a = np.ones(len(pts_a), dtype=np.float64) if conf is None else np.asarray(conf, dtype=np.float64)

    fused_pts, fused_nrm, w_sum = voxel_grid_fusion(pts_a, nrm_a, conf_a, voxel_size=voxel_size, weighted=True)
    if len(fused_pts) == 0:
        return fused_pts, fused_nrm, np.zeros((0,), dtype=np.float32)

    # Exclude low-support singleton voxels from the consensus reference when sufficient support exists
    min_support = max(float(np.median(conf_a)) * 1.5, float(np.median(w_sum)) * 0.5)
    supported = w_sum >= min_support
    if int(supported.sum()) >= 16:
        ref_pts = fused_pts[supported]
        ref_nrm = fused_nrm[supported]
    else:
        ref_pts = fused_pts
        ref_nrm = fused_nrm

    tree = cKDTree(ref_pts)
    _, nn = tree.query(pts_a, k=1)
    proj_err = np.abs(np.sum((pts_a - ref_pts[nn]) * ref_nrm[nn], axis=1))
    med = float(np.median(proj_err))
    mad = float(np.median(np.abs(proj_err - med))) + 1e-6
    keep = proj_err <= (med + mad_k * 1.4826 * mad)
    if int(keep.sum()) == 0:
        keep = np.ones(len(pts_a), dtype=bool)
    return voxel_grid_fusion(pts_a[keep], nrm_a[keep], conf_a[keep], voxel_size=voxel_size, weighted=True)


def normal_splat_tsdf_surface_nets(
    pts: np.ndarray,
    nrms: np.ndarray,
    sensor_origins: np.ndarray | None = None,
    voxel_size: float = 0.8,
    trunc_dist: float = 2.4,
    max_voxels: int = 15_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized normal-splatted TSDF accumulation and dual Surface Nets mesh extraction.

    If ``sensor_origins`` is provided (shape ``(N, 3)``), normals pointing away from the
    observing sensor are flipped toward the sensor before splatting signed distances.
    """
    pts_f = np.asarray(pts, dtype=np.float32)
    nrms_f = np.asarray(nrms, dtype=np.float32).copy()
    if len(pts_f) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

    # Normalize and optionally orient normals toward sensor origins
    nl = np.linalg.norm(nrms_f, axis=1, keepdims=True)
    nrms_f = np.divide(nrms_f, nl, out=np.zeros_like(nrms_f), where=nl > 1e-8)
    if sensor_origins is not None:
        view_vec = np.asarray(sensor_origins, dtype=np.float32) - pts_f
        flip = np.sum(nrms_f * view_vec, axis=1) < 0.0
        nrms_f[flip] *= -1.0

    bmin = pts_f.min(axis=0) - 2.0 * voxel_size
    bmax = pts_f.max(axis=0) + 2.0 * voxel_size
    shape = np.ceil((bmax - bmin) / voxel_size).astype(int) + 1
    while int(np.prod(shape)) > max_voxels:
        scale = max((float(np.prod(shape)) / (0.8 * max_voxels)) ** (1.0 / 3.0), 1.05)
        voxel_size *= scale
        trunc_dist = 3.0 * voxel_size
        shape = np.ceil((bmax - bmin) / voxel_size).astype(int) + 1

    tsdf_sum = np.zeros(shape, dtype=np.float32)
    weights = np.zeros(shape, dtype=np.float32)

    # Splat signed distances into local [-2, +2] voxel band along each surface normal
    steps = np.arange(-2, 3, dtype=np.float32) * voxel_size
    for s in steps:
        sample_p = pts_f + s * nrms_f
        ijk = np.rint((sample_p - bmin) / voxel_size).astype(int)
        valid = np.all((ijk >= 0) & (ijk < shape), axis=1)
        ijk = ijk[valid]
        sdf = np.float32(np.clip(-s / trunc_dist, -1.0, 1.0))
        np.add.at(tsdf_sum, (ijk[:, 0], ijk[:, 1], ijk[:, 2]), sdf)
        np.add.at(weights, (ijk[:, 0], ijk[:, 1], ijk[:, 2]), 1.0)

    tsdf = np.ones(shape, dtype=np.float32)
    observed = weights > 0
    tsdf[observed] = tsdf_sum[observed] / weights[observed]

    # Active cells: any of the 8 corners exhibits a sign crossing
    c000 = tsdf[:-1, :-1, :-1]
    c100 = tsdf[1:, :-1, :-1]
    c010 = tsdf[:-1, 1:, :-1]
    c001 = tsdf[:-1, :-1, 1:]
    c110 = tsdf[1:, 1:, :-1]
    c101 = tsdf[1:, :-1, 1:]
    c011 = tsdf[:-1, 1:, 1:]
    c111 = tsdf[1:, 1:, 1:]

    w_ok = (weights[:-1, :-1, :-1] > 0) & (weights[1:, 1:, 1:] > 0)
    vals = np.stack([c000, c100, c010, c110, c001, c101, c011, c111], axis=-1)
    active = w_ok & (vals.min(axis=-1) <= 0) & (vals.max(axis=-1) > 0)
    active_ijk = np.argwhere(active)
    if len(active_ijk) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

    verts = (bmin + (active_ijk + 0.5) * voxel_size).astype(np.float32)
    vid_grid = np.full(np.array(shape) - 1, -1, dtype=np.int32)
    vid_grid[active_ijk[:, 0], active_ijk[:, 1], active_ijk[:, 2]] = np.arange(len(verts), dtype=np.int32)

    tri_chunks = []
    # Dual quads across X-aligned, Y-aligned, and Z-aligned sign-crossing edges
    ex = (tsdf[:-1, 1:-1, 1:-1] <= 0) != (tsdf[1:, 1:-1, 1:-1] <= 0)
    ii, jj, kk = np.nonzero(ex)
    if len(ii):
        q0 = vid_grid[ii, jj, kk]
        q1 = vid_grid[ii, jj + 1, kk]
        q2 = vid_grid[ii, jj + 1, kk + 1]
        q3 = vid_grid[ii, jj, kk + 1]
        ok = (q0 >= 0) & (q1 >= 0) & (q2 >= 0) & (q3 >= 0)
        tri_chunks.append(np.stack([q0[ok], q1[ok], q2[ok]], axis=1))
        tri_chunks.append(np.stack([q0[ok], q2[ok], q3[ok]], axis=1))

    ey = (tsdf[1:-1, :-1, 1:-1] <= 0) != (tsdf[1:-1, 1:, 1:-1] <= 0)
    ii, jj, kk = np.nonzero(ey)
    if len(ii):
        q0 = vid_grid[ii, jj, kk]
        q1 = vid_grid[ii, jj, kk + 1]
        q2 = vid_grid[ii + 1, jj, kk + 1]
        q3 = vid_grid[ii + 1, jj, kk]
        ok = (q0 >= 0) & (q1 >= 0) & (q2 >= 0) & (q3 >= 0)
        tri_chunks.append(np.stack([q0[ok], q1[ok], q2[ok]], axis=1))
        tri_chunks.append(np.stack([q0[ok], q2[ok], q3[ok]], axis=1))

    ez = (tsdf[1:-1, 1:-1, :-1] <= 0) != (tsdf[1:-1, 1:-1, 1:] <= 0)
    ii, jj, kk = np.nonzero(ez)
    if len(ii):
        q0 = vid_grid[ii, jj, kk]
        q1 = vid_grid[ii + 1, jj, kk]
        q2 = vid_grid[ii + 1, jj + 1, kk]
        q3 = vid_grid[ii, jj + 1, kk]
        ok = (q0 >= 0) & (q1 >= 0) & (q2 >= 0) & (q3 >= 0)
        tri_chunks.append(np.stack([q0[ok], q1[ok], q2[ok]], axis=1))
        tri_chunks.append(np.stack([q0[ok], q2[ok], q3[ok]], axis=1))

    faces_arr = np.vstack(tri_chunks).astype(np.uint32) if tri_chunks else np.zeros((0, 3), dtype=np.uint32)
    return verts, faces_arr


def evaluate_reconstruction_vs_reference(
    pred_pts: np.ndarray,
    ref_pts: np.ndarray,
    ref_tree: cKDTree | None = None,
    coverage_thresh: float = 1.0,
) -> dict[str, float | int]:
    """Compute symmetric point-to-point surface discrepancy metrics against a reference cloud."""
    pred_a = np.asarray(pred_pts, dtype=np.float64)
    ref_a = np.asarray(ref_pts, dtype=np.float64)
    if len(pred_a) == 0 or len(ref_a) == 0:
        raise ValueError("pred_pts and ref_pts must be non-empty")
    if ref_tree is None:
        ref_tree = cKDTree(ref_a)
    d_p2r, _ = ref_tree.query(pred_a, k=1)
    pred_tree = cKDTree(pred_a)
    d_r2p, _ = pred_tree.query(ref_a, k=1)
    sym = np.concatenate([d_p2r, d_r2p])
    return {
        "pred_points": int(len(pred_a)),
        "pred_to_ref_rms": float(np.sqrt(np.mean(d_p2r ** 2))),
        "ref_to_pred_rms": float(np.sqrt(np.mean(d_r2p ** 2))),
        "symmetric_rms": float(np.sqrt(0.5 * (np.mean(d_p2r ** 2) + np.mean(d_r2p ** 2)))),
        "symmetric_median": float(np.median(sym)),
        "symmetric_p90": float(np.percentile(sym, 90)),
        "symmetric_p95": float(np.percentile(sym, 95)),
        "symmetric_p99": float(np.percentile(sym, 99)),
        "symmetric_max": float(sym.max()),
        "coverage_within_thresh": float(np.mean(d_r2p <= coverage_thresh)),
    }
