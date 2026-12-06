"""Tests for voxel-grid surfel fusion, MAD consensus fusion, and TSDF Surface Nets."""

from __future__ import annotations

import numpy as np
import pytest

from open_metrology_core import (
    evaluate_reconstruction_vs_reference,
    normal_splat_tsdf_surface_nets,
    robust_consensus_fusion,
    voxel_grid_fusion,
)


def _synthetic_sphere(radius: float = 20.0, n: int = 4000, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return (v * radius).astype(np.float64), v.astype(np.float64)


def test_confidence_weighted_fusion_prefers_high_confidence_samples():
    rng = np.random.default_rng(4)
    n = 400
    xy = rng.uniform(0.0, 10.0, size=(n, 2))
    clean = np.column_stack([xy, np.zeros(n)])
    noisy = np.column_stack([xy, np.full(n, 0.4)])
    pts = np.vstack([clean, noisy])
    nrms = np.tile(np.array([0.0, 0.0, 1.0]), (2 * n, 1))
    conf = np.concatenate([np.full(n, 10.0), np.full(n, 0.5)])

    f_unw, _, _ = voxel_grid_fusion(pts, nrms, conf, voxel_size=1.0, weighted=False)
    f_w, _, _ = voxel_grid_fusion(pts, nrms, conf, voxel_size=1.0, weighted=True)
    assert abs(float(np.mean(f_w[:, 2]))) < 0.05
    assert abs(float(np.mean(f_unw[:, 2])) - 0.2) < 0.05


def test_robust_consensus_fusion_rejects_normal_outliers():
    rng = np.random.default_rng(5)
    pts_gt, nrms_gt = _synthetic_sphere(radius=20.0, n=3000, seed=5)
    pts_noisy = pts_gt + nrms_gt * rng.normal(0.0, 0.08, size=(len(pts_gt), 1))

    # Inject 8% gross normal-direction outliers (+3.5 mm spikes)
    n_out = 240
    idx = rng.choice(len(pts_gt), size=n_out, replace=False)
    outliers = pts_gt[idx] + nrms_gt[idx] * 3.5
    pts_all = np.vstack([pts_noisy, outliers])
    nrms_all = np.vstack([nrms_gt, nrms_gt[idx]])

    f_raw, _, _ = voxel_grid_fusion(pts_all, nrms_all, voxel_size=1.2, weighted=False)
    f_rob, _, _ = robust_consensus_fusion(pts_all, nrms_all, voxel_size=1.2, mad_k=2.5)

    m_raw = evaluate_reconstruction_vs_reference(f_raw, pts_gt, coverage_thresh=0.8)
    m_rob = evaluate_reconstruction_vs_reference(f_rob, pts_gt, coverage_thresh=0.8)
    assert m_rob["pred_to_ref_rms"] < m_raw["pred_to_ref_rms"]
    assert m_rob["symmetric_p95"] < 0.75


def test_tsdf_surface_nets_reconstructs_sphere_with_sensor_orientation():
    pts, nrms = _synthetic_sphere(radius=15.0, n=6000, seed=9)
    # Deliberately flip half the normals inward and supply exterior sensor origins
    nrms_flipped = nrms.copy()
    nrms_flipped[::2] *= -1.0
    origins = pts * 2.5

    verts, faces = normal_splat_tsdf_surface_nets(
        pts, nrms_flipped, sensor_origins=origins, voxel_size=1.0, trunc_dist=3.0
    )
    assert len(verts) > 500
    assert len(faces) > 800
    radii = np.linalg.norm(verts, axis=1)
    assert abs(float(np.median(radii)) - 15.0) < 0.75


def test_tsdf_respects_max_voxels_on_flat_cloud_and_empty_eval_raises():
    # High-aspect-ratio flat sheet where thin axis hits floor >= 2
    pts = np.array([[0.0, 0.0, 0.0], [1000.0, 1000.0, 0.0]], dtype=np.float32)
    nrms = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    verts, faces = normal_splat_tsdf_surface_nets(pts, nrms, voxel_size=0.1, max_voxels=50_000)
    assert verts.shape[1] == 3 and faces.shape[1] == 3

    with pytest.raises(ValueError):
        evaluate_reconstruction_vs_reference(np.zeros((0, 3)), pts)
    with pytest.raises(ValueError):
        evaluate_reconstruction_vs_reference(pts, np.zeros((0, 3)))
