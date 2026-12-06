#!/usr/bin/env python3
"""Reproducible synthetic benchmark suite for open-metrology-core."""

from __future__ import annotations

import json
import time

import cv2
import numpy as np

from open_metrology_core import (
    LaserPlaneModel,
    compute_face_normals,
    evaluate_reconstruction_vs_reference,
    extract_subpixel_laser_line,
    icp_point_to_plane,
    icp_point_to_point,
    nearest_mesh_distance,
    normal_splat_tsdf_surface_nets,
    pose_error,
    robust_consensus_fusion,
    se3_from_twist,
    transform_points,
)


def bench_bvh_mesh_distance(n_faces: int = 4000, n_queries: int = 20000) -> dict:
    rng = np.random.default_rng(1)
    a = rng.uniform(-50.0, 50.0, size=(n_faces, 3))
    b = a + rng.uniform(-2.0, 2.0, size=(n_faces, 3))
    c = a + rng.uniform(-2.0, 2.0, size=(n_faces, 3))
    tris = np.stack([a, b, c], axis=1)
    nrms = compute_face_normals(tris)
    pts = rng.uniform(-55.0, 55.0, size=(n_queries, 3))

    t0 = time.perf_counter()
    res = nearest_mesh_distance(tris, pts, face_normals=nrms)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "faces": n_faces,
        "queries": n_queries,
        "elapsed_ms": round(elapsed_ms, 2),
        "queries_per_sec": int(round(n_queries / (elapsed_ms / 1000.0))),
        "median_dist": round(float(np.median(res.distances)), 4),
    }


def bench_icp_registration() -> dict:
    rng = np.random.default_rng(2)
    n = 3000
    x = rng.uniform(-30.0, 30.0, n)
    y = rng.uniform(-25.0, 25.0, n)
    z = 8.0 * np.sin(x / 10.0) * np.cos(y / 12.0) + 0.012 * (x**2 - 0.5 * y**2)
    dz_dx = 0.8 * np.cos(x / 10.0) * np.cos(y / 12.0) + 0.024 * x
    dz_dy = -(8.0 / 12.0) * np.sin(x / 10.0) * np.sin(y / 12.0) - 0.012 * y
    dst = np.column_stack([x, y, z])
    dst_n = np.column_stack([-dz_dx, -dz_dy, np.ones(n)])
    dst_n /= np.linalg.norm(dst_n, axis=1, keepdims=True)

    T_true = se3_from_twist(np.array([np.radians(5.0), np.radians(-4.0), np.radians(6.0), 4.0, -3.0, 2.0]))
    src = transform_points(dst, np.linalg.inv(T_true)) + rng.normal(0.0, 0.05, dst.shape)

    t0 = time.perf_counter()
    T_p2p = icp_point_to_point(src, dst, max_iter=40, max_corr_dist=20.0)
    T_p2pl = icp_point_to_plane(src, dst, dst_n, init_pose=T_p2p, max_iter=20, max_corr_dist=8.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    t_err, r_err = pose_error(T_p2pl, T_true)
    return {
        "points": n,
        "noise_sigma_mm": 0.05,
        "elapsed_ms": round(elapsed_ms, 2),
        "translation_err_mm": round(t_err, 5),
        "rotation_err_deg": round(r_err, 5),
    }


def bench_fusion_and_tsdf() -> dict:
    rng = np.random.default_rng(3)
    v = rng.normal(size=(5000, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    gt = v * 20.0
    noisy = gt + v * rng.normal(0.0, 0.08, size=(5000, 1))
    out_idx = rng.choice(5000, size=300, replace=False)
    pts = np.vstack([noisy, gt[out_idx] + v[out_idx] * 3.0])
    nrms = np.vstack([v, v[out_idx]])

    t0 = time.perf_counter()
    fused, _, _ = robust_consensus_fusion(pts, nrms, voxel_size=1.0, mad_k=2.5)
    t_fus = (time.perf_counter() - t0) * 1000.0
    m_fus = evaluate_reconstruction_vs_reference(fused, gt, coverage_thresh=0.8)

    t1 = time.perf_counter()
    verts, faces = normal_splat_tsdf_surface_nets(gt, v, sensor_origins=gt * 2.5, voxel_size=1.0, trunc_dist=3.0)
    t_tsdf = (time.perf_counter() - t1) * 1000.0
    return {
        "consensus_fusion_ms": round(t_fus, 2),
        "consensus_pred_to_ref_rms_mm": round(float(m_fus["pred_to_ref_rms"]), 4),
        "tsdf_surface_nets_ms": round(t_tsdf, 2),
        "tsdf_vertices": int(len(verts)),
        "tsdf_triangles": int(len(faces)),
    }


def bench_laser_triangulation() -> dict:
    h, w = 240, 320
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    x_true = np.array([150.25 + 0.08 * y for y in range(h)], dtype=np.float64)
    img = np.clip(210.0 * np.exp(-0.5 * ((xx - x_true[:, None]) / 1.4) ** 2) + 12.0, 0, 255).astype(np.uint8)

    subpixel_rmse = {}
    for method in ("centroid", "gaussian", "ridge"):
        pts, _ = extract_subpixel_laser_line(img, method=method)
        interior = (pts[:, 1] >= 4) & (pts[:, 1] <= 235)
        p = pts[interior]
        exp_x = np.interp(p[:, 1], np.arange(h), x_true)
        subpixel_rmse[method] = round(float(np.sqrt(np.mean((p[:, 0] - exp_x) ** 2))), 5)

    K = np.array([[920.0, 0.0, 640.0], [0.0, 920.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([-0.18, 0.06, 0.001, -0.001, 0.0], dtype=np.float64)
    normal = np.array([0.35, 0.0, np.sqrt(1.0 - 0.35**2)], dtype=np.float64)
    plane = LaserPlaneModel(normal=normal, d_mm=-320.0)
    rng = np.random.default_rng(77)
    xy = rng.uniform(-90.0, 90.0, size=(200, 2))
    z = -(normal[0] * xy[:, 0] + normal[1] * xy[:, 1] - 320.0) / normal[2]
    gt_3d = np.column_stack([xy, z])
    uv, _ = cv2.projectPoints(gt_3d.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)
    rec_3d = plane.intersect_rays(K, uv.reshape(-1, 2), dist=dist)
    tri_rmse = float(np.sqrt(np.mean(np.sum((rec_3d - gt_3d) ** 2, axis=1))))

    return {
        "subpixel_rmse_px": subpixel_rmse,
        "distortion_aware_triangulation_rmse_mm": round(tri_rmse, 6),
    }


def main() -> None:
    report = {
        "bvh_mesh_distance": bench_bvh_mesh_distance(),
        "icp_registration": bench_icp_registration(),
        "fusion_and_tsdf": bench_fusion_and_tsdf(),
        "laser_triangulation": bench_laser_triangulation(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
