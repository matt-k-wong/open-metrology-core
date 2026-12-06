"""Tests for SE(3) registration, robust ICP, and pose-graph optimization."""

from __future__ import annotations

import numpy as np

from open_metrology_core import (
    icp_point_to_plane,
    icp_point_to_point,
    multiscale_icp,
    optimize_pose_graph,
    pose_error,
    se3_from_twist,
    transform_points,
    twist_from_se3,
)


def _synthetic_surface_cloud(n: int = 1500, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Generate a non-symmetric 3D rippled dome with analytic unit normals."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-30.0, 30.0, n)
    y = rng.uniform(-25.0, 25.0, n)
    z = 8.0 * np.sin(x / 10.0) * np.cos(y / 12.0) + 0.012 * (x**2 - 0.5 * y**2)
    dz_dx = 0.8 * np.cos(x / 10.0) * np.cos(y / 12.0) + 0.024 * x
    dz_dy = -(8.0 / 12.0) * np.sin(x / 10.0) * np.sin(y / 12.0) - 0.012 * y
    pts = np.column_stack([x, y, z])
    nrms = np.column_stack([-dz_dx, -dz_dy, np.ones(n)])
    nrms /= np.linalg.norm(nrms, axis=1, keepdims=True)
    return pts, nrms


def test_se3_twist_roundtrip():
    xi = np.array([0.12, -0.25, 0.31, 4.5, -2.0, 11.2])
    T = se3_from_twist(xi)
    xi_back = twist_from_se3(T)
    np.testing.assert_allclose(xi_back, xi, atol=1e-12)
    t_err, r_err = pose_error(T, T)
    assert t_err < 1e-12 and r_err < 1e-10


def test_icp_point_to_point_and_point_to_plane_recovery():
    dst, dst_n = _synthetic_surface_cloud(1800, seed=11)
    T_true = se3_from_twist(np.array([np.radians(4.5), np.radians(-3.2), np.radians(5.0), 3.0, -2.5, 1.8]))
    rng = np.random.default_rng(12)
    src = transform_points(dst, np.linalg.inv(T_true)) + rng.normal(0.0, 0.04, dst.shape)

    T_p2p = icp_point_to_point(src, dst, max_iter=50, max_corr_dist=20.0)
    t_err, r_err = pose_error(T_p2p, T_true)
    assert t_err < 0.25
    assert r_err < 0.3

    T_p2pl = icp_point_to_plane(src, dst, dst_n, init_pose=T_p2p, max_iter=25, max_corr_dist=8.0)
    t_err2, r_err2 = pose_error(T_p2pl, T_true)
    assert t_err2 < 0.08
    assert r_err2 < 0.1

    T_ms = multiscale_icp(src, dst, dst_n, seed=13)
    t_err3, r_err3 = pose_error(T_ms, T_true)
    assert t_err3 < 0.12
    assert r_err3 < 0.15


def test_pose_graph_loop_closure_and_robust_outlier_rejection():
    n_frames = 8
    rng = np.random.default_rng(21)
    true_poses = [np.eye(4)]
    for _ in range(1, n_frames):
        step = se3_from_twist(np.array([0.0, 0.0, np.radians(10.0), 5.0, 0.5, 0.0]))
        true_poses.append(true_poses[-1] @ step)

    # Simulate odometry drift
    drifted = [true_poses[0].copy()]
    edges = []
    for i in range(n_frames - 1):
        T_rel_true = np.linalg.inv(true_poses[i]) @ true_poses[i + 1]
        drift = se3_from_twist(np.array([0.0, 0.0, np.radians(0.8), 0.35, -0.2, 0.1]))
        T_rel_noisy = T_rel_true @ drift
        edges.append((i, i + 1, T_rel_noisy, 1.0))
        drifted.append(drifted[-1] @ T_rel_noisy)

    # Accurate loop-closure edge from frame 0 to last frame
    T_loop = np.linalg.inv(true_poses[0]) @ true_poses[-1]
    edges.append((0, n_frames - 1, T_loop, 3.0))

    opt = optimize_pose_graph(n_frames, drifted, edges, rotation_scale=20.0, robust=False)
    drift_err = np.mean([pose_error(drifted[i], true_poses[i])[0] for i in range(1, n_frames)])
    opt_err = np.mean([pose_error(opt[i], true_poses[i])[0] for i in range(1, n_frames)])
    assert opt_err < 0.5 * drift_err

    # Inject a corrupted outlier loop edge and verify robust=True resists it
    bad_edge = (1, n_frames - 2, se3_from_twist(rng.normal(0.0, 20.0, 6)), 1.0)
    opt_robust = optimize_pose_graph(n_frames, drifted, edges + [bad_edge], rotation_scale=20.0, robust=True)
    rob_err = np.mean([pose_error(opt_robust[i], true_poses[i])[0] for i in range(1, n_frames)])
    assert rob_err < drift_err


def test_icp_empty_clouds_and_underdetermined_pose_graph():
    empty = np.zeros((0, 3), dtype=np.float64)
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    init = se3_from_twist(np.array([0.1, -0.2, 0.3, 1.0, 2.0, 3.0]))

    np.testing.assert_allclose(icp_point_to_point(empty, pts, init_pose=init, min_inliers=0), init)
    np.testing.assert_allclose(icp_point_to_point(pts, empty, init_pose=init, min_inliers=0), init)
    np.testing.assert_allclose(icp_point_to_plane(empty, pts, pts, init_pose=init, min_inliers=0), init)
    np.testing.assert_allclose(icp_point_to_plane(pts, empty, empty, init_pose=init, min_inliers=0), init)

    poses = [np.eye(4), se3_from_twist(np.array([0.0, 0.0, 0.1, 1.0, 0.0, 0.0])), np.eye(4)]
    no_edges = optimize_pose_graph(3, poses, [])
    np.testing.assert_allclose(no_edges[1], poses[1])

    # 1 edge (6 residuals) for 2 free frames (12 variables) is underdetermined for LM
    T_01 = se3_from_twist(np.array([0.0, 0.0, 0.2, 2.0, 0.0, 0.0]))
    underdet = optimize_pose_graph(3, poses, [(0, 1, T_01, 1.0)], robust=False)
    t_err, r_err = pose_error(underdet[1], T_01)
    assert t_err < 1e-4 and r_err < 1e-3
