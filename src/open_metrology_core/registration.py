"""3D rigid registration primitives: SE(3) twists, Point-to-Point ICP,
Point-to-Plane ICP, multi-scale coarse-to-fine ICP, and SE(3) pose-graph optimization.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def se3_from_twist(xi: np.ndarray) -> np.ndarray:
    """Convert a 6D twist vector ``[rx, ry, rz, tx, ty, tz]`` to a 4x4 SE(3) matrix."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_rotvec(xi[:3]).as_matrix()
    T[:3, 3] = xi[3:]
    return T


def twist_from_se3(T: np.ndarray) -> np.ndarray:
    """Convert a 4x4 SE(3) matrix to a 6D ``[rotvec, translation]`` vector."""
    rotvec = Rotation.from_matrix(T[:3, :3]).as_rotvec()
    return np.concatenate([rotvec, T[:3, 3]])


def pose_error(T_est: np.ndarray, T_ref: np.ndarray) -> tuple[float, float]:
    """Return ``(translation_err, rotation_err_deg)`` between two 4x4 SE(3) poses."""
    dT = np.linalg.inv(T_ref) @ T_est
    t_err = float(np.linalg.norm(dT[:3, 3]))
    trace = np.clip((np.trace(dT[:3, :3]) - 1.0) * 0.5, -1.0, 1.0)
    r_err_deg = float(np.degrees(np.arccos(trace)))
    return t_err, r_err_deg


def transform_points(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Apply a 4x4 SE(3) rigid transform to an ``(N, 3)`` point cloud."""
    return (np.asarray(pts, dtype=np.float64) @ T[:3, :3].T + T[:3, 3]).astype(np.float64)


def icp_point_to_point(
    src: np.ndarray,
    dst: np.ndarray,
    init_pose: np.ndarray | None = None,
    max_iter: int = 35,
    max_corr_dist: float = 15.0,
    robust_k: float = 2.5,
    min_inliers: int = 20,
) -> np.ndarray:
    """Robust MAD-trimmed Point-to-Point ICP returning 4x4 SE(3) transforming ``src -> dst``."""
    T = np.eye(4, dtype=np.float64) if init_pose is None else np.array(init_pose, dtype=np.float64, copy=True)
    src_f = np.asarray(src, dtype=np.float64)
    dst_f = np.asarray(dst, dtype=np.float64)
    if len(src_f) == 0 or len(dst_f) == 0:
        return T
    tree = cKDTree(dst_f)

    for _ in range(max_iter):
        cur = transform_points(src_f, T)
        dists, idx = tree.query(cur, k=1)
        mask = dists < max_corr_dist
        if int(mask.sum()) < min_inliers:
            break

        d_in = dists[mask]
        med = float(np.median(d_in))
        mad = float(np.median(np.abs(d_in - med))) + 1e-6
        inliers = mask & (dists <= med + robust_k * 1.4826 * mad)
        if int(inliers.sum()) < min_inliers:
            inliers = mask

        s = cur[inliers]
        q = dst_f[idx[inliers]]
        sc, qc = s.mean(axis=0), q.mean(axis=0)
        U, _, Vt = np.linalg.svd((s - sc).T @ (q - qc))
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
        t = qc - R @ sc

        dT = np.eye(4, dtype=np.float64)
        dT[:3, :3] = R
        dT[:3, 3] = t
        T = dT @ T

        if np.linalg.norm(t) < 1e-5 and np.linalg.norm(Rotation.from_matrix(R).as_rotvec()) < 1e-5:
            break
    return T


def icp_point_to_plane(
    src: np.ndarray,
    dst: np.ndarray,
    dst_normals: np.ndarray,
    init_pose: np.ndarray | None = None,
    max_iter: int = 25,
    max_corr_dist: float = 12.0,
    min_inliers: int = 30,
) -> np.ndarray:
    """Huber-weighted Point-to-Plane ICP via linearized SE(3) Gauss-Newton updates."""
    T = np.eye(4, dtype=np.float64) if init_pose is None else np.array(init_pose, dtype=np.float64, copy=True)
    src_f = np.asarray(src, dtype=np.float64)
    dst_f = np.asarray(dst, dtype=np.float64)
    nrm_f = np.asarray(dst_normals, dtype=np.float64)
    if len(src_f) == 0 or len(dst_f) == 0:
        return T
    tree = cKDTree(dst_f)

    for _ in range(max_iter):
        cur = transform_points(src_f, T)
        dists, idx = tree.query(cur, k=1)
        mask = dists < max_corr_dist
        if int(mask.sum()) < min_inliers:
            break

        s = cur[mask]
        q = dst_f[idx[mask]]
        n = nrm_f[idx[mask]]
        r = np.sum((s - q) * n, axis=1)
        scale = float(np.median(np.abs(r))) * 1.4826 + 1e-4
        w = 1.0 / np.maximum(1.0, np.abs(r) / (2.0 * scale))

        # Linearized Jacobian for (R(w) s + t - q) . n: J = [cross(s, n), n]
        J = np.hstack([np.cross(s, n), n])
        Jw = J * w[:, None]
        H = Jw.T @ J + 1e-6 * np.eye(6)
        b = -Jw.T @ r
        xi = np.linalg.solve(H, b)
        T = se3_from_twist(xi) @ T

        if np.linalg.norm(xi) < 1e-5:
            break
    return T


def _deterministic_subsample(
    n_total: int,
    fraction: float,
    rng: np.random.Generator,
    min_points: int = 100,
) -> np.ndarray:
    target = min(n_total, max(min_points, int(round(n_total * fraction))))
    if target >= n_total:
        return np.arange(n_total)
    return rng.choice(n_total, size=target, replace=False)


def multiscale_icp(
    src: np.ndarray,
    dst: np.ndarray,
    dst_normals: np.ndarray,
    init_pose: np.ndarray | None = None,
    corr_radii: tuple[float, float, float] = (45.0, 18.0, 8.0),
    sample_fractions: tuple[float, float, float] = (0.15, 0.35, 0.65),
    seed: int = 0,
) -> np.ndarray:
    """Coarse-to-fine registration: two point-to-point stages followed by point-to-plane refinement.

    Uses deterministic random subsampling rather than stride slicing to avoid spatial aliasing
    on ordered depth-grid or scanline point clouds.
    """
    rng = np.random.default_rng(seed)
    s0 = _deterministic_subsample(len(src), sample_fractions[0], rng)
    d0 = _deterministic_subsample(len(dst), sample_fractions[0], rng)
    T = icp_point_to_point(src[s0], dst[d0], init_pose=init_pose, max_iter=30, max_corr_dist=corr_radii[0])

    s1 = _deterministic_subsample(len(src), sample_fractions[1], rng)
    d1 = _deterministic_subsample(len(dst), sample_fractions[1], rng)
    T = icp_point_to_point(src[s1], dst[d1], init_pose=T, max_iter=20, max_corr_dist=corr_radii[1])

    s2 = _deterministic_subsample(len(src), sample_fractions[2], rng)
    d2 = _deterministic_subsample(len(dst), sample_fractions[2], rng)
    T = icp_point_to_plane(src[s2], dst[d2], dst_normals[d2], init_pose=T, max_iter=20, max_corr_dist=corr_radii[2])
    return T


def optimize_pose_graph(
    n_frames: int,
    init_poses: list[np.ndarray],
    edges: list[tuple[int, int, np.ndarray, float]],
    anchor_priors: dict[int, tuple[np.ndarray, float]] | None = None,
    *,
    rotation_scale: float = 1.0,
    robust: bool = False,
) -> list[np.ndarray]:
    """Optimize an SE(3) pose graph over relative edges ``(i, j, T_ij, weight)`` and optional priors.

    Frame 0 is held fixed as the gauge anchor.
    """
    if n_frames < 2 or (not edges and not anchor_priors):
        return [np.array(p, dtype=np.float64, copy=True) for p in init_poses]

    scale = np.array([rotation_scale] * 3 + [1.0] * 3, dtype=np.float64)
    x0 = np.concatenate([twist_from_se3(T) for T in init_poses[1:]])
    anchor0 = np.array(init_poses[0], dtype=np.float64, copy=True)

    def residuals(x: np.ndarray) -> np.ndarray:
        poses = [anchor0] + [se3_from_twist(x[6 * k : 6 * (k + 1)]) for k in range(n_frames - 1)]
        res = []
        for i, j, T_ij, w in edges:
            T_pred = np.linalg.inv(poses[i]) @ poses[j]
            err = twist_from_se3(np.linalg.inv(T_ij) @ T_pred)
            res.append(w * scale * err)
        if anchor_priors:
            for i, (T_ext, w_ext) in anchor_priors.items():
                err = twist_from_se3(np.linalg.inv(T_ext) @ poses[i])
                res.append(w_ext * scale * err)
        return np.concatenate(res)

    n_residuals = 6 * (len(edges) + (len(anchor_priors) if anchor_priors else 0))
    if robust:
        sol = least_squares(
            residuals,
            x0,
            method="trf",
            loss="cauchy",
            f_scale=1.5,
            max_nfev=max(200, 20 * len(x0)),
        )
    elif n_residuals < len(x0):
        # MINPACK 'lm' rejects underdetermined systems (n_residuals < n_vars).
        sol = least_squares(
            residuals,
            x0,
            method="trf",
            max_nfev=max(400, 40 * len(x0)),
        )
    else:
        sol = least_squares(
            residuals,
            x0,
            method="lm",
            max_nfev=max(400, 40 * len(x0)),
        )

    return [anchor0] + [
        se3_from_twist(sol.x[6 * k : 6 * (k + 1)]) for k in range(n_frames - 1)
    ]
