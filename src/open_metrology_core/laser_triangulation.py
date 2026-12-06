"""Subpixel laser-stripe extraction and distortion-aware ray-plane triangulation primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class LaserPlaneModel:
    """Laser plane in camera coordinates: ``a*X + b*Y + c*Z + d = 0`` with ``||(a, b, c)|| = 1``."""

    normal: np.ndarray  # shape (3,), unit normal
    d_mm: float
    inlier_count: int = 0
    rmse_mm: float = 0.0

    def intersect_rays(
        self,
        K: np.ndarray,
        uv_pts: np.ndarray,
        dist: np.ndarray | None = None,
    ) -> np.ndarray:
        """Intersect camera pixel coordinates ``(N, 2)`` with the laser plane -> ``(M, 3)`` in mm.

        When ``dist`` is supplied, applies radial/tangential lens undistortion via
        ``cv2.undistortPoints`` before intersecting normalized camera rays with the plane.
        """
        uv = np.asarray(uv_pts, dtype=np.float64)
        if uv.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float64)

        K_f = np.asarray(K, dtype=np.float64)
        if dist is not None and np.any(np.abs(dist) > 1e-12):
            pts_in = uv.reshape(-1, 1, 2)
            norm_pts = cv2.undistortPoints(pts_in, K_f, np.asarray(dist, dtype=np.float64)).reshape(-1, 2)
            rays = np.stack([norm_pts[:, 0], norm_pts[:, 1], np.ones(len(uv))], axis=1)
        else:
            fx, fy = float(K_f[0, 0]), float(K_f[1, 1])
            cx, cy = float(K_f[0, 2]), float(K_f[1, 2])
            rays = np.stack(
                [(uv[:, 0] - cx) / fx, (uv[:, 1] - cy) / fy, np.ones(len(uv))],
                axis=1,
            )

        denom = rays @ self.normal
        valid = np.abs(denom) > 1e-6
        t = np.zeros(len(uv), dtype=np.float64)
        t[valid] = -self.d_mm / denom[valid]
        keep = valid & (t > 0.0)
        return rays[keep] * t[keep, None]


def _extract_signal(img_bgr_or_gray: np.ndarray, channel: str) -> tuple[np.ndarray, np.ndarray]:
    if img_bgr_or_gray.ndim == 3:
        b, g, r = cv2.split(img_bgr_or_gray)
        if channel == "red":
            sig = np.maximum(r.astype(np.float32) - 0.5 * (g.astype(np.float32) + b.astype(np.float32)), 0.0)
            raw_ch = r.astype(np.float32)
        elif channel == "green":
            sig = np.maximum(g.astype(np.float32) - 0.5 * (r.astype(np.float32) + b.astype(np.float32)), 0.0)
            raw_ch = g.astype(np.float32)
        elif channel == "blue":
            sig = np.maximum(b.astype(np.float32) - 0.5 * (r.astype(np.float32) + g.astype(np.float32)), 0.0)
            raw_ch = b.astype(np.float32)
        else:
            sig = cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_BGR2GRAY).astype(np.float32)
            raw_ch = sig
    else:
        sig = img_bgr_or_gray.astype(np.float32)
        raw_ch = sig
    return sig, raw_ch


def extract_subpixel_laser_line(
    img_bgr_or_gray: np.ndarray,
    channel: str = "red",
    orientation: str = "vertical",
    min_peak: float = 40.0,
    saturation_limit: float = 254.0,
    half_window: int = 4,
    reject_saturated: bool = False,
    method: str = "centroid",
    strict_ridge_bounds: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract subpixel laser-stripe coordinates ``(u, v)``.

    Supported ``method`` values:
      - ``"centroid"``: background-subtracted intensity-weighted centroid
      - ``"gaussian"``: 3-point local log-quadratic Gaussian peak fit
      - ``"ridge"``: Steger 2nd-derivative Hessian ridge localization along the ridge normal
    """
    if method not in ("centroid", "gaussian", "ridge"):
        raise ValueError(f"Unknown laser-line extraction method: {method}")

    sig, raw_ch = _extract_signal(img_bgr_or_gray, channel)
    if orientation == "horizontal":
        sig = sig.T
        raw_ch = raw_ch.T

    smooth = cv2.GaussianBlur(sig, (5, 5), 1.0)
    h, w = smooth.shape
    peak_idx = np.argmax(smooth, axis=1)
    peak_val = smooth[np.arange(h), peak_idx]
    raw_peak = raw_ch[np.arange(h), peak_idx]

    sat_mask = raw_peak >= saturation_limit
    valid_rows = np.where((peak_val >= min_peak) & (~sat_mask if reject_saturated else True))[0]

    if method == "ridge":
        gx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3) / 8.0
        gxx = cv2.Sobel(gx, cv2.CV_64F, 1, 0, ksize=3) / 8.0
        gxy = cv2.Sobel(gx, cv2.CV_64F, 0, 1, ksize=3) / 8.0
        gyy = cv2.Sobel(gy, cv2.CV_64F, 0, 1, ksize=3) / 8.0

    pts = []
    for y in valid_rows:
        x0 = int(peak_idx[y])
        if method == "centroid":
            lo = max(0, x0 - half_window)
            hi = min(w, x0 + half_window + 1)
            patch = smooth[y, lo:hi]
            bg = float(np.min(patch))
            weights = np.maximum(patch - bg, 0.0)
            wsum = float(np.sum(weights))
            if wsum <= 1e-6:
                continue
            xs = np.arange(lo, hi, dtype=np.float64)
            x_sub = float(np.sum(xs * weights) / wsum)
            y_sub = float(y)
        elif method == "gaussian":
            if x0 <= 0 or x0 >= w - 1:
                continue
            y_l = max(float(smooth[y, x0 - 1]), 1e-3)
            y_c = max(float(smooth[y, x0]), 1e-3)
            y_r = max(float(smooth[y, x0 + 1]), 1e-3)
            l_l, l_c, l_r = np.log(y_l), np.log(y_c), np.log(y_r)
            denom = 2.0 * (l_l - 2.0 * l_c + l_r)
            if abs(denom) < 1e-9 or denom > 0.0:
                x_sub = float(x0)
            else:
                delta = float(np.clip((l_l - l_r) / denom, -0.75, 0.75))
                x_sub = float(x0) + delta
            y_sub = float(y)
        else:
            H = np.array([[gxx[y, x0], gxy[y, x0]], [gxy[y, x0], gyy[y, x0]]], dtype=np.float64)
            eigvals, eigvecs = np.linalg.eigh(H)
            idx_min = int(np.argmin(eigvals))
            lam = float(eigvals[idx_min])
            if lam >= -1e-6:
                continue
            nx, ny = float(eigvecs[0, idx_min]), float(eigvecs[1, idx_min])
            g_vec = np.array([gx[y, x0], gy[y, x0]], dtype=np.float64)
            n_vec = np.array([nx, ny], dtype=np.float64)
            t_off = -float(np.dot(g_vec, n_vec)) / lam
            dx, dy = t_off * nx, t_off * ny
            if strict_ridge_bounds and (abs(dx) > 0.55 or abs(dy) > 0.55):
                continue
            x_sub = float(x0) + dx
            y_sub = float(y) + dy

        pts.append((x_sub, y_sub) if orientation == "vertical" else (y_sub, x_sub))

    pts_arr = np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)
    return pts_arr, {
        "method": method,
        "total_scanlines": int(h),
        "extracted_points": int(len(pts_arr)),
        "saturated_scanlines": int(np.sum(sat_mask & (peak_val >= min_peak))),
        "mean_peak_intensity": round(float(np.mean(peak_val[valid_rows])) if len(valid_rows) else 0.0, 2),
    }


def fit_laser_plane_ransac(
    pts_3d_mm: np.ndarray,
    iters: int = 300,
    inlier_thresh_mm: float = 1.5,
    seed: int = 42,
) -> LaserPlaneModel:
    """Fit a laser plane ``a*X + b*Y + c*Z + d = 0`` to 3D points (mm) via RANSAC + SVD."""
    pts = np.asarray(pts_3d_mm, dtype=np.float64)
    if len(pts) < 3:
        raise ValueError("Need at least 3 3D points to fit laser plane")
    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(len(pts), dtype=bool)
    n_pts = len(pts)

    for _ in range(iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = pts[idx]
        n = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(n))
        if norm < 1e-9:
            continue
        n /= norm
        d = -float(np.dot(n, p0))
        inl = np.abs(pts @ n + d) <= inlier_thresh_mm
        if int(np.sum(inl)) > int(np.sum(best_inliers)):
            best_inliers = inl

    inlier_pts = pts[best_inliers] if int(np.sum(best_inliers)) >= 3 else pts
    centroid = np.mean(inlier_pts, axis=0)
    _, _, vt = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
    normal = vt[-1]
    normal /= np.linalg.norm(normal)
    if normal[2] < 0:
        normal = -normal
    d = -float(np.dot(normal, centroid))
    res = np.abs(inlier_pts @ normal + d)
    return LaserPlaneModel(
        normal=normal,
        d_mm=d,
        inlier_count=int(len(inlier_pts)),
        rmse_mm=float(np.sqrt(np.mean(res ** 2))),
    )


def fit_laser_plane_robust(
    pts_3d_mm: np.ndarray,
    method: str = "ransac",
    iters: int = 300,
    inlier_thresh_mm: float = 1.5,
    huber_delta_mm: float = 1.5,
    seed: int = 42,
) -> LaserPlaneModel:
    """Fit a laser plane ``a*X + b*Y + c*Z + d = 0`` using RANSAC+SVD, Huber IRLS, or LMedS."""
    pts = np.asarray(pts_3d_mm, dtype=np.float64)
    if len(pts) < 3:
        raise ValueError("Need at least 3 3D points to fit laser plane")
    if method == "ransac":
        return fit_laser_plane_ransac(pts, iters=iters, inlier_thresh_mm=inlier_thresh_mm, seed=seed)

    rng = np.random.default_rng(seed)
    n_pts = len(pts)

    if method == "lmeds":
        best_med = float("inf")
        best_n, best_d = np.array([0.0, 0.0, 1.0]), 0.0
        for _ in range(iters):
            idx = rng.choice(n_pts, size=3, replace=False)
            p0, p1, p2 = pts[idx]
            n = np.cross(p1 - p0, p2 - p0)
            nm = float(np.linalg.norm(n))
            if nm < 1e-9:
                continue
            n /= nm
            d = -float(np.dot(n, p0))
            med = float(np.median(np.abs(pts @ n + d)))
            if med < best_med:
                best_med = med
                best_n, best_d = n, d
        dist = np.abs(pts @ best_n + best_d)
        inl = dist <= max(2.5 * best_med, inlier_thresh_mm)
        inlier_pts = pts[inl] if int(np.sum(inl)) >= 3 else pts
        centroid = np.mean(inlier_pts, axis=0)
        _, _, vt = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
        normal = vt[-1]
        normal /= np.linalg.norm(normal)
        if normal[2] < 0:
            normal = -normal
        d = -float(np.dot(normal, centroid))
        res = np.abs(inlier_pts @ normal + d)
        return LaserPlaneModel(
            normal=normal,
            d_mm=d,
            inlier_count=int(len(inlier_pts)),
            rmse_mm=float(np.sqrt(np.mean(res ** 2))),
        )

    if method == "huber":
        init = fit_laser_plane_ransac(pts, iters=iters, inlier_thresh_mm=inlier_thresh_mm * 2.0, seed=seed)
        normal, d = init.normal.copy(), float(init.d_mm)
        for _ in range(15):
            r = np.abs(pts @ normal + d)
            w = np.where(r <= huber_delta_mm, 1.0, huber_delta_mm / np.maximum(r, 1e-9))
            w_sum = float(np.sum(w))
            centroid = np.sum(pts * w[:, None], axis=0) / max(w_sum, 1e-9)
            centered = (pts - centroid) * np.sqrt(w)[:, None]
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            normal = vt[-1]
            normal /= np.linalg.norm(normal)
            if normal[2] < 0:
                normal = -normal
            d = -float(np.dot(normal, centroid))
        inl = np.abs(pts @ normal + d) <= inlier_thresh_mm
        inlier_pts = pts[inl] if int(np.sum(inl)) >= 3 else pts
        res = np.abs(inlier_pts @ normal + d)
        return LaserPlaneModel(
            normal=normal,
            d_mm=d,
            inlier_count=int(len(inlier_pts)),
            rmse_mm=float(np.sqrt(np.mean(res ** 2))),
        )

    raise ValueError(f"Unknown plane fit method: {method}")
