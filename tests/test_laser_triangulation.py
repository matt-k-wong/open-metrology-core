"""Tests for subpixel laser-stripe extraction, robust plane fitting, and distortion-aware triangulation."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from open_metrology_core import (
    LaserPlaneModel,
    extract_subpixel_laser_line,
    fit_laser_plane_robust,
)


def _synthetic_laser_image(
    h: int = 240,
    w: int = 320,
    x_center_fn=lambda y: 150.25 + 0.08 * y,
    sigma: float = 1.4,
    peak: float = 210.0,
) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    x_true = np.array([x_center_fn(y) for y in range(h)], dtype=np.float64)
    profile = peak * np.exp(-0.5 * ((xx - x_true[:, None]) / sigma) ** 2)
    img_gray = np.clip(profile + 12.0, 0, 255).astype(np.uint8)
    return img_gray, x_true


@pytest.mark.parametrize("method", ["centroid", "gaussian", "ridge"])
def test_subpixel_laser_line_accuracy(method: str):
    img, x_true = _synthetic_laser_image()
    pts, stats = extract_subpixel_laser_line(img, orientation="vertical", min_peak=40.0, method=method)
    assert stats["extracted_points"] > 200
    # Exclude top/bottom 4 border scanlines affected by blur/Sobel padding
    interior = (pts[:, 1] >= 4) & (pts[:, 1] <= 235)
    p = pts[interior]
    expected_x = np.interp(p[:, 1], np.arange(len(x_true)), x_true)
    rmse = float(np.sqrt(np.mean((p[:, 0] - expected_x) ** 2)))
    assert rmse < 0.08


@pytest.mark.parametrize("method", ["ransac", "huber", "lmeds"])
def test_robust_laser_plane_fitting_under_outliers(method: str):
    rng = np.random.default_rng(101)
    n_true = np.array([0.45, -0.12, np.sqrt(1.0 - 0.45**2 - 0.12**2)])
    d_true = -280.0

    # Generate 200 inliers on the plane + 50 gross outliers
    xy = rng.uniform(-80.0, 80.0, size=(200, 2))
    z = -(n_true[0] * xy[:, 0] + n_true[1] * xy[:, 1] + d_true) / n_true[2]
    inliers = np.column_stack([xy, z]) + rng.normal(0.0, 0.05, size=(200, 3))
    outliers = rng.uniform([-80.0, -80.0, 200.0], [80.0, 80.0, 420.0], size=(50, 3))
    pts = np.vstack([inliers, outliers])

    model = fit_laser_plane_robust(pts, method=method, iters=300, inlier_thresh_mm=1.0, seed=42)
    angle_deg = float(np.degrees(np.arccos(np.clip(abs(np.dot(model.normal, n_true)), 0.0, 1.0))))
    assert angle_deg < 0.15
    assert abs(model.d_mm - d_true) < 0.5
    assert model.rmse_mm < 0.15


def test_distortion_aware_ray_plane_intersection():
    K = np.array([[920.0, 0.0, 640.0], [0.0, 920.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([-0.18, 0.06, 0.001, -0.001, 0.0], dtype=np.float64)
    normal = np.array([0.35, 0.0, np.sqrt(1.0 - 0.35**2)], dtype=np.float64)
    d_mm = -320.0
    plane = LaserPlaneModel(normal=normal, d_mm=d_mm)

    rng = np.random.default_rng(77)
    xy = rng.uniform(-90.0, 90.0, size=(120, 2))
    z = -(normal[0] * xy[:, 0] + normal[1] * xy[:, 1] + d_mm) / normal[2]
    pts_3d_gt = np.column_stack([xy, z])

    uv_distorted, _ = cv2.projectPoints(
        pts_3d_gt.reshape(-1, 1, 3),
        np.zeros(3),
        np.zeros(3),
        K,
        dist,
    )
    uv = uv_distorted.reshape(-1, 2)

    pts_3d_rec = plane.intersect_rays(K, uv, dist=dist)
    pts_3d_pinhole = plane.intersect_rays(K, uv, dist=None)

    err_undist = float(np.sqrt(np.mean(np.sum((pts_3d_rec - pts_3d_gt) ** 2, axis=1))))
    err_pinhole = float(np.sqrt(np.mean(np.sum((pts_3d_pinhole - pts_3d_gt) ** 2, axis=1))))
    assert err_undist < 1e-3
    assert err_undist < 0.01 * err_pinhole


@pytest.mark.parametrize("method", ["ransac", "lmeds"])
def test_laser_plane_fitting_large_cloud_uses_economy_svd(method: str):
    rng = np.random.default_rng(102)
    n_true = np.array([0.0, 0.0, 1.0])
    d_true = -100.0
    xy = rng.uniform(-50.0, 50.0, size=(25_000, 2))
    z = np.full(len(xy), -d_true) + rng.normal(0.0, 0.02, size=len(xy))
    pts = np.column_stack([xy, z])

    model = fit_laser_plane_robust(pts, method=method, iters=30, inlier_thresh_mm=0.5, seed=7)
    assert abs(float(np.dot(model.normal, n_true))) > 0.9999
    assert abs(model.d_mm - d_true) < 0.1
