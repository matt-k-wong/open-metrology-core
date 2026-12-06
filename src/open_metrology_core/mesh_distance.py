"""Python ctypes wrapper for the C++17 BVH-accelerated mesh distance engine."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np


@dataclass(frozen=True)
class MeshDistanceResult:
    """Exact nearest-triangle query outputs for a batch of 3D query points."""

    triangle_ids: np.ndarray       # shape (N,), int32
    distances: np.ndarray          # shape (N,), float64 (unsigned)
    signed_distances: np.ndarray   # shape (N,), float64
    ambiguous: np.ndarray          # shape (N,), bool


def _find_shared_library() -> Path:
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "cpp" / "build" / f"libbounded_nearest{ext}",
        Path(__file__).resolve().parent / f"libbounded_nearest{ext}",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Could not locate libbounded_nearest{ext}. Build it with `make lib` from the repository root."
    )


_LIB_CACHE: ctypes.CDLL | None = None


def _load_library() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is None:
        lib = ctypes.CDLL(str(_find_shared_library()))
        lib.nearest_triangles.argtypes = [
            ctypes.POINTER(ctypes.c_double),  # triangles
            ctypes.POINTER(ctypes.c_double),  # normals
            ctypes.c_int,                     # face_count
            ctypes.POINTER(ctypes.c_double),  # points
            ctypes.c_int,                     # count
            ctypes.POINTER(ctypes.c_int),     # hits
            ctypes.POINTER(ctypes.c_double),  # distances
            ctypes.POINTER(ctypes.c_double),  # signed_distances
            ctypes.POINTER(ctypes.c_uint8),   # ambiguous
        ]
        lib.nearest_triangles.restype = ctypes.c_int
        _LIB_CACHE = lib
    return _LIB_CACHE


def compute_face_normals(triangles: np.ndarray) -> np.ndarray:
    """Compute unit face normals for an (M, 3, 3) triangle array."""
    tris = np.ascontiguousarray(triangles, dtype=np.float64)
    if tris.ndim != 3 or tris.shape[1:] != (3, 3):
        raise ValueError(f"Expected triangles of shape (M, 3, 3), got {tris.shape}")
    ab = tris[:, 1] - tris[:, 0]
    ac = tris[:, 2] - tris[:, 0]
    n = np.cross(ab, ac)
    norms = np.linalg.norm(n, axis=1, keepdims=True)
    unit = np.divide(n, norms, out=np.zeros_like(n), where=norms > 1e-15)
    degenerate = (norms[:, 0] <= 1e-15)
    unit[degenerate] = np.array([0.0, 0.0, 1.0])
    return np.ascontiguousarray(unit, dtype=np.float64)


def nearest_mesh_distance(
    triangles: np.ndarray,
    points: np.ndarray,
    face_normals: np.ndarray | None = None,
) -> MeshDistanceResult:
    """Compute exact unsigned and signed distances from query points to a triangle mesh.

    Parameters
    ----------
    triangles : np.ndarray
        Array of shape ``(M, 3, 3)`` containing triangle vertex coordinates.
    points : np.ndarray
        Array of shape ``(N, 3)`` containing 3D query points.
    face_normals : np.ndarray | None
        Optional unit outward face normals of shape ``(M, 3)``. Computed via right-hand
        rule ``(v1 - v0) x (v2 - v0)`` if omitted.
    """
    tris = np.ascontiguousarray(triangles, dtype=np.float64)
    pts = np.ascontiguousarray(points, dtype=np.float64)
    if tris.ndim != 3 or tris.shape[1:] != (3, 3) or tris.shape[0] < 1:
        raise ValueError(f"Expected triangles of shape (M>=1, 3, 3), got {tris.shape}")
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected points of shape (N, 3), got {pts.shape}")

    nrms = compute_face_normals(tris) if face_normals is None else np.ascontiguousarray(face_normals, dtype=np.float64)
    if nrms.shape != (tris.shape[0], 3):
        raise ValueError(f"Expected face_normals of shape {(tris.shape[0], 3)}, got {nrms.shape}")
    if not (np.all(np.isfinite(tris)) and np.all(np.isfinite(pts)) and np.all(np.isfinite(nrms))):
        raise ValueError("triangles, points, and face_normals must contain only finite values")

    n_pts = pts.shape[0]
    hits = np.empty(n_pts, dtype=np.int32)
    dists = np.empty(n_pts, dtype=np.float64)
    sdists = np.empty(n_pts, dtype=np.float64)
    amb = np.empty(n_pts, dtype=np.uint8)

    lib = _load_library()
    rc = lib.nearest_triangles(
        tris.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        nrms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int(tris.shape[0]),
        pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n_pts > 0 else None,
        ctypes.c_int(n_pts),
        hits.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if n_pts > 0 else None,
        dists.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n_pts > 0 else None,
        sdists.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n_pts > 0 else None,
        amb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if n_pts > 0 else None,
    )
    if rc != 0:
        raise RuntimeError(f"nearest_triangles C++ call failed with exit code {rc}")

    return MeshDistanceResult(
        triangle_ids=hits,
        distances=dists,
        signed_distances=sdists,
        ambiguous=amb.astype(bool),
    )
