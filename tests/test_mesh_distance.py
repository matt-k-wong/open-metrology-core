"""Tests for the C++17 BVH signed mesh distance engine via Python ctypes."""

from __future__ import annotations

import numpy as np
import pytest

from open_metrology_core import compute_face_normals, nearest_mesh_distance


def _unit_cube_mesh() -> np.ndarray:
    """Return 12 outward-wound triangles forming [0, 1]^3."""
    v = np.array(
        [
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -z
            [4, 5, 6], [4, 6, 7],  # +z
            [0, 1, 5], [0, 5, 4],  # -y
            [2, 3, 7], [2, 7, 6],  # +y
            [0, 4, 7], [0, 7, 3],  # -x
            [1, 2, 6], [1, 6, 5],  # +x
        ],
        dtype=np.int32,
    )
    return v[faces]


def test_unit_cube_signed_and_unsigned_distances():
    tris = _unit_cube_mesh()
    nrms = compute_face_normals(tris)
    pts = np.array(
        [
            [0.5, 0.5, 1.25],   # outside +z face by 0.25
            [0.5, 0.5, 0.80],   # inside near +z face by -0.20
            [2.0, 2.0, 2.0],    # outside corner (1,1,1) by sqrt(3)
            [0.5, 0.5, 0.0],    # on -z face
        ],
        dtype=np.float64,
    )
    res = nearest_mesh_distance(tris, pts, face_normals=nrms)

    np.testing.assert_allclose(res.distances, [0.25, 0.20, np.sqrt(3.0), 0.0], atol=1e-12)
    np.testing.assert_allclose(res.signed_distances, [0.25, -0.20, np.sqrt(3.0), 0.0], atol=1e-12)
    assert not np.any(res.ambiguous[:3])


def test_degenerate_triangle_and_empty_queries():
    tris = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]], dtype=np.float64)
    pts = np.array([[1.0, 0.0, 4.0], [5.0, 0.0, 0.0]], dtype=np.float64)
    res = nearest_mesh_distance(tris, pts)
    np.testing.assert_allclose(res.distances, [4.0, 3.0], atol=1e-12)

    empty = nearest_mesh_distance(tris, np.zeros((0, 3), dtype=np.float64))
    assert len(empty.distances) == 0
    assert len(empty.triangle_ids) == 0


def test_invalid_inputs_raise():
    tris = _unit_cube_mesh()
    with pytest.raises(ValueError):
        nearest_mesh_distance(np.zeros((0, 3, 3)), np.zeros((1, 3)))
    with pytest.raises(ValueError):
        nearest_mesh_distance(tris, np.zeros((4, 2)))

    bad_tris = tris.copy()
    bad_tris[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        nearest_mesh_distance(bad_tris, np.zeros((1, 3)))
    with pytest.raises(ValueError):
        nearest_mesh_distance(tris, np.array([[np.inf, 0.0, 0.0]]))
