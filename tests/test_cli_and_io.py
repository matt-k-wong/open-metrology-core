"""Tests for STL/PLY readers and the open-metrology CLI."""

from __future__ import annotations

import json
from pathlib import Path
import struct

import cv2
import numpy as np

from open_metrology_core.cli import main
from open_metrology_core.io import load_ply_points, load_stl_triangles


def _write_binary_stl(path: Path, tris: np.ndarray) -> None:
    header = b"open-metrology-core test".ljust(80, b"\x00")
    chunks = [header, struct.pack("<I", len(tris))]
    for t in tris:
        v0, v1, v2 = t
        n = np.cross(v1 - v0, v2 - v0)
        nl = np.linalg.norm(n)
        n = n / nl if nl > 0 else np.array([0.0, 0.0, 1.0])
        chunks.append(struct.pack("<12fH", *n, *v0, *v1, *v2, 0))
    path.write_bytes(b"".join(chunks))


def _write_ascii_stl(path: Path, tris: np.ndarray) -> None:
    lines = ["solid test"]
    for t in tris:
        lines.append("  facet normal 0 0 1")
        lines.append("    outer loop")
        for v in t:
            lines.append(f"      vertex {v[0]} {v[1]} {v[2]}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid test")
    path.write_text("\n".join(lines) + "\n")


def _write_ascii_ply(path: Path, pts: np.ndarray) -> None:
    header = (
        "ply\nformat ascii 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "end_header\n"
    )
    body = "\n".join(f"{p[0]} {p[1]} {p[2]}" for p in pts) + "\n"
    path.write_text(header + body)


def _write_binary_ply(path: Path, pts: np.ndarray) -> None:
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "end_header\n"
    ).encode("ascii")
    body = np.ascontiguousarray(pts, dtype="<f4").tobytes()
    path.write_bytes(header + body)


def _unit_cube_tris() -> np.ndarray:
    v = np.array(
        [
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int32,
    )
    return v[faces]


def test_stl_and_ply_roundtrip(tmp_path: Path):
    tris = _unit_cube_tris()
    bin_stl = tmp_path / "cube_bin.stl"
    asc_stl = tmp_path / "cube_asc.stl"
    _write_binary_stl(bin_stl, tris)
    _write_ascii_stl(asc_stl, tris)

    np.testing.assert_allclose(load_stl_triangles(bin_stl), tris, atol=1e-6)
    np.testing.assert_allclose(load_stl_triangles(asc_stl), tris, atol=1e-6)

    pts = np.array([[0.5, 0.5, 1.25], [0.5, 0.5, 0.80]], dtype=np.float64)
    asc_ply = tmp_path / "pts_asc.ply"
    bin_ply = tmp_path / "pts_bin.ply"
    _write_ascii_ply(asc_ply, pts)
    _write_binary_ply(bin_ply, pts)

    np.testing.assert_allclose(load_ply_points(asc_ply), pts, atol=1e-6)
    np.testing.assert_allclose(load_ply_points(bin_ply), pts, atol=1e-6)


def test_cli_mesh_diff_json(tmp_path: Path, capsys):
    ref = tmp_path / "ref.stl"
    scan = tmp_path / "scan.ply"
    _write_binary_stl(ref, _unit_cube_tris())
    pts = np.array([[0.5, 0.5, 1.25], [0.5, 0.5, 0.80], [0.5, 0.5, 1.00]], dtype=np.float64)
    _write_binary_ply(scan, pts)

    rc = main(["mesh-diff", str(scan), str(ref), "--tolerance", "0.22", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["query_points"] == 3
    assert out["reference_triangles"] == 12
    assert abs(out["median_abs"] - 0.20) < 1e-5
    assert abs(out["within_tolerance_pct"] - 66.667) < 0.01


def test_cli_laser_line_csv(tmp_path: Path, capsys):
    h, w = 120, 160
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    x_true = 75.3 + 0.05 * yy
    img = np.clip(210.0 * np.exp(-0.5 * ((xx - x_true) / 1.4) ** 2) + 10.0, 0, 255).astype(np.uint8)
    img_path = tmp_path / "stripe.png"
    csv_path = tmp_path / "stripe.csv"
    cv2.imwrite(str(img_path), img)

    rc = main(["laser-line", str(img_path), "--channel", "gray", "--method", "gaussian", "--out", str(csv_path), "--json"])
    assert rc == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["extracted_points"] > 100
    assert csv_path.is_file()
    lines = csv_path.read_text().splitlines()
    assert lines[0] == "u_px,v_px"
    assert len(lines) == stats["extracted_points"] + 1
