"""Lightweight, zero-dependency STL (binary/ASCII) and PLY (ASCII/binary-LE) readers."""

from __future__ import annotations

from pathlib import Path
import struct

import numpy as np


def load_stl_triangles(path: str | Path) -> np.ndarray:
    """Load triangles from a binary or ASCII STL file as an ``(M, 3, 3)`` float64 array."""
    p = Path(path)
    raw = p.read_bytes()
    if len(raw) < 15:
        raise ValueError(f"STL file too small: {p}")

    # Binary STL check: 80-byte header + uint32 face_count + 50 bytes per triangle
    if len(raw) >= 84:
        n_tris = struct.unpack_from("<I", raw, 80)[0]
        if 84 + n_tris * 50 == len(raw) and n_tris > 0:
            dtype = np.dtype(
                [
                    ("normal", "<f4", (3,)),
                    ("v0", "<f4", (3,)),
                    ("v1", "<f4", (3,)),
                    ("v2", "<f4", (3,)),
                    ("attr", "<u2"),
                ]
            )
            records = np.frombuffer(raw, dtype=dtype, count=n_tris, offset=84)
            tris = np.stack([records["v0"], records["v1"], records["v2"]], axis=1)
            return np.ascontiguousarray(tris, dtype=np.float64)

    # ASCII STL fallback
    text = raw.decode("utf-8", errors="strict")
    verts: list[tuple[float, float, float]] = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) == 4 and parts[0].lower() == "vertex":
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    if len(verts) < 3 or len(verts) % 3 != 0:
        raise ValueError(f"Could not parse valid triangles from STL file: {p}")
    return np.ascontiguousarray(np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3))


_PLY_TYPE_MAP: dict[str, tuple[str, int]] = {
    "char": ("b", 1),
    "int8": ("b", 1),
    "uchar": ("B", 1),
    "uint8": ("B", 1),
    "short": ("h", 2),
    "int16": ("h", 2),
    "ushort": ("H", 2),
    "uint16": ("H", 2),
    "int": ("i", 4),
    "int32": ("i", 4),
    "uint": ("I", 4),
    "uint32": ("I", 4),
    "float": ("f", 4),
    "float32": ("f", 4),
    "double": ("d", 8),
    "float64": ("d", 8),
}


def load_ply_points(path: str | Path) -> np.ndarray:
    """Load vertex ``(x, y, z)`` coordinates from an ASCII or binary_little_endian PLY file."""
    p = Path(path)
    raw = p.read_bytes()
    end_marker = b"end_header"
    marker_idx = raw.find(end_marker)
    if marker_idx < 0:
        raise ValueError(f"Missing PLY end_header: {p}")
    newline_idx = raw.find(b"\n", marker_idx)
    if newline_idx < 0:
        raise ValueError(f"Malformed PLY header: {p}")

    header_lines = raw[:newline_idx].decode("ascii", errors="strict").splitlines()
    body = raw[newline_idx + 1 :]

    fmt = ""
    n_verts = 0
    in_vertex = False
    props: list[tuple[str, str]] = []
    for line in header_lines:
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] == "format" and len(parts) >= 2:
            fmt = parts[1]
        elif parts[0] == "element" and len(parts) >= 3:
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                n_verts = int(parts[2])
        elif parts[0] == "property" and in_vertex:
            if len(parts) >= 3 and parts[1] != "list":
                props.append((parts[2], parts[1]))

    names = [name for name, _ in props]
    if not all(k in names for k in ("x", "y", "z")):
        raise ValueError(f"PLY vertex element must define x, y, z properties: {p}")
    ix, iy, iz = names.index("x"), names.index("y"), names.index("z")

    if fmt == "ascii":
        rows = []
        for line in body.decode("ascii", errors="strict").splitlines():
            line = line.strip()
            if not line:
                continue
            vals = line.split()
            rows.append((float(vals[ix]), float(vals[iy]), float(vals[iz])))
            if len(rows) >= n_verts:
                break
        return np.ascontiguousarray(np.asarray(rows, dtype=np.float64))

    if fmt == "binary_little_endian":
        dtype_fields = []
        for name, ptype in props:
            if ptype not in _PLY_TYPE_MAP:
                raise ValueError(f"Unsupported PLY property type '{ptype}' in {p}")
            code, _ = _PLY_TYPE_MAP[ptype]
            dtype_fields.append((name, f"<{code}"))
        v_dtype = np.dtype(dtype_fields)
        arr = np.frombuffer(body, dtype=v_dtype, count=n_verts)
        pts = np.column_stack([arr["x"], arr["y"], arr["z"]])
        return np.ascontiguousarray(pts, dtype=np.float64)

    raise ValueError(f"Unsupported PLY format '{fmt}' in {p}")


def load_points(path: str | Path) -> np.ndarray:
    """Load 3D points from a ``.ply`` file or unique vertices of an ``.stl`` file."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".ply":
        return load_ply_points(p)
    if ext == ".stl":
        tris = load_stl_triangles(p)
        return np.ascontiguousarray(tris.reshape(-1, 3), dtype=np.float64)
    raise ValueError(f"Unsupported point file extension '{ext}' (expected .ply or .stl)")
