"""Command-line interface for open-metrology-core."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from .io import load_points, load_stl_triangles
from .laser_triangulation import extract_subpixel_laser_line
from .mesh_distance import compute_face_normals, nearest_mesh_distance
from .registration import icp_point_to_point, transform_points


def _cmd_mesh_diff(args: argparse.Namespace) -> int:
    scan_pts = load_points(args.scan)
    ref_tris = load_stl_triangles(args.reference)
    ref_nrms = compute_face_normals(ref_tris)

    if args.icp:
        ref_verts = np.unique(ref_tris.reshape(-1, 3), axis=0)
        T = icp_point_to_point(
            scan_pts,
            ref_verts,
            max_iter=args.icp_iters,
            max_corr_dist=args.icp_max_dist,
        )
        scan_pts = transform_points(scan_pts, T)

    res = nearest_mesh_distance(ref_tris, scan_pts, face_normals=ref_nrms)
    d = res.distances
    sd = res.signed_distances
    tol = float(args.tolerance)

    summary = {
        "scan_file": str(args.scan),
        "reference_file": str(args.reference),
        "query_points": int(len(d)),
        "reference_triangles": int(len(ref_tris)),
        "icp_aligned": bool(args.icp),
        "tolerance": tol,
        "rmse": round(float(np.sqrt(np.mean(d**2))), 6) if len(d) else 0.0,
        "mean_abs": round(float(np.mean(d)), 6) if len(d) else 0.0,
        "median_abs": round(float(np.median(d)), 6) if len(d) else 0.0,
        "p90": round(float(np.percentile(d, 90)), 6) if len(d) else 0.0,
        "p95": round(float(np.percentile(d, 95)), 6) if len(d) else 0.0,
        "p99": round(float(np.percentile(d, 99)), 6) if len(d) else 0.0,
        "max": round(float(np.max(d)), 6) if len(d) else 0.0,
        "signed_mean": round(float(np.mean(sd)), 6) if len(sd) else 0.0,
        "within_tolerance_pct": round(100.0 * float(np.mean(d <= tol)), 3) if len(d) else 0.0,
        "ambiguous_sign_points": int(np.sum(res.ambiguous)),
    }

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Scan:       {summary['scan_file']} ({summary['query_points']:,} points)")
        print(f"Reference:  {summary['reference_file']} ({summary['reference_triangles']:,} triangles)")
        if summary["icp_aligned"]:
            print("Alignment:  Point-to-Point ICP applied")
        print("-" * 52)
        print(f"RMSE:               {summary['rmse']:.6f}")
        print(f"Median |err|:       {summary['median_abs']:.6f}")
        print(f"P95 / P99 / Max:    {summary['p95']:.6f} / {summary['p99']:.6f} / {summary['max']:.6f}")
        print(f"Signed mean:        {summary['signed_mean']:+.6f}")
        print(f"Within ±{tol:g}:        {summary['within_tolerance_pct']:.2f}%")
        print(f"Sign-ambiguous pts: {summary['ambiguous_sign_points']}")
    return 0


def _cmd_laser_line(args: argparse.Namespace) -> int:
    img = cv2.imread(str(args.image), cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"Error: could not read image '{args.image}'", file=sys.stderr)
        return 1

    pts, stats = extract_subpixel_laser_line(
        img,
        channel=args.channel,
        orientation=args.orientation,
        min_peak=args.min_peak,
        method=args.method,
        reject_saturated=args.reject_saturated,
    )

    if args.out:
        out_path = Path(args.out)
        with out_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["u_px", "v_px"])
            for u, v in pts:
                writer.writerow([f"{u:.6f}", f"{v:.6f}"])

    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        print(f"Image:      {args.image}")
        print(f"Method:     {stats['method']} ({args.orientation}, channel={args.channel})")
        print(f"Extracted:  {stats['extracted_points']} / {stats['total_scanlines']} scanlines")
        print(f"Saturated:  {stats['saturated_scanlines']} scanlines")
        print(f"Mean peak:  {stats['mean_peak_intensity']:.2f}")
        if args.out:
            print(f"Saved CSV:  {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="open-metrology",
        description="Hardware-independent 3D mesh metrology and optical triangulation CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_diff = sub.add_parser(
        "mesh-diff",
        help="Compute exact C++17 BVH signed/unsigned deviations of a scan (.ply/.stl) against a reference .stl mesh.",
    )
    p_diff.add_argument("scan", type=Path, help="Input scan point cloud (.ply) or mesh (.stl).")
    p_diff.add_argument("reference", type=Path, help="Reference triangle mesh (.stl, binary or ASCII).")
    p_diff.add_argument("--icp", action="store_true", help="Pre-align scan to reference vertices via Point-to-Point ICP.")
    p_diff.add_argument("--icp-iters", type=int, default=40, help="Max ICP iterations (default: 40).")
    p_diff.add_argument("--icp-max-dist", type=float, default=15.0, help="Max ICP correspondence distance (default: 15.0).")
    p_diff.add_argument("--tolerance", type=float, default=0.5, help="In-tolerance threshold for coverage %% (default: 0.5).")
    p_diff.add_argument("--json", action="store_true", help="Output metrics as JSON.")
    p_diff.set_defaults(func=_cmd_mesh_diff)

    p_laser = sub.add_parser(
        "laser-line",
        help="Extract subpixel laser-stripe centerlines from a camera image.",
    )
    p_laser.add_argument("image", type=Path, help="Input camera image (.png, .jpg, .bmp, .tif).")
    p_laser.add_argument("--channel", choices=("red", "green", "blue", "gray"), default="red")
    p_laser.add_argument("--orientation", choices=("vertical", "horizontal"), default="vertical")
    p_laser.add_argument("--method", choices=("centroid", "gaussian", "ridge"), default="gaussian")
    p_laser.add_argument("--min-peak", type=float, default=40.0, help="Minimum peak intensity (default: 40.0).")
    p_laser.add_argument("--reject-saturated", action="store_true", help="Reject saturated scanlines.")
    p_laser.add_argument("--out", type=Path, default=None, help="Optional output CSV path for (u_px, v_px) coordinates.")
    p_laser.add_argument("--json", action="store_true", help="Output stats as JSON.")
    p_laser.set_defaults(func=_cmd_laser_line)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
