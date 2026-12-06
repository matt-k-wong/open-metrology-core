# open-metrology-core

[![CI](https://github.com/matt-k-wong/open-metrology-core/actions/workflows/ci.yml/badge.svg)](https://github.com/matt-k-wong/open-metrology-core/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Hardware-independent **3D geometry, rigid registration, volumetric fusion, and optical laser-triangulation primitives** written from scratch in **C++17** and **Python** (NumPy / SciPy / OpenCV).

Designed for reproducible offline metrology, spatial verification, and optical sensor prototyping without black-box vendor SDK dependencies.

![open-metrology-core Architecture & Benchmarks](docs/figures/pipeline-overview.svg)

---

## Architecture

```
open-metrology-core/
├── cpp/
│   ├── bounded_nearest.hpp          # C ABI for exact BVH mesh-distance queries
│   ├── bounded_nearest.cpp          # Zero-dependency C++17 median-split AABB BVH
│   └── test_bounded_nearest.cpp     # O(N*M) brute-force equivalence & edge-case suite
├── src/open_metrology_core/
│   ├── cli.py                       # `open-metrology` CLI (`mesh-diff`, `laser-line`)
│   ├── io.py                        # Zero-dependency binary/ASCII STL & PLY readers
│   ├── mesh_distance.py             # ctypes bridge to libbounded_nearest
│   ├── registration.py              # SE(3) twists, robust ICP, multiscale ICP, pose-graph opt
│   ├── fusion.py                    # Voxel/surfel fusion, MAD consensus, TSDF + Surface Nets
│   └── laser_triangulation.py       # Subpixel stripe extraction, RANSAC/Huber/LMedS plane fit
├── tests/                           # Deterministic synthetic pytest suite (zero downloads)
└── benchmarks/
    └── run_benchmarks.py            # Reproducible timing & accuracy harness
```

### Core Primitives

1. **Exact BVH-Accelerated Signed Mesh Distance (`cpp/bounded_nearest.cpp`, `mesh_distance.py`)**
   - Zero-dependency C++17 AABB bounding-volume hierarchy with nearest-child traversal and `tie_margin`-aware sign-ambiguity detection across triangle creases.
   - Scale-invariant non-degeneracy check ($\sin^2\theta = \det / (\|ab\|^2 \|ac\|^2) > 10^{-12}$) prevents floating-point cancellation on sliver/collinear triangles and falls back cleanly to exact edge/vertex distance.
   - Verified against exact $O(N \cdot M)$ brute force to `< 1e-12` in `cpp/test_bounded_nearest.cpp`.

2. **SE(3) Registration & Pose-Graph Optimization (`registration.py`)**
   - MAD-trimmed Point-to-Point SVD ICP and Huber-weighted linearized Gauss-Newton Point-to-Plane ICP on $\mathrm{SE}(3)$.
   - Deterministic coarse-to-fine `multiscale_icp` (avoids stride-slicing aliasing on ordered depth grids).
   - Non-linear $\mathrm{SE}(3)$ pose-graph optimization supporting Levenberg–Marquardt and redescending Cauchy M-estimation (`robust=True`) for false loop-closure rejection.

3. **Volumetric Fusion & Surface Reconstruction (`fusion.py`)**
   - Uniform and confidence-weighted voxel-grid surfel fusion.
   - Multi-observation MAD normal-projection consensus fusion (filters singleton outlier voxels before gating so isolated spikes cannot self-validate).
   - Vectorized normal-splat TSDF accumulation with optional sensor-origin normal orientation and dual Surface Nets triangle extraction.

4. **Subpixel Laser-Plane Triangulation (`laser_triangulation.py`)**
   - Three subpixel stripe centerlines: background-subtracted intensity centroid, 3-point log-quadratic Gaussian peak fit, and Steger 2nd-derivative Hessian ridge localization.
   - Robust 3D laser-plane calibration (`ransac`, `huber` IRLS, `lmeds`) and lens-distortion-aware ray-plane intersection via `cv2.undistortPoints`.

---

## Quick Start

Requires a C++17 compiler (`clang++` or `g++`) and Python 3.10+ (`numpy`, `scipy`, `opencv-python-headless`, `pytest`).

```bash
# Install Python dependencies (editable)
pip install -e ".[dev]"

# Build C++17 shared library (-O3 -Wall -Wextra -Werror -pedantic) and run all C++ + Python tests
make test

# Run the reproducible synthetic benchmark suite
make bench
```

### CLI Usage

```bash
# Compare a 3D scan (.ply or .stl) against a reference CAD mesh (.stl) using the C++17 BVH engine
open-metrology mesh-diff scan.ply reference.stl --icp --tolerance 0.25

# Machine-readable JSON output for automated QA / CI pipelines
open-metrology mesh-diff scan.ply reference.stl --json

# Extract subpixel laser-stripe centerlines from a camera image to CSV
open-metrology laser-line frame.png --channel red --method gaussian --out stripe.csv
```

---

## Verified Synthetic Benchmarks

Measured via `make bench` (Apple Silicon, Python 3.11.9, `-O3` C++17):

| Primitive | Workload | Runtime | Accuracy / Output |
|---|---|---:|---|
| **C++17 BVH Mesh Distance** | 20,000 queries vs. 4,000 triangles | `12.65 ms` | `1.58M queries/s`, exact `< 1e-12` vs. brute force |
| **Point-to-Point → Point-to-Plane ICP** | 3,000 pts, `0.05 mm` noise | `54.55 ms` | `0.0032 mm` translation err, `0.011°` rotation err |
| **MAD Consensus Fusion** | 5,000 pts + 6% `+3.0 mm` spikes | `3.32 ms` | `0.2587 mm` pred-to-ref RMS |
| **TSDF + Surface Nets** | 5,000-pt sphere (`1.0 mm` voxel) | `6.11 ms` | `5,663` vertices, `520` triangles |
| **Subpixel Laser Extraction** | Tilted synthetic Gaussian stripe | — | `0.0011 px` (Gaussian), `0.0066 px` (centroid), `0.0538 px` (Steger ridge) |
| **Distortion-Aware Triangulation** | 200 pts, radial/tangential distortion | — | `< 1e-6 mm` 3D RMSE |

---

## License

MIT — see [LICENSE](LICENSE).
