"""Hardware-independent 3D geometry, registration, volumetric fusion, and optical triangulation primitives."""

from .fusion import (
    evaluate_reconstruction_vs_reference,
    normal_splat_tsdf_surface_nets,
    robust_consensus_fusion,
    voxel_grid_fusion,
)
from .io import (
    load_ply_points,
    load_points,
    load_stl_triangles,
)
from .laser_triangulation import (
    LaserPlaneModel,
    extract_subpixel_laser_line,
    fit_laser_plane_ransac,
    fit_laser_plane_robust,
)
from .mesh_distance import (
    MeshDistanceResult,
    compute_face_normals,
    nearest_mesh_distance,
)
from .registration import (
    icp_point_to_plane,
    icp_point_to_point,
    multiscale_icp,
    optimize_pose_graph,
    pose_error,
    se3_from_twist,
    transform_points,
    twist_from_se3,
)

__all__ = [
    "LaserPlaneModel",
    "MeshDistanceResult",
    "compute_face_normals",
    "evaluate_reconstruction_vs_reference",
    "extract_subpixel_laser_line",
    "fit_laser_plane_ransac",
    "fit_laser_plane_robust",
    "icp_point_to_plane",
    "icp_point_to_point",
    "load_ply_points",
    "load_points",
    "load_stl_triangles",
    "multiscale_icp",
    "nearest_mesh_distance",
    "normal_splat_tsdf_surface_nets",
    "optimize_pose_graph",
    "pose_error",
    "robust_consensus_fusion",
    "se3_from_twist",
    "transform_points",
    "twist_from_se3",
    "voxel_grid_fusion",
]
