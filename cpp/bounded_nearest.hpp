#ifndef OPEN_METROLOGY_CORE_BOUNDED_NEAREST_HPP
#define OPEN_METROLOGY_CORE_BOUNDED_NEAREST_HPP

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Compute exact nearest-triangle queries on a triangle mesh using a median-split
 * AABB bounding volume hierarchy (BVH).
 *
 * Memory layout (contiguous double arrays):
 *   triangles        : face_count * 9 doubles  (v0x,v0y,v0z, v1x,v1y,v1z, v2x,v2y,v2z)
 *   normals          : face_count * 3 doubles  (unit outward face normals)
 *   points           : count * 3 doubles       (query points)
 *
 * Output buffers (any may be NULL if not needed):
 *   hits             : count ints              (index of nearest triangle)
 *   distances        : count doubles           (unsigned Euclidean distance)
 *   signed_distances : count doubles           (signed distance using nearest face normal)
 *   ambiguous        : count uint8_t           (1 if equidistant triangles disagree on sign)
 *
 * Return codes:
 *   0 : success
 *   1 : invalid arguments (e.g. face_count < 1, count < 0, or NULL required buffer)
 *   2 : internal runtime/allocation error
 */
int nearest_triangles(
    const double* triangles,
    const double* normals,
    int face_count,
    const double* points,
    int count,
    int* hits,
    double* distances,
    double* signed_distances,
    uint8_t* ambiguous
);

#ifdef __cplusplus
}
#endif

#endif  // OPEN_METROLOGY_CORE_BOUNDED_NEAREST_HPP
