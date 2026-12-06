#include "bounded_nearest.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace {

using Vec = std::array<double, 3>;
using Tri = std::array<Vec, 3>;

constexpr double kTieMargin = 1e-12;

inline Vec sub(Vec a, Vec b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

inline Vec mul(Vec a, double s) {
    return {a[0] * s, a[1] * s, a[2] * s};
}

inline double dot(Vec a, Vec b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline Vec cross(Vec a, Vec b) {
    return {
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    };
}

inline Vec edge_vector(Vec p, Vec a, Vec b) {
    const Vec ab = sub(b, a);
    const Vec ap = sub(p, a);
    const double len_sq = dot(ab, ab);
    const double t = (len_sq == 0.0) ? 0.0 : std::clamp(dot(ap, ab) / len_sq, 0.0, 1.0);
    return sub(ap, mul(ab, t));
}

struct Hit {
    double distance;
    bool negative;
};

Hit point_triangle_distance(Vec p, const Tri& tri, Vec face_normal) {
    const auto& [a, b, c] = tri;
    const Vec ab = sub(b, a);
    const Vec ac = sub(c, a);
    const Vec ap = sub(p, a);
    const Vec n = cross(ab, ac);
    const double nlen = std::sqrt(dot(n, n));

    if (nlen > 0.0) {
        const Vec unit = mul(n, 1.0 / nlen);
        const double height = dot(ap, unit);
        const Vec offset = mul(unit, height);
        const Vec projected = sub(ap, offset);

        const double d00 = dot(ab, ab);
        const double d01 = dot(ab, ac);
        const double d11 = dot(ac, ac);
        const double den = d00 * d11 - d01 * d01;

        // Scale-invariant non-degeneracy check: sin^2(theta) = den / (d00 * d11) > 1e-12
        if (d00 > 0.0 && d11 > 0.0 && den > 1e-12 * d00 * d11) {
            const double d20 = dot(projected, ab);
            const double d21 = dot(projected, ac);
            const double v = (d11 * d20 - d01 * d21) / den;
            const double w = (d00 * d21 - d01 * d20) / den;
            if (v >= -kTieMargin && w >= -kTieMargin && (1.0 - v - w) >= -kTieMargin) {
                return {std::abs(height), dot(offset, face_normal) < 0.0};
            }
        }
    }

    Vec closest = edge_vector(p, a, b);
    double best_sq = dot(closest, closest);
    for (const Vec candidate : {edge_vector(p, b, c), edge_vector(p, c, a)}) {
        const double sq = dot(candidate, candidate);
        if (sq < best_sq) {
            best_sq = sq;
            closest = candidate;
        }
    }
    return {std::sqrt(best_sq), dot(closest, face_normal) < 0.0};
}

struct Node {
    Vec lo;
    Vec hi;
    int begin;
    int end;
    int left = -1;
    int right = -1;

    double lower_bound_squared(Vec p) const {
        Vec delta{};
        for (int axis = 0; axis < 3; ++axis) {
            delta[axis] = std::max({lo[axis] - p[axis], p[axis] - hi[axis], 0.0});
        }
        return dot(delta, delta);
    }
};

struct Nearest {
    double distance = std::numeric_limits<double>::infinity();
    int id = -1;
    bool negative = false;
    bool ambiguous = false;

    double bound_squared() const {
        if (!std::isfinite(distance)) {
            return std::numeric_limits<double>::infinity();
        }
        const double bound = distance + kTieMargin;
        return bound * bound;
    }

    void consider(Hit hit, int candidate) {
        if (hit.distance < distance - kTieMargin) {
            ambiguous = false;
        } else if (std::abs(hit.distance - distance) <= kTieMargin) {
            ambiguous = ambiguous || (hit.negative != negative);
        }
        if (hit.distance < distance) {
            distance = hit.distance;
            negative = hit.negative;
            id = candidate;
        }
    }
};

class BvhTree {
    std::vector<Tri> triangles;
    std::vector<Vec> normals;
    std::vector<int> order;
    std::vector<Vec> centers;
    std::vector<Node> nodes;

    int build(int begin, int end) {
        Vec lo = triangles[order[begin]][0];
        Vec hi = lo;
        for (int i = begin; i < end; ++i) {
            for (const Vec& v : triangles[order[i]]) {
                for (int axis = 0; axis < 3; ++axis) {
                    lo[axis] = std::min(lo[axis], v[axis]);
                    hi[axis] = std::max(hi[axis], v[axis]);
                }
            }
        }
        // Small AABB inflation covers barycentric edge tolerance during pruning.
        for (int axis = 0; axis < 3; ++axis) {
            const double pad = 1e-10 * (1.0 + hi[axis] - lo[axis]);
            lo[axis] -= pad;
            hi[axis] += pad;
        }

        const int id = static_cast<int>(nodes.size());
        nodes.push_back({lo, hi, begin, end, -1, -1});

        if (end - begin > 8) {
            int axis = 0;
            for (int a = 1; a < 3; ++a) {
                if (hi[a] - lo[a] > hi[axis] - lo[axis]) {
                    axis = a;
                }
            }
            const int middle = begin + (end - begin) / 2;
            std::nth_element(
                order.begin() + begin,
                order.begin() + middle,
                order.begin() + end,
                [&](int a, int b) { return centers[a][axis] < centers[b][axis]; }
            );
            const int left_id = build(begin, middle);
            const int right_id = build(middle, end);
            nodes[id].left = left_id;
            nodes[id].right = right_id;
        }
        return id;
    }

    void visit(int id, double bound, Vec p, Nearest& best) const {
        if (bound > best.bound_squared()) {
            return;
        }
        const Node& node = nodes[id];
        if (node.left < 0) {
            for (int i = node.begin; i < node.end; ++i) {
                const int tri = order[i];
                best.consider(point_triangle_distance(p, triangles[tri], normals[tri]), tri);
            }
            return;
        }

        int first = node.left;
        int second = node.right;
        double first_bound = nodes[first].lower_bound_squared(p);
        double second_bound = nodes[second].lower_bound_squared(p);
        if (second_bound < first_bound) {
            std::swap(first, second);
            std::swap(first_bound, second_bound);
        }
        visit(first, first_bound, p, best);
        visit(second, second_bound, p, best);
    }

public:
    BvhTree(const double* raw_tris, const double* raw_normals, int face_count)
        : triangles(face_count), normals(face_count), order(face_count), centers(face_count) {
        std::iota(order.begin(), order.end(), 0);
        for (int i = 0; i < face_count; ++i) {
            const double* t = raw_tris + static_cast<std::size_t>(i) * 9;
            triangles[i] = {{
                {t[0], t[1], t[2]},
                {t[3], t[4], t[5]},
                {t[6], t[7], t[8]},
            }};
            const double* n = raw_normals + static_cast<std::size_t>(i) * 3;
            normals[i] = {n[0], n[1], n[2]};
            for (int axis = 0; axis < 3; ++axis) {
                centers[i][axis] =
                    (triangles[i][0][axis] + triangles[i][1][axis] + triangles[i][2][axis]) / 3.0;
            }
        }
        nodes.reserve(static_cast<std::size_t>(face_count) * 2);
        build(0, face_count);
    }

    Nearest query(Vec p) const {
        Nearest best;
        visit(0, nodes[0].lower_bound_squared(p), p, best);
        return best;
    }
};

}  // namespace

extern "C" int nearest_triangles(
    const double* triangles,
    const double* normals,
    int face_count,
    const double* points,
    int count,
    int* hits,
    double* distances,
    double* signed_distances,
    uint8_t* ambiguous
) {
    if (face_count < 1 || count < 0 || triangles == nullptr || normals == nullptr) {
        return 1;
    }
    if (count > 0 && points == nullptr) {
        return 1;
    }
    try {
        BvhTree tree(triangles, normals, face_count);
        for (int i = 0; i < count; ++i) {
            const double* pt = points + static_cast<std::size_t>(i) * 3;
            const Nearest best = tree.query({pt[0], pt[1], pt[2]});
            if (hits != nullptr) {
                hits[i] = best.id;
            }
            if (distances != nullptr) {
                distances[i] = best.distance;
            }
            if (signed_distances != nullptr) {
                signed_distances[i] = best.negative ? -best.distance : best.distance;
            }
            if (ambiguous != nullptr) {
                ambiguous[i] = best.ambiguous ? 1 : 0;
            }
        }
        return 0;
    } catch (...) {
        return 2;
    }
}
