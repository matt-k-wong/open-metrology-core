#include "bounded_nearest.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

namespace {

using Vec = std::array<double, 3>;

Vec sub(Vec a, Vec b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec mul(Vec a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
double dot(Vec a, Vec b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vec cross(Vec a, Vec b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

Vec edge_vec(Vec p, Vec a, Vec b) {
    Vec ab = sub(b, a);
    Vec ap = sub(p, a);
    double l2 = dot(ab, ab);
    double t = (l2 == 0.0) ? 0.0 : std::clamp(dot(ap, ab) / l2, 0.0, 1.0);
    return sub(ap, mul(ab, t));
}

std::pair<double, bool> brute_tri_dist(Vec p, Vec a, Vec b, Vec c, Vec fn) {
    Vec ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
    Vec n = cross(ab, ac);
    double nlen = std::sqrt(dot(n, n));
    if (nlen > 0.0) {
        Vec u = mul(n, 1.0 / nlen);
        double h = dot(ap, u);
        Vec off = mul(u, h);
        Vec proj = sub(ap, off);
        double d00 = dot(ab, ab), d01 = dot(ab, ac), d11 = dot(ac, ac);
        double den = d00 * d11 - d01 * d01;
        if (d00 > 0.0 && d11 > 0.0 && den > 1e-12 * d00 * d11) {
            double d20 = dot(proj, ab), d21 = dot(proj, ac);
            double v = (d11 * d20 - d01 * d21) / den;
            double w = (d00 * d21 - d01 * d20) / den;
            if (v >= -1e-12 && w >= -1e-12 && 1.0 - v - w >= -1e-12) {
                return {std::abs(h), dot(off, fn) < 0.0};
            }
        }
    }
    Vec best_v = edge_vec(p, a, b);
    double best_sq = dot(best_v, best_v);
    for (Vec cand : {edge_vec(p, b, c), edge_vec(p, c, a)}) {
        double sq = dot(cand, cand);
        if (sq < best_sq) {
            best_sq = sq;
            best_v = cand;
        }
    }
    return {std::sqrt(best_sq), dot(best_v, fn) < 0.0};
}

void test_input_validation() {
    double dummy[9] = {};
    int hit = -1;
    assert(nearest_triangles(nullptr, dummy, 1, dummy, 1, &hit, nullptr, nullptr, nullptr) == 1);
    assert(nearest_triangles(dummy, dummy, 0, dummy, 1, &hit, nullptr, nullptr, nullptr) == 1);
    assert(nearest_triangles(dummy, dummy, 1, dummy, -1, &hit, nullptr, nullptr, nullptr) == 1);
    assert(nearest_triangles(dummy, dummy, 1, nullptr, 1, &hit, nullptr, nullptr, nullptr) == 1);
    assert(nearest_triangles(dummy, dummy, 1, nullptr, 0, nullptr, nullptr, nullptr, nullptr) == 0);
}

void test_degenerate_triangle() {
    // Collinear triangle along X from (0,0,0) to (2,0,0)
    const double tri[9] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0};
    const double nrm[3] = {0.0, 0.0, 1.0};
    const double pts[6] = {1.0, 3.0, 4.0, 5.0, 0.0, 0.0};
    double dists[2] = {};
    int hits[2] = {};
    int rc = nearest_triangles(tri, nrm, 1, pts, 2, hits, dists, nullptr, nullptr);
    assert(rc == 0);
    assert(hits[0] == 0 && std::abs(dists[0] - 5.0) < 1e-12);
    assert(hits[1] == 0 && std::abs(dists[1] - 3.0) < 1e-12);
}

void test_bruteforce_equivalence() {
    std::mt19937_64 rng(20261205);
    std::uniform_real_distribution<double> pos_dist(-50.0, 50.0);
    std::uniform_real_distribution<double> offset_dist(-3.0, 3.0);

    const int n_faces = 400;
    const int n_queries = 600;
    std::vector<double> tris(static_cast<std::size_t>(n_faces) * 9);
    std::vector<double> nrms(static_cast<std::size_t>(n_faces) * 3);

    for (int i = 0; i < n_faces; ++i) {
        Vec a = {pos_dist(rng), pos_dist(rng), pos_dist(rng)};
        Vec b = {a[0] + offset_dist(rng), a[1] + offset_dist(rng), a[2] + offset_dist(rng)};
        Vec c = {a[0] + offset_dist(rng), a[1] + offset_dist(rng), a[2] + offset_dist(rng)};
        // Inject a few degenerate triangles deliberately
        if (i % 50 == 0) {
            c = {0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])};
        }
        Vec n = cross(sub(b, a), sub(c, a));
        double nl = std::sqrt(dot(n, n));
        Vec fn = (nl > 1e-12) ? mul(n, 1.0 / nl) : Vec{0.0, 0.0, 1.0};

        double* t = tris.data() + static_cast<std::size_t>(i) * 9;
        t[0] = a[0]; t[1] = a[1]; t[2] = a[2];
        t[3] = b[0]; t[4] = b[1]; t[5] = b[2];
        t[6] = c[0]; t[7] = c[1]; t[8] = c[2];
        double* np = nrms.data() + static_cast<std::size_t>(i) * 3;
        np[0] = fn[0]; np[1] = fn[1]; np[2] = fn[2];
    }

    std::vector<double> queries(static_cast<std::size_t>(n_queries) * 3);
    for (int i = 0; i < n_queries * 3; ++i) {
        queries[i] = pos_dist(rng);
    }

    std::vector<int> hits(n_queries);
    std::vector<double> dists(n_queries);
    std::vector<double> sdists(n_queries);
    std::vector<uint8_t> amb(n_queries);

    int rc = nearest_triangles(
        tris.data(), nrms.data(), n_faces,
        queries.data(), n_queries,
        hits.data(), dists.data(), sdists.data(), amb.data()
    );
    assert(rc == 0);

    for (int q = 0; q < n_queries; ++q) {
        Vec p = {queries[q * 3], queries[q * 3 + 1], queries[q * 3 + 2]};
        double best_d = std::numeric_limits<double>::infinity();
        bool best_neg = false;
        for (int f = 0; f < n_faces; ++f) {
            const double* t = tris.data() + static_cast<std::size_t>(f) * 9;
            const double* np = nrms.data() + static_cast<std::size_t>(f) * 3;
            auto [d, neg] = brute_tri_dist(
                p,
                {t[0], t[1], t[2]},
                {t[3], t[4], t[5]},
                {t[6], t[7], t[8]},
                {np[0], np[1], np[2]}
            );
            if (d < best_d) {
                best_d = d;
                best_neg = neg;
            }
        }
        assert(std::abs(dists[q] - best_d) < 1e-12);
        if (!amb[q]) {
            double expected_signed = best_neg ? -best_d : best_d;
            assert(std::abs(sdists[q] - expected_signed) < 1e-12);
        }
    }
}

}  // namespace

int main() {
    test_input_validation();
    test_degenerate_triangle();
    test_bruteforce_equivalence();
    std::cout << "All C++17 bounded_nearest tests passed.\n";
    return 0;
}
