// Array kernels with a C interface. Shared by the Python bindings and the ROS display process.
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

using Row4 = Eigen::Matrix<double, 4, 4, Eigen::RowMajor>;
using Row3 = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
using Jacobian = Eigen::Matrix<double, 6, 6, Eigen::RowMajor>;
using V3 = Eigen::Vector3d;

extern "C" void x1_fk(const double* chain, const double* q, const double* tcp,
                      int lift, double* pose, double* jac) {
    Eigen::Matrix4d t = Eigen::Map<const Row4>(chain);
    if (!lift) t.setIdentity();
    V3 origins[6], axes[6];
    for (int i=0; i<6; ++i) {
        t *= Eigen::Map<const Row4>(chain + 16*(1+i));
        Eigen::Map<const V3> axis(chain + 112 + 3*i);
        origins[i] = t.topRightCorner<3,1>();
        axes[i] = t.topLeftCorner<3,3>() * axis;
        t.topLeftCorner<3,3>() *= Eigen::AngleAxisd(q[i], axis).toRotationMatrix();
    }
    if (tcp) t.topRightCorner<3,1>() += t.topLeftCorner<3,3>() * Eigen::Map<const V3>(tcp);
    Eigen::Map<Row4> result(pose);
    result = t;
    Eigen::Map<Jacobian> j(jac);
    for (int i=0; i<6; ++i) {
        j.col(i).head<3>() = axes[i].cross(t.topRightCorner<3,1>() - origins[i]);
        j.col(i).tail<3>() = axes[i];
    }
}

template<class T>
static size_t project(const T* z, const uint8_t* mask, int h, int w,
                      const double* matrix, const double* offset, double* points) {
    const Eigen::Map<const Row3> rays(matrix);
    const Eigen::Map<const V3> p(offset);
    size_t n = 0;
    for (int y=0; y<h; ++y) {
        V3 base = rays.col(1)*y + rays.col(2);
        for (int x=0; x<w; ++x, ++z, ++mask) {
            if (*mask && *z > T(.05) && *z < T(3)) {
                Eigen::Map<V3> out(points + 3*n++);
                out = p + double(*z) * (base + rays.col(0)*x);
            }
        }
    }
    return n;
}

extern "C" size_t x1_points(const void* depth, int bytes, const uint8_t* mask, int h, int w,
                            const double* matrix, const double* offset, double* points) {
    if (bytes == 4) return project(static_cast<const float*>(depth), mask, h,w,matrix,offset,points);
    return project(static_cast<const double*>(depth), mask, h,w,matrix,offset,points);
}

// Validate every joint sample before either backend can submit a path.
extern "C" int x1_continuous(const double* values, size_t n, double limit) {
    for (size_t i=0; i<n; ++i) {
        if (!std::isfinite(values[i])) return 0;
        if (i >= 6 && std::abs(values[i] - values[i-6]) > limit) return 0;
    }
    return 1;
}

static inline void rasterize_tri(
    const V3& p0, const V3& p1, const V3& p2,
    int h, int w, double fx, double fy, double cx, double cy,
    float* scratch_near, float* scratch_far,
    int& bx0, int& by0, int& bx1, int& by1) {
    double iz0 = 1.0 / p0.z(), iz1 = 1.0 / p1.z(), iz2 = 1.0 / p2.z();
    double u0 = fx * p0.x() * iz0 + cx, v0 = fy * p0.y() * iz0 + cy;
    double u1 = fx * p1.x() * iz1 + cx, v1 = fy * p1.y() * iz1 + cy;
    double u2 = fx * p2.x() * iz2 + cx, v2 = fy * p2.y() * iz2 + cy;
    double area = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0);
    if (std::abs(area) < 1e-9) return;
    if (area < 0.0) {
        std::swap(u1, u2);
        std::swap(v1, v2);
        std::swap(iz1, iz2);
        area = -area;
    }
    int x0 = std::max(0, static_cast<int>(std::ceil(std::min({u0, u1, u2}) - 1e-6)));
    int x1 = std::min(w - 1, static_cast<int>(std::floor(std::max({u0, u1, u2}) + 1e-6)));
    int y0 = std::max(0, static_cast<int>(std::ceil(std::min({v0, v1, v2}) - 1e-6)));
    int y1 = std::min(h - 1, static_cast<int>(std::floor(std::max({v0, v1, v2}) + 1e-6)));
    if (x0 > x1 || y0 > y1) return;
    bx0 = std::min(bx0, x0);
    by0 = std::min(by0, y0);
    bx1 = std::max(bx1, x1);
    by1 = std::max(by1, y1);
    double inv_area = 1.0 / area;
    double eps = -1e-6 * area;
    double a0 = v1 - v2, b0 = u2 - u1;
    double a1 = v2 - v0, b1 = u0 - u2;
    double a2 = v0 - v1, b2 = u1 - u0;
    double e0_row = b0 * (y0 - v1) + a0 * (x0 - u1);
    double e1_row = b1 * (y0 - v2) + a1 * (x0 - u2);
    double e2_row = b2 * (y0 - v0) + a2 * (x0 - u0);
    for (int py = y0; py <= y1; ++py) {
        double e0 = e0_row, e1 = e1_row, e2 = e2_row;
        int row = py * w;
        for (int px = x0; px <= x1; ++px) {
            if (e0 >= eps && e1 >= eps && e2 >= eps) {
                double iz = (e0 * iz0 + e1 * iz1 + e2 * iz2) * inv_area;
                if (iz > 0.0) {
                    float z = static_cast<float>(1.0 / iz);
                    int idx = row + px;
                    if (z < scratch_near[idx]) scratch_near[idx] = z;
                    if (z > scratch_far[idx]) scratch_far[idx] = z;
                }
            }
            e0 += a0;
            e1 += a1;
            e2 += a2;
        }
        e0_row += b0;
        e1_row += b1;
        e2_row += b2;
    }
}

extern "C" void x1_rasterize_box(
    const double* tris, size_t n_tris,
    const double* rot, const double* trans,
    int32_t link_id, int h, int w,
    double fx, double fy, double cx, double cy, double z_near,
    float* near, float* far, int32_t* owner,
    float* scratch_near, float* scratch_far) {
    const Eigen::Map<const Row3> R(rot);
    const Eigen::Map<const V3> T(trans);
    int bx0 = w, by0 = h, bx1 = -1, by1 = -1;
    for (size_t i = 0; i < n_tris; ++i) {
        const double* ptr = tris + 9 * i;
        V3 in[3] = {
            R * Eigen::Map<const V3>(ptr) + T,
            R * Eigen::Map<const V3>(ptr + 3) + T,
            R * Eigen::Map<const V3>(ptr + 6) + T,
        };
        int inside = (in[0].z() > z_near) + (in[1].z() > z_near) + (in[2].z() > z_near);
        if (inside == 0) continue;
        if (inside == 3) {
            rasterize_tri(in[0], in[1], in[2], h, w, fx, fy, cx, cy,
                          scratch_near, scratch_far, bx0, by0, bx1, by1);
            continue;
        }
        // Clip triangle against z = z_near (Sutherland-Hodgman, yields 3 or 4 vertices).
        V3 poly[4];
        int m = 0;
        for (int e = 0; e < 3; ++e) {
            const V3& a = in[e];
            const V3& b = in[(e + 1) % 3];
            bool a_in = a.z() > z_near;
            bool b_in = b.z() > z_near;
            if (a_in) poly[m++] = a;
            if (a_in != b_in) {
                double t = (z_near - a.z()) / (b.z() - a.z());
                poly[m++] = a + t * (b - a);
            }
        }
        for (int k = 1; k + 1 < m; ++k) {
            rasterize_tri(poly[0], poly[k], poly[k + 1], h, w, fx, fy, cx, cy,
                          scratch_near, scratch_far, bx0, by0, bx1, by1);
        }
    }
    if (bx0 > bx1 || by0 > by1) return;
    constexpr float INF = std::numeric_limits<float>::infinity();
    for (int py = by0; py <= by1; ++py) {
        int row = py * w;
        for (int px = bx0; px <= bx1; ++px) {
            int idx = row + px;
            float sn = scratch_near[idx];
            if (std::isfinite(sn)) {
                float sf = scratch_far[idx];
                if (sn < near[idx]) {
                    near[idx] = sn;
                    far[idx] = (owner[idx] == link_id) ? std::max(far[idx], sf) : sf;
                    owner[idx] = link_id;
                } else if (owner[idx] == link_id) {
                    if (sf > far[idx]) far[idx] = sf;
                }
                scratch_near[idx] = INF;
                scratch_far[idx] = -INF;
            }
        }
    }
}
