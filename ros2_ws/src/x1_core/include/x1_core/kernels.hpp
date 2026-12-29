// Array kernels with a C interface.
#pragma once

#include <cstddef>
#include <cstdint>

extern "C" {
void x1_fk(const double *chain, const double *q, const double *tcp, int lift, double *pose, double *jac);
size_t x1_points(const void *depth, int bytes, const uint8_t *mask, int h, int w, const double *matrix,
                 const double *offset, double *points);
int x1_continuous(const double *values, size_t n, double limit);
void x1_rasterize_box(const double *tris, size_t n_tris, const double *rot, const double *trans, int32_t link_id, int h,
                      int w, double fx, double fy, double cx, double cy, double z_near, float *near, float *far,
                      int32_t *owner, float *scratch_near, float *scratch_far);
}
