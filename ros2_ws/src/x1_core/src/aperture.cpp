#include "x1_core/aperture.hpp"

#include <stdexcept>

namespace x1::aperture {
// Measured on the left gripper, assuming symmetric jaws.
// Columns: command, measured SDK position / 1.53, pad-to-pad gap.
static constexpr double POINTS[4][3] = {
    {0., 0., 0.},
    {0.25, 0.24596444921555863, 0.043},
    {0.50, 0.49753874735115400, 0.080},
    {0.75, 0.74587179944406150, MAX_WIDTH},
};

double width(double ratio, bool command) {
  if (!(ratio >= 0 && ratio <= 1))
    throw std::invalid_argument("开度比例须在 0 到 1 之间");
  const int source = command ? 0 : 1;
  int i = 1;
  // The last slope also covers ratios above the measured points.
  while (i < 3 && ratio > POINTS[i][source])
    ++i;
  const auto &a = POINTS[i - 1], &b = POINTS[i];
  return a[2] + (ratio - a[source]) / (b[source] - a[source]) * (b[2] - a[2]);
}
} // namespace x1::aperture
