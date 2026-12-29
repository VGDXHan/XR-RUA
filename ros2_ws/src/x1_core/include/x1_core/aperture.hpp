// Shared X1 fingertip calibration, metres. Independent of the SDK's ratio scale.
#pragma once

namespace x1::aperture {
constexpr double MAX_WIDTH = 0.110;

// Pad-to-pad gap for a feedback ratio, or for a command. Throws outside 0 to 1.
double width(double ratio, bool command = false);
} // namespace x1::aperture
