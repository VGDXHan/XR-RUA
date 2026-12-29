# One head exposure. Colour, registered sensor depth, pose and joints were captured together.
# header.stamp is the capture time. The sensor depth is only an input for LingBot-Depth.
std_msgs/Header header
uint64 seq
# CLOCK_MONOTONIC seconds on the capturing host, for frame age
float64 received
sensor_msgs/Image rgb
sensor_msgs/Image sensor_depth
float64[9] k
# lift_link <- optical, row-major
float64[16] pose
float64[14] joints
