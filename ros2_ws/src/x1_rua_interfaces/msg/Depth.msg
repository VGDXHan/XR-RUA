# LingBot-Depth output for the exposure with the same seq and header.
# 32FC1 metres, 0 where unknown. A non-empty error means this exposure has no usable depth.
std_msgs/Header header
uint64 seq
float64 received
sensor_msgs/Image depth
float32 inference_ms
string error
