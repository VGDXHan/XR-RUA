# One grasp the arm can reach and carry out without contact. Terms run from 0 to 1, higher is better.
float64 yaw     # degrees
float64 pitch   # degrees, downwards
float64 height  # of the point between the pads, metres
float64 width   # pad contact width in the chosen band, metres
float64 line    # metres from the soft front end of the pads back to where they touch
float64 total
string[] terms
float64[] values
float64 seconds # duration of its path, zero without one
