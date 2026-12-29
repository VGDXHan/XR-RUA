# An upright target for one empty hand, in lift_link. Without a target the request holds joint goals.
string target
string shape           # cylinder, sphere or box
float64[3] center
float64[3] size
float64 wall_height    # straight wall from the bottom, zero when unknown
float64[] grasp_bands  # triples: z_min and z_max relative to center, then pad contact width (m)
float64[] yaw          # degrees, empty when free
float64[] pitch
float64 opening        # widest body the open hand can be passed over, metres
float64 stroke         # simulated linear opening, zero uses the measured calibration
uint8 tries            # how many of the best grasps get a path before one is chosen
