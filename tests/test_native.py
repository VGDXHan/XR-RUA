"""x1_core against finite differences and direct formulas."""

import unittest

import numpy as np

from x1_rua import native
from x1_rua.l0.camera import Frame
from x1_rua.l0.kinematics import X1BimanualKinematics


class NativeTests(unittest.TestCase):
    def test_jacobian_matches_finite_differences(self):
        kin = X1BimanualKinematics()
        rng = np.random.default_rng(9)
        tip = np.array([0.135, 0.012, -0.005])
        for arm in ("left", "right"):
            q = rng.uniform(*kin.limits(arm))
            pose, jac = kin.fk_and_jacobian(arm, q, tcp_offset=tip)
            for i in range(6):
                step = np.eye(6)[i] * 1e-6
                a, b = (kin.fk_and_jacobian(arm, q + s, tcp_offset=tip)[0] for s in (-step, step))
                np.testing.assert_allclose((b - a)[:3, 3] / 2e-6, jac[:3, i], atol=1e-7)
                spin = (b - a)[:3, :3] / 2e-6 @ pose[:3, :3].T
                np.testing.assert_allclose([spin[2, 1], spin[0, 2], spin[1, 0]], jac[3:, i], atol=1e-7)

    def test_limits_match_the_urdf_reader(self):
        kin = X1BimanualKinematics()
        for arm in ("left", "right"):
            np.testing.assert_allclose(native.robot().limits(arm), kin.limits(arm))

    def test_path_samples_and_limits(self):
        for delta, expected in ((0.125, True), (0.126, False), (np.inf, False), (np.nan, False)):
            path = np.zeros((100, 6))
            path[20, 4] = delta
            self.assertIs(native.core.continuous(path, 0.125), expected)

    def test_projection_with_invalid_and_strided_pixels(self):
        rng = np.random.default_rng(8)
        k = np.array([[355.0, 2, 35], [0, 344.0, 15], [0, 0, 1]])
        pose = np.diag([1.0, -1.0, -1.0, 1.0])
        pose[:3, 3] = [0.43, -0.02, 0.79]
        for kind in (np.float32, np.float64):
            z = rng.uniform(0, 4, (40, 80)).astype(kind)
            z[0, :5] = (np.nan, np.inf, 0, 3, 0.05)
            depth = z[:, ::-1]
            for mask in (z < 0, z > 1, np.ones_like(z, bool)):
                y, x = np.where(mask & (depth > 0.05) & (depth < 3))
                rays = np.linalg.solve(k, np.stack([x, y, np.ones_like(y)]))
                expected = (pose[:3, :3] @ (rays * depth[y, x])).T + pose[:3, 3]
                np.testing.assert_allclose(Frame(None, 0, k, pose, depth).points(mask), expected, atol=1e-12)
