import unittest

import numpy as np

from navier_stokes_2d import (
    Flow2D,
    advect_tracers,
    navier_stokes_2d,
    streamfunction_velocity,
    vortex_initial_condition,
)


class FlowTests(unittest.TestCase):
    def test_periodic_projection(self):
        rng = np.random.default_rng(7)
        flow = Flow2D(
            21,
            17,
            length=(2, 1),
            u=rng.normal(size=(17, 21)),
            v=rng.normal(size=(17, 21)),
        )
        self.assertLess(np.max(np.abs(flow.divergence())), 1e-11)
        self.assertAlmostEqual(flow.pressure.mean(), 0)

    def test_cavity_projection_and_walls(self):
        rng = np.random.default_rng(3)
        flow = Flow2D(
            19,
            15,
            boundary="cavity",
            u=rng.normal(size=(15, 20)),
            v=rng.normal(size=(16, 19)),
        )
        self.assertLess(np.max(np.abs(flow.divergence())), 1e-11)
        flow.run(10)
        np.testing.assert_array_equal(flow.u[:, [0, -1]], 0)
        np.testing.assert_array_equal(flow.v[[0, -1], :], 0)
        self.assertLess(np.max(np.abs(flow.divergence())), 1e-11)

    def test_periodic_shear_decay(self):
        nx, ny = 20, 32
        y = (np.arange(ny) + 0.5) / ny
        initial = np.broadcast_to(np.sin(2 * np.pi * y)[:, None], (ny, nx))
        flow = Flow2D(nx, ny, viscosity=0.03, u=initial)
        initial_energy = 0.5 * np.mean(initial**2)
        result = flow.run(100, dt=0.001, sample_every=10)
        expected = initial * np.exp(-0.03 * (2 * np.pi) ** 2 * result.time[-1])
        np.testing.assert_allclose(flow.u, expected, atol=0.001)
        self.assertLess(result.kinetic_energy[-1], initial_energy)
        self.assertLess(result.divergence.max(), 1e-10)

    def test_streamfunction_and_tracers(self):
        psi = np.random.default_rng(42).normal(size=(12, 16))
        u, v = streamfunction_velocity(psi, 1 / 16, 1 / 12)
        flow = Flow2D(16, 12, u=u, v=v)
        self.assertLess(np.max(np.abs(flow.divergence())), 1e-10)
        points = np.array([[0.9, 0.3], [0.1, 0.2]])
        result = advect_tracers(
            points, np.ones((12, 16)), np.zeros((12, 16)), (1, 1), 0.2
        )
        np.testing.assert_allclose(result, [[0.1, 0.3], [0.3, 0.2]])

    def test_unstable_step_and_legacy(self):
        u, v = vortex_initial_condition(12, 10)
        flow = Flow2D(12, 10, u=u, v=v)
        with self.assertRaises(ValueError):
            flow.step(10)
        u2, v2, pressure = navier_stokes_2d(
            u.T, v.T, np.zeros_like(u.T), 1.0, 0.01, 1 / 12, 1 / 10, 0.001, 12, 10, 5
        )
        self.assertEqual(u2.shape, (12, 10))
        self.assertTrue(np.isfinite(pressure).all())


if __name__ == "__main__":
    unittest.main()
