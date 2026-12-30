"""Incompressible two-dimensional fluid simulations."""

import numpy as np

from .initial import advect_tracers, streamfunction_velocity, vortex_initial_condition
from .solver import Flow2D, FlowHistory


def navier_stokes_2d(u, v, p, rho, nu, dx, dy, dt, nx, ny, nt):
    """Compatibility function using the original (nx, ny) array convention.

    The supplied arrays are interpreted as periodic face velocities; pressure
    is recomputed by projection. Returns arrays with the original shape.
    """
    if any(np.shape(field) != (nx, ny) for field in (u, v, p)):
        raise ValueError("Legacy fields must have shape (nx, ny)")
    solver = Flow2D(
        nx,
        ny,
        length=(nx * dx, ny * dy),
        viscosity=nu,
        density=rho,
        u=np.asarray(u).T,
        v=np.asarray(v).T,
    )
    solver.run(nt, dt=dt, sample_every=max(1, nt))
    return solver.u.T.copy(), solver.v.T.copy(), solver.pressure.T.copy()


__all__ = [
    "Flow2D",
    "FlowHistory",
    "advect_tracers",
    "navier_stokes_2d",
    "streamfunction_velocity",
    "vortex_initial_condition",
]
