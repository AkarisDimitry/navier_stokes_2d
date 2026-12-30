"""Divergence-free initial conditions and passive-tracer advection."""

import numpy as np
from scipy.ndimage import map_coordinates


def streamfunction_velocity(streamfunction, dx, dy):
    """Convert a periodic vertex streamfunction to divergence-free MAC faces."""
    psi = np.asarray(streamfunction, dtype=float)
    if psi.ndim != 2 or not np.isfinite(psi).all() or min(dx, dy) <= 0:
        raise ValueError("Expected a finite 2D streamfunction and positive spacing")
    return (psi - np.roll(psi, 1, axis=0)) / dy, -(psi - np.roll(psi, 1, axis=1)) / dx


def vortex_initial_condition(
    nx, ny, length=(1.0, 1.0), *, count=12, seed=42, max_speed=1.0
):
    """Generate seeded, periodic Gaussian vortex streamfunctions."""
    lx, ly = length
    x, y = np.meshgrid((np.arange(nx) + 1) * lx / nx, (np.arange(ny) + 1) * ly / ny)
    rng = np.random.default_rng(seed)
    psi = np.zeros((ny, nx))
    for index in range(count):
        cx, cy = rng.uniform(0, lx), rng.uniform(0, ly)
        rx = (x - cx + lx / 2) % lx - lx / 2
        ry = (y - cy + ly / 2) % ly - ly / 2
        radius = rng.uniform(0.06, 0.15) * min(lx, ly)
        psi += (
            (-1) ** index
            * rng.uniform(0.5, 1.5)
            * radius
            * np.exp(-(rx**2 + ry**2) / (2 * radius**2))
        )
    u, v = streamfunction_velocity(psi, lx / nx, ly / ny)
    speed = np.max(np.hypot(u, v))
    if speed > 0:
        u *= max_speed / speed
        v *= max_speed / speed
    return u, v


def advect_tracers(points, u, v, length, dt, *, periodic=True):
    """Advect passive tracers using midpoint interpolation of centered velocity."""
    points = np.asarray(points, dtype=float)
    u, v = np.asarray(u), np.asarray(v)
    lx, ly = length
    if points.ndim != 2 or points.shape[1] != 2 or u.ndim != 2 or u.shape != v.shape:
        raise ValueError("Expected (N, 2) points and matching 2D fields")
    if (
        not np.isfinite(points).all()
        or not np.isfinite([lx, ly, dt]).all()
        or min(lx, ly) <= 0
        or dt < 0
    ):
        raise ValueError("Invalid tracer coordinates or time step")
    ny, nx = u.shape
    bounds = np.asarray([lx, ly])

    def sample(position):
        coords = np.vstack(
            (position[:, 1] * ny / ly - 0.5, position[:, 0] * nx / lx - 0.5)
        )
        mode = "grid-wrap" if periodic else "nearest"
        return np.column_stack(
            (
                map_coordinates(u, coords, order=1, mode=mode),
                map_coordinates(v, coords, order=1, mode=mode),
            )
        )

    midpoint = points + 0.5 * dt * sample(points)
    result = points + dt * sample(midpoint)
    return result % bounds if periodic else np.clip(result, 0, bounds)
