"""Finite-difference incompressible flow on a staggered MAC grid."""

from dataclasses import dataclass

import numpy as np

from .projection import PressureProjection


@dataclass
class FlowHistory:
    """Cell-centered velocity, pressure and diagnostic time series."""

    time: np.ndarray
    u: np.ndarray
    v: np.ndarray
    pressure: np.ndarray
    kinetic_energy: np.ndarray
    divergence: np.ndarray
    vorticity: np.ndarray


class Flow2D:
    """Incompressible flow with periodic or lid-driven cavity boundaries.

    Arrays use (y, x) order. Periodic face fields have shape (ny, nx);
    cavity face fields have shapes (ny, nx+1) and (ny+1, nx).
    """

    def __init__(
        self,
        nx=64,
        ny=64,
        *,
        length=(1.0, 1.0),
        viscosity=0.01,
        density=1.0,
        boundary="periodic",
        lid_velocity=1.0,
        u=None,
        v=None,
    ):
        if not all(isinstance(n, (int, np.integer)) and n >= 4 for n in (nx, ny)):
            raise ValueError("Grid dimensions must be integers >= 4")
        lx, ly = np.asarray(length, dtype=float)
        if (
            not np.isfinite([lx, ly, viscosity, density, lid_velocity]).all()
            or min(lx, ly, density) <= 0
            or viscosity < 0
        ):
            raise ValueError("Invalid domain or fluid parameters")
        if boundary not in {"periodic", "cavity"}:
            raise ValueError("boundary must be periodic or cavity")
        self.nx, self.ny = nx, ny
        self.lx, self.ly = float(lx), float(ly)
        self.dx, self.dy = self.lx / nx, self.ly / ny
        self.viscosity, self.density = float(viscosity), float(density)
        self.boundary, self.lid_velocity = boundary, float(lid_velocity)
        shape_u = (ny, nx) if boundary == "periodic" else (ny, nx + 1)
        shape_v = (ny, nx) if boundary == "periodic" else (ny + 1, nx)
        self.u = np.zeros(shape_u) if u is None else np.array(u, dtype=float, copy=True)
        self.v = np.zeros(shape_v) if v is None else np.array(v, dtype=float, copy=True)
        if (
            self.u.shape != shape_u
            or self.v.shape != shape_v
            or not np.isfinite(self.u).all()
            or not np.isfinite(self.v).all()
        ):
            raise ValueError(
                "Velocity fields must match staggered grid shapes and be finite"
            )
        self.pressure = np.zeros((ny, nx))
        self.time = 0.0
        self._poisson = PressureProjection(ny, nx, self.dx, self.dy, boundary)
        self._normal_boundaries()
        self.project(1.0)

    @property
    def coordinates(self):
        """Cell-centered x and y coordinate vectors."""
        return (np.arange(self.nx) + 0.5) * self.dx, (
            np.arange(self.ny) + 0.5
        ) * self.dy

    def _normal_boundaries(self):
        if self.boundary == "cavity":
            self.u[:, [0, -1]] = 0
            self.v[[0, -1], :] = 0

    def divergence(self):
        """Finite-volume divergence at the pressure cells."""
        if self.boundary == "periodic":
            return (self.u - np.roll(self.u, 1, axis=1)) / self.dx + (
                self.v - np.roll(self.v, 1, axis=0)
            ) / self.dy
        return np.diff(self.u, axis=1) / self.dx + np.diff(self.v, axis=0) / self.dy

    def project(self, dt):
        """Project the face velocity onto the discrete divergence-free space."""
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive")
        self._normal_boundaries()
        self.pressure = self._poisson.solve(self.density / dt * self.divergence())
        if self.boundary == "periodic":
            self.u -= (
                dt
                / self.density
                * (np.roll(self.pressure, -1, axis=1) - self.pressure)
                / self.dx
            )
            self.v -= (
                dt
                / self.density
                * (np.roll(self.pressure, -1, axis=0) - self.pressure)
                / self.dy
            )
        else:
            self.u[:, 1:-1] -= (
                dt / self.density * np.diff(self.pressure, axis=1) / self.dx
            )
            self.v[1:-1, :] -= (
                dt / self.density * np.diff(self.pressure, axis=0) / self.dy
            )
        self._normal_boundaries()

    def centered_velocity(self):
        """Interpolate face velocities to the pressure-cell centers."""
        if self.boundary == "periodic":
            return (self.u + np.roll(self.u, 1, axis=1)) / 2, (
                self.v + np.roll(self.v, 1, axis=0)
            ) / 2
        return (self.u[:, 1:] + self.u[:, :-1]) / 2, (
            self.v[1:, :] + self.v[:-1, :]
        ) / 2

    def vorticity(self):
        """Cell-centered scalar curl dv/dx - du/dy."""
        u, v = self.centered_velocity()
        if self.boundary == "periodic":
            return (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2 * self.dx) - (
                np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)
            ) / (2 * self.dy)
        return np.gradient(v, self.dx, axis=1) - np.gradient(u, self.dy, axis=0)

    def stable_dt(self, safety=0.8):
        """Conservative explicit upwind/advection-diffusion stability bound."""
        if not 0 < safety <= 1:
            raise ValueError("safety must be in (0, 1]")
        max_u = max(
            float(np.max(np.abs(self.u))),
            abs(self.lid_velocity) if self.boundary == "cavity" else 0,
        )
        rate = (
            max_u / self.dx
            + float(np.max(np.abs(self.v))) / self.dy
            + 2 * self.viscosity * (1 / self.dx**2 + 1 / self.dy**2)
        )
        return safety / rate if rate > 0 else np.inf

    def _rhs(self, field, west, east, south, north, speed_x, speed_y):
        derivative_x = np.where(speed_x >= 0, field - west, east - field) / self.dx
        derivative_y = np.where(speed_y >= 0, field - south, north - field) / self.dy
        laplacian = (east + west - 2 * field) / self.dx**2 + (
            north + south - 2 * field
        ) / self.dy**2
        return (
            -speed_x * derivative_x
            - speed_y * derivative_y
            + self.viscosity * laplacian
        )

    def _periodic_predict(self, dt, force):
        u, v = self.u, self.v
        v_east = np.roll(v, -1, axis=1)
        v_at_u = (v + v_east + np.roll(v + v_east, 1, axis=0)) / 4
        u_north = np.roll(u, -1, axis=0)
        u_at_v = (u + u_north + np.roll(u + u_north, 1, axis=1)) / 4
        du = self._rhs(
            u,
            np.roll(u, 1, axis=1),
            np.roll(u, -1, axis=1),
            np.roll(u, 1, axis=0),
            np.roll(u, -1, axis=0),
            u,
            v_at_u,
        )
        dv = self._rhs(
            v,
            np.roll(v, 1, axis=1),
            np.roll(v, -1, axis=1),
            np.roll(v, 1, axis=0),
            np.roll(v, -1, axis=0),
            u_at_v,
            v,
        )
        self.u = u + dt * (du + force[0])
        self.v = v + dt * (dv + force[1])

    def _cavity_predict(self, dt, force):
        u, v = self.u, self.v
        ui, vi = u[:, 1:-1], v[1:-1, :]
        u_ghost = np.vstack((-ui[:1], ui, 2 * self.lid_velocity - ui[-1:]))
        v_ghost = np.hstack((-vi[:, :1], vi, -vi[:, -1:]))
        v_at_u = (v[:-1, :-1] + v[:-1, 1:] + v[1:, :-1] + v[1:, 1:]) / 4
        u_at_v = (u[:-1, :-1] + u[:-1, 1:] + u[1:, :-1] + u[1:, 1:]) / 4
        du = self._rhs(ui, u[:, :-2], u[:, 2:], u_ghost[:-2], u_ghost[2:], ui, v_at_u)
        dv = self._rhs(
            vi, v_ghost[:, :-2], v_ghost[:, 2:], v[:-2, :], v[2:, :], u_at_v, vi
        )
        self.u[:, 1:-1] += dt * (du + force[0])
        self.v[1:-1, :] += dt * (dv + force[1])

    def step(self, dt=None, *, acceleration=(0.0, 0.0)):
        """Advance one pressure-projected step, respecting the stability bound."""
        limit = self.stable_dt()
        dt = min(limit, 0.01) if dt is None else float(dt)
        if (
            not np.isfinite(dt)
            or dt <= 0
            or dt > self.stable_dt(safety=1) * (1 + 1e-12)
        ):
            raise ValueError(f"Unstable time step; recommended dt <= {limit:.6g}")
        force = np.asarray(acceleration, dtype=float)
        if force.shape != (2,) or not np.isfinite(force).all():
            raise ValueError("acceleration requires two finite components")
        if self.boundary == "periodic":
            self._periodic_predict(dt, force)
        else:
            self._cavity_predict(dt, force)
        self.project(dt)
        self.time += dt
        return dt

    def run(self, steps, *, dt=None, sample_every=10):
        """Return initial, interval and final cell-centered samples."""
        if (
            not isinstance(steps, (int, np.integer))
            or steps < 0
            or not isinstance(sample_every, (int, np.integer))
            or sample_every < 1
        ):
            raise ValueError("Invalid steps or sample_every")
        samples = []

        def sample():
            u, v = self.centered_velocity()
            samples.append(
                (
                    self.time,
                    u.copy(),
                    v.copy(),
                    self.pressure.copy(),
                    float(0.5 * np.mean(u**2 + v**2)),
                    float(np.max(np.abs(self.divergence()))),
                    self.vorticity(),
                )
            )

        sample()
        for index in range(1, steps + 1):
            self.step(dt)
            if index % sample_every == 0 or index == steps:
                sample()
        return FlowHistory(*map(np.asarray, zip(*samples)))
