"""Discrete Poisson solvers compatible with MAC-grid divergence and gradient."""

import numpy as np
from scipy.fft import dctn, idctn, irfft2, rfft2


class PressureProjection:
    """Fast periodic FFT or homogeneous-Neumann DCT Poisson solver."""

    def __init__(self, ny, nx, dx, dy, boundary):
        self.boundary = boundary
        if boundary == "periodic":
            kx = np.arange(nx // 2 + 1)
            ky = np.arange(ny)
            eigenvalues = -4 * (
                np.sin(np.pi * kx / nx)[None, :] ** 2 / dx**2
                + np.sin(np.pi * ky / ny)[:, None] ** 2 / dy**2
            )
        else:
            kx = np.arange(nx)
            ky = np.arange(ny)
            eigenvalues = -4 * (
                np.sin(np.pi * kx / (2 * nx))[None, :] ** 2 / dx**2
                + np.sin(np.pi * ky / (2 * ny))[:, None] ** 2 / dy**2
            )
        eigenvalues[0, 0] = 1
        self.inverse = 1 / eigenvalues
        self.inverse[0, 0] = 0

    def solve(self, rhs):
        """Solve the pressure equation with zero mean as the gauge."""
        if self.boundary == "periodic":
            return irfft2(rfft2(rhs) * self.inverse, s=rhs.shape)
        return idctn(
            dctn(rhs, type=2, norm="ortho") * self.inverse, type=2, norm="ortho"
        )
