# Navier-Stokes 2D: Incompressible Flow Solver

[![Tests](https://github.com/AkarisDimitry/navier_stokes_2d/actions/workflows/tests.yml/badge.svg)](https://github.com/AkarisDimitry/navier_stokes_2d/actions/workflows/tests.yml)
[![Documentation](https://github.com/AkarisDimitry/navier_stokes_2d/actions/workflows/pages.yml/badge.svg)](https://akarisdimitry.github.io/navier_stokes_2d/)

Explore two-dimensional incompressible fluid flow using a staggered MAC grid,
vectorized finite differences, and fast pressure projection based on FFTs and
cosine transforms.

![Animated vortex flow with tracers and pressure diagnostics](examples/results/vortex_flow.gif)

A periodic field of vortices transports 750 pastel tracers while a second flow
develops a recirculation region in a lid-driven cavity. The accompanying plots
show velocity vectors, speed, pressure, energy, enstrophy and divergence.

## Install

```bash
git clone https://github.com/AkarisDimitry/navier_stokes_2d.git
cd navier_stokes_2d
pip install .
```

Python 3.10+, NumPy and SciPy are required.

## 30-second example

```python
from navier_stokes_2d import Flow2D, vortex_initial_condition

u, v = vortex_initial_condition(80, 64, length=(2, 1.5), seed=42)
flow = Flow2D(80, 64, length=(2, 1.5), viscosity=0.001, u=u, v=v)
result = flow.run(300, sample_every=10)
print(result.divergence.max())
```

For a cavity, set `boundary="cavity"` and `lid_velocity=1.0`.

## API and numerical approach

| Object | Purpose |
| --- | --- |
| `Flow2D` | Rectangular MAC-grid fluid state and time integration |
| `Flow2D.step`, `Flow2D.run` | Explicit momentum prediction and pressure projection |
| `FlowHistory` | Velocity, pressure, energy, vorticity and divergence samples |
| `vortex_initial_condition` | Seeded divergence-free initial vortex fields |
| `streamfunction_velocity` | Streamfunction to face velocity conversion |
| `advect_tracers` | Passive tracer transport with midpoint interpolation |
| `navier_stokes_2d` | Legacy function accepting the original array ordering |

Velocity and pressure use compatible staggered-grid operators. The periodic
Poisson equation is solved by FFT, and the cavity equation by a discrete cosine
transform. This replaces the original single pressure iteration with an
accurate projection using a cached spectral inverse.

The explicit integrator uses upwind advection and centered diffusion, with a
conservative stability bound. Numerical dissipation and finite resolution
limit high-Reynolds-number accuracy.

## Gallery and notebook

![Flow visualization dashboard](examples/results/flow_dashboard.png)

The displayed simulation achieved maximum discrete divergence around
1.2e-14 (periodic) and 1.8e-14 (cavity). These values are measured from the
included example.

```bash
pip install ".[visualization]"
python examples/vortex_gallery.py
```

Explore the [updated notebook](examples/navier_stokes_2d.ipynb) or run:

```bash
navier-stokes-2d --case vortices --steps 500
navier-stokes-2d --case cavity --steps 500
```

## Documentation and development

[Documentation website](https://akarisdimitry.github.io/navier_stokes_2d/)

```bash
pip install ".[docs,visualization]"
python -m unittest discover -s tests -v
sphinx-build -W -b html docs/source docs/_build/html
```

The package is organized under `src/navier_stokes_2d/`, with separate pressure
projection, initial-condition, solver and CLI modules. The examples directory
includes the original notebook workflow, rewritten for the maintained API.

## License

[MIT](LICENSE), as declared by the original project.
