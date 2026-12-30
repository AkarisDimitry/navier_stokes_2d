"""Run a seeded vortex field or lid-driven cavity and save numerical data."""

import argparse

import numpy as np

from .initial import vortex_initial_condition
from .solver import Flow2D


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["vortices", "cavity"], default="vortices")
    parser.add_argument("--nx", type=int, default=80)
    parser.add_argument("--ny", type=int, default=80)
    parser.add_argument("--viscosity", type=float, default=0.001)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--sample-every", type=int, default=20)
    parser.add_argument("--output", default="flow.npz")
    args = parser.parse_args()
    if args.case == "vortices":
        u, v = vortex_initial_condition(args.nx, args.ny)
        flow = Flow2D(args.nx, args.ny, viscosity=args.viscosity, u=u, v=v)
    else:
        flow = Flow2D(args.nx, args.ny, viscosity=args.viscosity, boundary="cavity")
    result = flow.run(args.steps, sample_every=args.sample_every)
    np.savez_compressed(args.output, **vars(result))
    print(
        f"Saved {len(result.time)} samples; max divergence = {result.divergence.max():.3e}"
    )


if __name__ == "__main__":
    main()
