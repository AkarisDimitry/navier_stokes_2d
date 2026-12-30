User guide
==========

Installation
------------

.. code-block:: bash

   git clone https://github.com/AkarisDimitry/navier_stokes_2d.git
   cd navier_stokes_2d
   pip install .

Quickstart
----------

.. code-block:: python

   from navier_stokes_2d import Flow2D, vortex_initial_condition

   u, v = vortex_initial_condition(80, 64, length=(2, 1.5))
   flow = Flow2D(80, 64, length=(2, 1.5), viscosity=0.001, u=u, v=v)
   history = flow.run(300, sample_every=10)
   print(history.divergence.max())

Grid conventions and boundaries
-------------------------------

Cell arrays are indexed (y, x). The periodic face arrays each have shape (ny, nx); the cavity u and v face arrays have shapes (ny, nx+1) and (ny+1, nx), respectively. The pressure array has shape (ny, nx). The cavity normal velocity is zero at the walls and tangential velocity uses ghost values for no-slip and the moving top lid.

Numerical method
----------------

The momentum equations are advanced using upwind advection and centered diffusion. A compatible discrete gradient and divergence define a Poisson equation for pressure. The periodic problem uses FFT diagonalization and the cavity uses a cosine transform with homogeneous normal-pressure derivative. The mean pressure fixes the gauge. The projection reduces discrete divergence to roundoff for the tested grids.

Automatic time steps respect an explicit conservative advection-diffusion bound. A manually supplied unstable step raises an exception. The simulation is first-order in time and uses first-order upwind advection, which adds numerical dissipation.

Command line
------------

.. code-block:: bash

   navier-stokes-2d --case vortices --nx 96 --ny 80 --steps 500
   navier-stokes-2d --case cavity --steps 500

Both save numerical histories as compressed NPZ data.
