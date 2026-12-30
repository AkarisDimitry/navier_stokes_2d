Examples and gallery
====================

Vortices and cavity flow
------------------------

.. image:: ../../examples/results/vortex_flow.gif
   :width: 100%
   :alt: Animated colored fluid, tracers, pressure and flow diagnostics

A seeded field of 18 Gaussian streamfunction vortices evolves in a periodic rectangle. Passive tracer particles expose advection and the velocity vectors resolve the swirling flow. A second example spins up a lid-driven cavity. The lower panels show projected pressure, normalized kinetic energy and enstrophy, and the maximum discrete divergence.

The generated gallery measures maximum divergence of approximately 1.2e-14 in the periodic flow and 1.8e-14 in the cavity. These are numerical diagnostics from the example, rather than a general error bound.

Regenerate using:

.. code-block:: bash

   pip install '.[visualization]'
   python examples/vortex_gallery.py

A revised Jupyter notebook in examples/navier_stokes_2d.ipynb demonstrates the numerical API.
