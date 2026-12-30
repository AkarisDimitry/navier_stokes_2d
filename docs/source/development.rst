Development
===========

Architecture
------------

The solver module owns MAC-grid state, time stepping, boundary conditions and diagnostics. The projection module caches the Laplacian inverse and uses FFT or DCT diagonalization. The initial module provides divergence-free streamfunctions and midpoint tracer advection.

Tests verify pressure projection on rectangular grids, impermeable cavity walls, viscous shear decay against its analytical solution, streamfunction divergence and advection of passive tracers.

.. code-block:: bash

   pip install '.[docs,visualization]'
   python -m unittest discover -s tests -v
   sphinx-build -W -b html docs/source docs/_build/html
