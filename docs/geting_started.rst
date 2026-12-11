Getting Started
===============

Epimodels offers a variety of models pre-implemented for infectious disease
modeling. Deterministic models are split into `discrete` (based on difference
equations) and `continuous` (based on ordinary differential equations)
families. Beyond these, the library also ships stochastic CTMC models, SDE
extensions, network models and individual-based models (IBM) — see the table
of contents for the corresponding guides.

The APIs exposed for all families of models are similar to facilitate use.


Continuous models
-----------------

.. code-block:: python

   import epimodels.continuous.models as CM
   model = CM.SIR()
   model([1000, 1, 0], [0, 50], 1001, {'beta': 2, 'gamma': .1})
   model.plot_traces()

.. image:: _static/cSIR.png

Discrete models
---------------

.. code-block:: python

   import epimodels.discrete.models as DM
   model = DM.SIR()
   model([1000, 1, 0], [0, 50], 1001, {'beta': 2, 'gamma': 1})
   model.plot_traces()

.. image:: _static/dSIR.png


