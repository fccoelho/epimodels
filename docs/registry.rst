Model Registry
==============

The :mod:`epimodels.registry` module provides string-based, collision-aware
lookup of models across all families. This solves the practical problem that
class names such as ``SIR`` exist simultaneously in the ``continuous``,
``discrete``, ``stochastic``, ``network`` and ``ibm`` subpackages.

Looking up models
-----------------

.. code-block:: python

    from epimodels import get_model, list_models

    # Disambiguate by family
    SIR = get_model("SIR", family="continuous")
    model = SIR()
    model([1000, 1, 0], [0, 50], 1001, {"beta": 2, "gamma": 0.1})

    # Without a family, precedence order is used:
    # continuous -> discrete -> stochastic -> network -> ibm -> custom
    get_model("SIR")                       # continuous SIR
    get_model("NetworkSIR", family="network")
    get_model("SEIR", family="ibm")        # individual-based SEIR

    # Discover what is available
    list_models()
    # {'continuous': ['AgeStructuredSEIR', 'Dengue4Strain', 'EbolaSEIHFRV', 'SIR', ...],
    #  'discrete': [...], 'stochastic': [...], 'network': [...], 'ibm': [...]}

The registry also accepts the ``"network"`` family for
:class:`~epimodels.network.NetworkSIR`/:class:`~epimodels.network.NetworkSIS`,
and the ``"ibm"`` family for the individual-based models in
:mod:`epimodels.ibm`.

Registering custom models
-------------------------

Use the :func:`~epimodels.registry.register_model` decorator to make your own
models discoverable through the same API:

.. code-block:: python

    from epimodels.registry import register_model
    from epimodels.continuous import ContinuousModel

    @register_model("MySIR", family="custom")
    class MySIR(ContinuousModel):
        ...

    from epimodels.registry import get_model
    get_model("MySIR", family="custom")  # -> MySIR
