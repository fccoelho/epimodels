Individual-Based Models (IBM)
=============================

The :mod:`epimodels.ibm` sub-package provides individual-based counterparts of
the compartmental models in ``epimodels``. Instead of tracking *counts* in
well-mixed compartments, every person in the population is simulated
explicitly, which makes it possible to represent heterogeneous contact
patterns, real geographic space, non-exponential sojourn times, and
individual-level interventions that compartmental models can only
approximate. For background on individual-based epidemic simulation, see
Hunter et al. (2018) and the *Covasim* overview of Kerr et al. (2021).

The sub-package is organized around five pluggable components:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Component
     - Module
     - Purpose
   * - Population
     - :mod:`epimodels.ibm.population`
     - Structure-of-Arrays container of individuals with attributes, groups
       and (optionally) coordinates and spatial zones; adapters for
       ``pandas``/``geopandas`` and synthetic-population generators.
   * - Mixing
     - :mod:`epimodels.ibm.mixing`
     - Computes each individual's force of infection: well-mixed, group-based
       (household/school/work), spatial kernels, mobility matrices, contact
       networks, or multi-layer combinations.
   * - Rules
     - :mod:`epimodels.ibm.rules`
     - Declarative transmission and progression rules with Markovian
       (exponential) or non-Markovian (fixed, Gamma, Weibull, custom) dwell
       times.
   * - Engines
     - :mod:`epimodels.ibm.engines`
     - Interchangeable simulators: vectorized
       :class:`~epimodels.ibm.engines.DiscreteTimeEngine` and exact
       continuous-time :class:`~epimodels.ibm.engines.EventDrivenEngine`.
   * - Interventions
     - :mod:`epimodels.ibm.interventions`
     - Time-bounded parameter changes, layer closures, case isolation, and
       targeted vaccination campaigns.

All built-in models inherit from :class:`~epimodels.ibm.base.IBMModel`,
which in turn inherits from :class:`~epimodels.BaseModel`, so they follow
the usual library conventions (``model(...)``, ``traces``, ``summary()``,
``plot_traces()``, ``to_dataframe()``, registry and serialization support).

Quick start
-----------

.. code-block:: python

    from epimodels.ibm import SIR, EventDrivenEngine

    model = SIR(engine=EventDrivenEngine())
    model(
        [990, 10, 0],              # initial S, I, R counts
        [0, 80],                   # simulation time range
        1000,                      # population size (homogeneous, well-mixed)
        {"beta": 0.3, "gamma": 0.1},
        reps=10,                   # stochastic replicates
        seed=42,
    )
    model.traces["I"].shape        # (10, 101) — replicates x time grid
    model.summary()["attack_rate_mean"]
    model.plot_traces("I")

Built-in models
---------------

Individual-based versions of the classic compartmental models are provided:
:class:`~epimodels.ibm.models.SIR`, :class:`~epimodels.ibm.models.SIS`,
:class:`~epimodels.ibm.models.SIRS`, :class:`~epimodels.ibm.models.SEIR`,
and :class:`~epimodels.ibm.models.SEQIAHR` (with quarantine, hospitalization
and cumulative counters). They are registered in the model registry under
the ``"ibm"`` family, so registry and serialization machinery work unchanged:

.. code-block:: python

    from epimodels import get_model

    SEIRIBM = get_model("SEIR", family="ibm")
    model = SEIRIBM()

Age-structured counterparts are provided as well:
:class:`~epimodels.ibm.age_structured.AgeStructuredSIR` and
:class:`~epimodels.ibm.age_structured.AgeStructuredSEIR`, in which contact
rates follow an age-group contact matrix through
:class:`~epimodels.ibm.mixing.AgeContactMatrixMixing`, with :math:`R_0` from
the next-generation operator and ``scale_beta_for_r0`` calibration. See
:doc:`Examples/IBM_Age_Structured_SynthPop` for a worked example on a
synthetic population generated with
`synthpop_br <https://github.com/Mosqlimate-project/synthetic-pop>`_.

Populations
-----------

With no population argument, models create a homogeneous population of size
``totpop`` on call (as in the quick start). Real structure is added by
constructing a :class:`~epimodels.ibm.population.Population` explicitly:

.. code-block:: python

    import numpy as np
    from epimodels.ibm import Population

    rng = np.random.default_rng(99)
    n = 200
    pop = Population.from_arrays(
        attributes={"age": rng.integers(5, 80, size=n)},
        groups={
            "household": np.repeat(np.arange(50), 4),           # 50 households of 4
            "workplace": np.where(rng.random(n) < 0.6,
                                  rng.integers(0, 10, size=n), -1),  # -1 = no workplace
        },
        coordinates=rng.uniform(0.0, 10.0, size=(n, 2)),        # planar km
        zone_ids=np.repeat(["ZoneA", "ZoneB", "ZoneC", "ZoneD"], 50),
    )

``groups`` entries with label ``-1`` are treated as missing membership (e.g.
unemployed individuals), and zone labels may be any hashable (strings,
integers, ...). When coordinates are geographic (longitude/latitude), pass
``crs="EPSG:4326"`` (or any geographic CRS); distances are then computed
with the Haversine formula in kilometres instead of Euclidean distance.
Use ``pairwise_distances`` / ``haversine_distance_matrix`` for direct
distance computations.

DataFrames and synthetic populations
------------------------------------

``Population.from_dataframe`` duck-types ``pandas.DataFrame`` and
``geopandas.GeoDataFrame`` (no hard GIS import). Coordinate columns are
resolved from explicit ``x_col``/``y_col``, a point ``geometry`` column
(inheriting ``df.crs``), or common ``lon``/``lat``/``x``/``y`` column pairs;
``group_cols`` become mixing groups:

.. code-block:: python

    pop = Population.from_dataframe(
        df_people,
        x_col="lon", y_col="lat",
        zone_col="neighborhood",
        group_cols={"household": "hh_id", "school": "school_id"},
        crs="EPSG:4326",
    )

For integration with external synthetic-population generators over real
geographic spaces, :class:`~epimodels.ibm.population.SyntheticPopulationProtocol`
defines the expected contract, and ``Population.from_synthetic`` accepts
``Population``, DataFrame/GeoDataFrame, or protocol objects — this is also
the entry point used internally when a population is passed to a model
constructor or ``__call__``.

For `synthpop_br <https://github.com/Mosqlimate-project/synthetic-pop>`_
(Mosqlimate synthetic populations over IBGE Census 2022) there is a concrete
adapter: ``Population.from_synthpop`` accepts the ``SyntheticPopulation``
object, its ``individuos``/``domicilios`` tables, or a saved ``.gpkg`` path,
mapping ``idade`` to ages, ``id_domicilio`` to households, ``cod_setor`` to
census-tract zones and dwelling coordinates (EPSG:4326) to geographic space.

Mixing models
-------------

The mixing model computes each individual's instantaneous force of
infection. All mixing classes support exact transmission-tree attribution
via ``sample_infector``.

``WellMixed``
  Homogeneous random mixing (default).

``GroupMixing(group)``
  Mixing within groups of a named group column, e.g. households or schools:

  .. code-block:: python

      from epimodels.ibm import GroupMixing

      mixing = GroupMixing("household")

``AgeContactMatrixMixing``
  Age-structured mixing driven by an :math:`(A, A)` contact matrix over
  age-group bounds — the force of infection mirrors
  :class:`~epimodels.continuous.age_structured.AgeStructuredSEIR`,
  :math:`\lambda_i = \beta \sum_j C_{a_i j} I_j / N_j`. Ages are read from a
  population attribute (default ``"age"``); with no matrix given, a
  POLYMOD-shaped one is generated for the population's actual age pyramid:

  .. code-block:: python

      from epimodels.ibm import AgeContactMatrixMixing

      mixing = AgeContactMatrixMixing(age_bounds=(0, 20, 60))

``SpatialKernelMixing``
  Distance-decay mixing over coordinates — either between individuals
  (sparse ``cKDTree`` cutoffs, exact Euclidean or Haversine km) or between
  zone centroids (``use_zones=True``), in :math:`O(N + Z^2)`:

  .. code-block:: python

      from epimodels.ibm import SpatialKernelMixing

      spatial = SpatialKernelMixing(kernel="exponential", scale=2.0, cutoff=10.0)
      zones = SpatialKernelMixing(scale=50.0, use_zones=True)  # km, geographic CRS

  Kernels: ``"exponential"``, ``"gaussian"``, ``"power_law"``, ``"cutoff"``
  or a custom callable ``f(distances) -> weights``.

``MobilityMatrixMixing(M)``
  Origin–destination commuting between zones through a dense or sparse
  matrix ``M`` (rows = origin zone, columns = destination zone).

``NetworkMixing(graph)``
  Contact-network mixing backed by a sparse CSR adjacency. Accepts
  ``scipy.sparse`` matrices, NumPy adjacency arrays, adjacency dicts, or
  duck-typed NetworkX graphs (without requiring ``networkx``). Use
  ``normalize_by_degree=True`` for frequency-dependent transmission.

``MultiLayerMixing``
  Combines layers with weights, e.g. 50% household, 30% workplace, 20%
  spatial:

  .. code-block:: python

      from epimodels.ibm import GroupMixing, MultiLayerMixing, SpatialKernelMixing

      mixing = MultiLayerMixing([
          ("household", GroupMixing("household"), 0.5),
          ("workplace", GroupMixing("workplace"), 0.3),
          ("spatial", SpatialKernelMixing(scale=2.0, use_zones=True), 0.2),
      ])

Layer weights can be changed over time with a
:class:`~epimodels.ibm.interventions.LayerIntervention` (see below).

Simulation engines
------------------

Two interchangeable engines implement the :class:`~epimodels.ibm.engines.IBMEngine`
interface:

``DiscreteTimeEngine(dt=1.0)``
  Vectorized Structure-of-Arrays stepping with exact step hazard
  probabilities :math:`1 - e^{-\\lambda \\Delta t}`, exact competing-risk
  branching and non-exponential dwell-time support. Scales efficiently to
  large synthetic populations.

``EventDrivenEngine(max_step=None)``
  Exact continuous-time simulator combining Gillespie hazard stepping for
  Markovian transitions with a min-heap scheduler for non-exponential dwell
  times, and exact intervention boundaries. ``max_step`` optionally caps the
  internal step size for output/animation purposes.

The engine may be set at construction (``SIR(engine=EventDrivenEngine())``)
or per call (``model(..., engine=DiscreteTimeEngine(dt=0.5))``).

Outputs
-------

After a run, IBM models expose the same analysis API as CTMC models, plus
individual-level extras:

.. code-block:: python

    model.get_mean()            # mean trajectory across replicates
    model.get_variance()        # variance across replicates
    model.get_quantiles(0.95)   # 95% quantile band
    model.get_replicate(0)      # single replicate as dict
    model.to_dataframe()        # pandas DataFrame of traces
    model.summary()             # peak, attack rate, extinction probability, ...

With spatial populations, per-zone trajectories and final individual states
are available:

.. code-block:: python

    model(
        {"I": [0, 1, 2, 3, 4]},    # seed individuals 0–4 (dict syntax)
        [0, 60],
        params={"beta": 0.6, "epsilon": 0.25, "gamma": 0.1},
        seed=42,
        record_events=True,        # transmission tree
        record_zones=True,         # per-zone counts
    )

    model.get_zone_traces()         # {zone: {"time": ..., "S": ..., "I": ...}}
    model.get_final_population()    # DataFrame of individuals + final state
    model.get_final_population(as_geodataframe=True)  # GeoDataFrame variant

Transmission trees and empirical Rt
-----------------------------------

With ``record_events=True`` every transmission is attributed to its infector
and mixing layer, producing an :class:`~epimodels.ibm.engines.EventLog`:

.. code-block:: python

    log = model.get_event_log(0)
    log.to_dataframe()                       # times, infector, infectee, layer, zone
    log.secondary_cases                      # {infector_index: n_secondary}
    log.generation_intervals                 # serial/generation interval sample
    times, rt = model.empirical_rt(window=5)  # empirical case-reproduction number

Initial seeds are tracked separately (``log.initial_infected``) so that
reproduction numbers and generation intervals are computed without bias.

Interventions
-------------

Individual-level interventions mirror :mod:`epimodels.interventions` but act
on persons and contact layers. All are time-bounded (``start``, ``end``):

``ParameterIntervention(parameter, start, end, factor=...|new_value=...)``
  Multiply or override a parameter while active (e.g. reduce ``beta`` by 40%).

``LayerIntervention(layer, start, end, factor=0.0)``
  Close or scale a named mixing layer — e.g. school closures:

  .. code-block:: python

      from epimodels.ibm import (
          LayerIntervention, SEIR, DiscreteTimeEngine, MultiLayerMixing, GroupMixing,
      )

      mixing = MultiLayerMixing([
          ("school", GroupMixing("school"), 0.4),
          ("household", GroupMixing("household"), 0.6),
      ])
      model = SEIR(
          population=pop,
          mixing=mixing,
          engine=DiscreteTimeEngine(dt=0.5),
          interventions=[LayerIntervention("school", start=15, end=60, factor=0.0)],
      )

``IsolationIntervention(start, end, effectiveness, compliance, filter_fn=...)``
  Reduce the infectiousness of compliant individuals in given states;
  compliance is drawn once per replicate so it persists per individual, and
  ``filter_fn(population) -> bool mask`` targets subpopulations.

``VaccinationIntervention(start, end, rate=...|fraction=..., ...)``

  Pulse (``fraction``) or continuous (``rate``) vaccination moving eligible
  individuals from ``source_state`` (default ``"S"``) to ``target_state``
  (default ``"R"``), with ``efficacy`` and demographic/spatial targeting:

  .. code-block:: python

      from epimodels.ibm import VaccinationIntervention

      campaign = VaccinationIntervention(
          start=10, end=40,
          rate=0.02,                                  # per-capita hazard
          efficacy=0.9,
          filter_fn=lambda pop: pop.attributes["age"] >= 60,   # elderly first
      )

Custom models
-------------

New individual-based models are declared by subclassing
:class:`~epimodels.ibm.base.IBMModel` and returning declarative rules —
transmission is interaction-driven, progression is spontaneous, and both
accept non-exponential dwell times:

.. code-block:: python

    from collections import OrderedDict
    from epimodels.ibm import IBMModel, GammaDwell, ProgressionRule, TransmissionRule

    class SEIRS(IBMModel):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.state_variables = OrderedDict(
                {"S": "Susceptible", "E": "Exposed", "I": "Infectious", "R": "Removed"}
            )
            self.parameters = OrderedDict(
                {"beta": r"$\beta$", "epsilon": r"$\epsilon$",
                 "gamma": r"$\gamma$", "xi": r"$\xi$"}
            )
            self.model_type = "SEIRS IBM"

        def transmission_rules(self):
            return [
                TransmissionRule(source="S", target="E",
                                 infectious_states={"I": 1.0},
                                 rate_param="beta", name="infection")
            ]

        def progression_rules(self):
            return [
                ProgressionRule(source="E", target="I",
                                dwell=GammaDwell(mean=4.0, shape=3), name="incubation"),
                ProgressionRule(source="I", target="R", rate="gamma", name="recovery"),
                ProgressionRule(source="R", target="S", rate="xi", name="waning"),
            ]

Dwell-time distributions: ``ExponentialDwell(rate)`` (Markovian, matching the
ODE/CTMC assumptions), ``FixedDwell(duration)``, ``GammaDwell(mean, shape)``,
``WeibullDwell(scale, shape)`` and ``CallableDwell(fn)`` for arbitrary
sojourn distributions. ``ProgressionRule`` also supports branching
(destinations with probabilities) and competing risks, and cumulative
counter variables (like SEQIAHR's hospitalizations ``C``) can be attached to
transmission rules via ``counters``.

For behaviour that does not fit the declarative rules — demography, behavior
feedback, custom logging — override the :meth:`~epimodels.ibm.base.IBMModel.on_step`
hook, which runs after each discrete step or event.

Registry and serialization
--------------------------

Built-in IBM models are registered under the ``"ibm"`` family, so the
standard tooling works unchanged:

.. code-block:: python

    from epimodels import get_model, list_models
    from epimodels.io import save_model, load_model

    list_models()["ibm"]              # ['SIR', 'SIS', 'SIRS', 'SEIR', 'SEQIAHR',
                                      #  'AgeStructuredSIR', 'AgeStructuredSEIR']
    model = get_model("SEIR", family="ibm")()

    model.simulate([998, 1, 1, 0], [0, 60], 1000, {"beta": 0.5, "epsilon": 0.25, "gamma": 0.1})
    save_model(model, "seir_ibm.json")
    clone = load_model("seir_ibm.json")

Custom ``IBMModel`` subclasses work with ``@register_model`` and module-path
fallback reconstruction like any other model family.

Note:
    IBM simulations are stochastic; pass ``reps=N`` (and a ``seed``) for
    replicate statistics. Replicates can be parallelized with ``n_jobs > 1``
    (process-based). ``record_events=True`` keeps the full transmission tree
    in memory — expect higher memory use on long epidemics in large
    populations.

References
----------

* Hunter, E., Mac Namee, B., & Kelleher, J. D. (2018). A taxonomy for
  agent-based models in human infectious disease epidemiology.
  *Journal of Artificial Societies and Social Simulation*, 21(3), 3.
  doi:`10.18564/jasss.3701 <https://doi.org/10.18564/jasss.3701>`_
* Kerr, C. C., Stuart, R. M., Mistry, D., Abeysuriya, R. T., Rosenfeld, K.,
  Hart, G. R., ... & Klein, D. J. (2021). Covasim: an agent-based model of
  COVID-19 dynamics and interventions. *PLOS Computational Biology*,
  17(7), e1009021. doi:`10.1371/journal.pcbi.1009021
  <https://doi.org/10.1371/journal.pcbi.1009021>`_
* Gillespie, D. T. (1977). Exact stochastic simulation of coupled chemical
  reactions. *The Journal of Physical Chemistry*, 81(25), 2340–2361.
  doi:`10.1021/j100540a008 <https://doi.org/10.1021/j100540a008>`_
