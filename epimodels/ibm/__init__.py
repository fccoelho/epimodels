"""
Individual-Based Model (IBM) sub-package for ``epimodels``.

Provides a modular foundation for building individual-based counterparts of
epidemiological models in ``epimodels`` and coupling them to synthetic
populations over real geographic spaces.
"""

from epimodels.ibm.age_structured import AgeStructuredSEIR, AgeStructuredSIR
from epimodels.ibm.base import IBMModel
from epimodels.ibm.engines import (
    DiscreteTimeEngine,
    EventDrivenEngine,
    EventLog,
    IBMEngine,
    IBMTrajectory,
)
from epimodels.ibm.interventions import (
    IBMIntervention,
    IsolationIntervention,
    LayerIntervention,
    ParameterIntervention,
    VaccinationIntervention,
)
from epimodels.ibm.mixing import (
    AgeContactMatrixMixing,
    GroupMixing,
    MixingModel,
    MobilityMatrixMixing,
    MultiLayerMixing,
    NetworkMixing,
    SpatialKernelMixing,
    WellMixed,
)
from epimodels.ibm.models import SEIR, SEQIAHR, SIR, SIRS, SIS
from epimodels.ibm.population import (
    Population,
    SpatialInfo,
    SyntheticPopulationProtocol,
    haversine_distance_matrix,
    pairwise_distances,
)
from epimodels.ibm.rules import (
    CallableDwell,
    DwellTime,
    ExponentialDwell,
    FixedDwell,
    GammaDwell,
    ProgressionRule,
    TransmissionRule,
    WeibullDwell,
)

__all__ = [
    # Base & built-in models
    "IBMModel",
    "SIR",
    "SIS",
    "SIRS",
    "SEIR",
    "SEQIAHR",
    "AgeStructuredSIR",
    "AgeStructuredSEIR",
    # Population & space
    "Population",
    "SpatialInfo",
    "SyntheticPopulationProtocol",
    "haversine_distance_matrix",
    "pairwise_distances",
    # Mixing structures
    "MixingModel",
    "WellMixed",
    "GroupMixing",
    "SpatialKernelMixing",
    "MobilityMatrixMixing",
    "NetworkMixing",
    "MultiLayerMixing",
    "AgeContactMatrixMixing",
    # Rules & dwell times
    "DwellTime",
    "ExponentialDwell",
    "FixedDwell",
    "GammaDwell",
    "WeibullDwell",
    "CallableDwell",
    "TransmissionRule",
    "ProgressionRule",
    # Engines & trajectories
    "IBMEngine",
    "DiscreteTimeEngine",
    "EventDrivenEngine",
    "IBMTrajectory",
    "EventLog",
    # Interventions
    "IBMIntervention",
    "ParameterIntervention",
    "LayerIntervention",
    "IsolationIntervention",
    "VaccinationIntervention",
]
