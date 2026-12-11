"""
Built-in Individual-Based Model (IBM) counterparts of core ``epimodels`` models.

Provides individual-based versions of :class:`SIR`, :class:`SIS`, :class:`SIRS`,
:class:`SEIR`, and :class:`SEQIAHR`, all inheriting from :class:`IBMModel` and
compatible with any :class:`~epimodels.ibm.population.Population`,
:class:`~epimodels.ibm.mixing.MixingModel`, :class:`~epimodels.ibm.engines.IBMEngine`,
and :class:`~epimodels.ibm.interventions.IBMIntervention`.

Example:
    >>> from epimodels.ibm import SIR, EventDrivenEngine
    >>> model = SIR(engine=EventDrivenEngine())
    >>> model([990, 10, 0], [0, 80], 1000, {"beta": 0.3, "gamma": 0.1}, reps=10, seed=42)
    >>> model.summary()["attack_rate_mean"]
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from epimodels import BetaGammaR0Mixin
from epimodels.ibm.base import IBMModel
from epimodels.ibm.engines import IBMEngine
from epimodels.ibm.interventions import IBMIntervention
from epimodels.ibm.mixing import MixingModel
from epimodels.ibm.population import Population
from epimodels.ibm.rules import DwellTime, ProgressionRule, TransmissionRule

__all__ = ["SIR", "SIS", "SIRS", "SEIR", "SEQIAHR"]


# Module-level callables (picklable for ProcessPoolExecutor parallel replicates)
def _seqiahr_effective_beta(
    t: float, params: Mapping[str, Any], population: Population
) -> float:
    """Time-dependent quarantine-modulated transmission rate for SEQIAHR."""
    beta = float(params["beta"])
    chi = float(params["chi"])
    q = float(params["q"])
    r = float(params["r"])
    chi_t = chi * ((1.0 + float(np.tanh(t - q))) / 2.0) * (
        (1.0 - float(np.tanh(t - (q + r)))) / 2.0
    )
    return max(0.0, beta * (1.0 - chi_t))


def _seqiahr_symptomatic_prob(params: Mapping[str, Any]) -> float:
    """Probability (1 - p) of progressing from E to symptomatic I in SEQIAHR."""
    return max(0.0, 1.0 - float(params["p"]))


class SIR(BetaGammaR0Mixin, IBMModel):
    """
    Individual-based SIR (Susceptible-Infectious-Removed) model.

    State Variables:
        - S: Susceptible
        - I: Infectious
        - R: Removed

    Parameters:
        - beta (β): Transmission rate
        - gamma (γ): Recovery rate (used when ``recovery_dwell`` is ``None``)

    Args:
        population: Optional population or synthetic-population source.
        mixing: Optional :class:`MixingModel` (defaults to :class:`WellMixed`).
        engine: Optional :class:`IBMEngine` (defaults to :class:`DiscreteTimeEngine`).
        interventions: Optional sequence of :class:`IBMIntervention` objects.
        recovery_dwell: Optional custom :class:`DwellTime` replacing the default
            exponential recovery rate ``gamma``.
    """

    def __init__(
        self,
        population: Population | Any | None = None,
        mixing: MixingModel | None = None,
        engine: IBMEngine | None = None,
        interventions: Sequence[IBMIntervention] | None = None,
        recovery_dwell: DwellTime | None = None,
    ) -> None:
        super().__init__(
            population=population,
            mixing=mixing,
            engine=engine,
            interventions=interventions,
        )
        self.state_variables = OrderedDict(
            {"S": "Susceptible", "I": "Infectious", "R": "Removed"}
        )
        self.parameters = OrderedDict({"beta": r"$\beta$", "gamma": r"$\gamma$"})
        self.model_type = "SIR IBM"
        self.recovery_dwell = recovery_dwell

    def transmission_rules(self) -> list[TransmissionRule]:
        return [
            TransmissionRule(
                source="S",
                target="I",
                infectious_states={"I": 1.0},
                rate_param="beta",
                name="infection",
            )
        ]

    def progression_rules(self) -> list[ProgressionRule]:
        if self.recovery_dwell is not None:
            return [
                ProgressionRule(
                    source="I", target="R", dwell=self.recovery_dwell, name="recovery"
                )
            ]
        return [ProgressionRule(source="I", target="R", rate="gamma", name="recovery")]

    @property
    def diagram(self) -> str:
        return r"""flowchart LR
        S(Susceptible) -->|$$\beta$$| I(Infectious)
        I -->|$$\gamma$$| R(Removed)
        """


class SIS(BetaGammaR0Mixin, IBMModel):
    """
    Individual-based SIS (Susceptible-Infectious-Susceptible) model.

    State Variables:
        - S: Susceptible
        - I: Infectious

    Parameters:
        - beta (β): Transmission rate
        - gamma (γ): Recovery rate (returns individuals to S)
    """

    def __init__(
        self,
        population: Population | Any | None = None,
        mixing: MixingModel | None = None,
        engine: IBMEngine | None = None,
        interventions: Sequence[IBMIntervention] | None = None,
        recovery_dwell: DwellTime | None = None,
    ) -> None:
        super().__init__(
            population=population,
            mixing=mixing,
            engine=engine,
            interventions=interventions,
        )
        self.state_variables = OrderedDict({"S": "Susceptible", "I": "Infectious"})
        self.parameters = OrderedDict({"beta": r"$\beta$", "gamma": r"$\gamma$"})
        self.model_type = "SIS IBM"
        self.recovery_dwell = recovery_dwell

    def transmission_rules(self) -> list[TransmissionRule]:
        return [
            TransmissionRule(
                source="S",
                target="I",
                infectious_states={"I": 1.0},
                rate_param="beta",
                name="infection",
            )
        ]

    def progression_rules(self) -> list[ProgressionRule]:
        if self.recovery_dwell is not None:
            return [
                ProgressionRule(
                    source="I", target="S", dwell=self.recovery_dwell, name="recovery"
                )
            ]
        return [ProgressionRule(source="I", target="S", rate="gamma", name="recovery")]

    @property
    def diagram(self) -> str:
        return r"""flowchart LR
        S(Susceptible) -->|$$\beta$$| I(Infectious)
        I -->|$$\gamma$$| S
        """


class SIRS(BetaGammaR0Mixin, IBMModel):
    """
    Individual-based SIRS (Susceptible-Infectious-Removed-Susceptible) model.

    State Variables:
        - S: Susceptible
        - I: Infectious
        - R: Removed (temporarily immune)

    Parameters:
        - beta (β): Transmission rate
        - gamma (γ): Recovery rate
        - xi (ξ): Immunity waning rate (R -> S)
    """

    def __init__(
        self,
        population: Population | Any | None = None,
        mixing: MixingModel | None = None,
        engine: IBMEngine | None = None,
        interventions: Sequence[IBMIntervention] | None = None,
        recovery_dwell: DwellTime | None = None,
        waning_dwell: DwellTime | None = None,
    ) -> None:
        super().__init__(
            population=population,
            mixing=mixing,
            engine=engine,
            interventions=interventions,
        )
        self.state_variables = OrderedDict(
            {"S": "Susceptible", "I": "Infectious", "R": "Removed"}
        )
        self.parameters = OrderedDict(
            {"beta": r"$\beta$", "gamma": r"$\gamma$", "xi": r"$\xi$"}
        )
        self.model_type = "SIRS IBM"
        self.recovery_dwell = recovery_dwell
        self.waning_dwell = waning_dwell

    def transmission_rules(self) -> list[TransmissionRule]:
        return [
            TransmissionRule(
                source="S",
                target="I",
                infectious_states={"I": 1.0},
                rate_param="beta",
                name="infection",
            )
        ]

    def progression_rules(self) -> list[ProgressionRule]:
        rec = (
            ProgressionRule(source="I", target="R", dwell=self.recovery_dwell, name="recovery")
            if self.recovery_dwell is not None
            else ProgressionRule(source="I", target="R", rate="gamma", name="recovery")
        )
        wan = (
            ProgressionRule(source="R", target="S", dwell=self.waning_dwell, name="waning")
            if self.waning_dwell is not None
            else ProgressionRule(source="R", target="S", rate="xi", name="waning")
        )
        return [rec, wan]

    @property
    def diagram(self) -> str:
        return r"""flowchart LR
        S(Susceptible) -->|$$\beta$$| I(Infectious)
        I -->|$$\gamma$$| R(Removed)
        R -->|$$\xi$$| S
        """


class SEIR(BetaGammaR0Mixin, IBMModel):
    """
    Individual-based SEIR (Susceptible-Exposed-Infectious-Removed) model.

    State Variables:
        - S: Susceptible
        - E: Exposed (latent)
        - I: Infectious
        - R: Removed

    Parameters:
        - beta (β): Transmission rate
        - gamma (γ): Recovery rate
        - epsilon (ε): Incubation / latency exit rate (E -> I)
    """

    def __init__(
        self,
        population: Population | Any | None = None,
        mixing: MixingModel | None = None,
        engine: IBMEngine | None = None,
        interventions: Sequence[IBMIntervention] | None = None,
        latent_dwell: DwellTime | None = None,
        recovery_dwell: DwellTime | None = None,
    ) -> None:
        super().__init__(
            population=population,
            mixing=mixing,
            engine=engine,
            interventions=interventions,
        )
        self.state_variables = OrderedDict(
            {
                "S": "Susceptible",
                "E": "Exposed",
                "I": "Infectious",
                "R": "Removed",
            }
        )
        self.parameters = OrderedDict(
            {
                "beta": r"$\beta$",
                "gamma": r"$\gamma$",
                "epsilon": r"$\epsilon$",
            }
        )
        self.model_type = "SEIR IBM"
        self.latent_dwell = latent_dwell
        self.recovery_dwell = recovery_dwell

    def transmission_rules(self) -> list[TransmissionRule]:
        return [
            TransmissionRule(
                source="S",
                target="E",
                infectious_states={"I": 1.0},
                rate_param="beta",
                name="exposure",
            )
        ]

    def progression_rules(self) -> list[ProgressionRule]:
        lat = (
            ProgressionRule(source="E", target="I", dwell=self.latent_dwell, name="onset")
            if self.latent_dwell is not None
            else ProgressionRule(source="E", target="I", rate="epsilon", name="onset")
        )
        rec = (
            ProgressionRule(source="I", target="R", dwell=self.recovery_dwell, name="recovery")
            if self.recovery_dwell is not None
            else ProgressionRule(source="I", target="R", rate="gamma", name="recovery")
        )
        return [lat, rec]

    @property
    def diagram(self) -> str:
        return r"""flowchart LR
        S(Susceptible) -->|$$\beta$$| E(Exposed)
        E -->|$$\epsilon$$| I(Infectious)
        I -->|$$\gamma$$| R(Removed)
        """


class SEQIAHR(IBMModel):
    """
    Individual-based SEQIAHR COVID-19 model (Susceptible-Exposed-Infectious-
    Asymptomatic-Hospitalized-Removed, plus cumulative hospitalizations ``C``
    and deaths ``D``).

    Individual-based counterpart to :class:`~epimodels.continuous.models.SEQIAHR`
    and :class:`~epimodels.discrete.models.SEQIAHR` (Nana-Kyere et al., 2022,
    https://doi.org/10.1155/2022/9491847).

    Transitions:
        - ``S -> E``: driven by both ``I`` and ``A`` via frequency-dependent
          mixing with time-varying quarantine modulation
          :math:`\\beta (1 - \\chi(t))`, where :math:`\\chi(t)` switches on at
          day ``q`` and off at ``q + r`` via a smooth ``tanh`` window.
        - ``E -> I`` (probability ``1 - p``) and ``E -> A`` (probability ``p``) at rate ``alpha``.
        - ``I -> H`` at rate ``phi`` (incrementing cumulative counter ``C``) and
          ``I -> R`` at rate ``delta`` (competing risks).
        - ``A -> R`` at rate ``gamma``.
        - ``H -> R`` at rate ``rho`` and ``H -> D`` at rate ``mu`` (competing risks).

    Note:
        Mutually exclusive individual compartments are ``S, E, I, A, H, R, D``
        (summing to ``N`` at all times); ``C`` tracks cumulative entries into ``H``.
        Under :class:`WellMixed` (frequency-dependent), ``beta`` has the standard
        per-contact scale matching proportion-normalized continuous ``SEQIAHR``.
    """

    def __init__(
        self,
        population: Population | Any | None = None,
        mixing: MixingModel | None = None,
        engine: IBMEngine | None = None,
        interventions: Sequence[IBMIntervention] | None = None,
    ) -> None:
        super().__init__(
            population=population,
            mixing=mixing,
            engine=engine,
            interventions=interventions,
        )
        self.state_variables = OrderedDict(
            {
                "S": "Susceptible",
                "E": "Exposed",
                "I": "Infectious",
                "A": "Asymptomatic",
                "H": "Hospitalized",
                "R": "Removed",
                "C": "Cumulative hospitalizations",
                "D": "Cumulative deaths",
            }
        )
        self.counter_variables = {"C"}
        self.parameters = OrderedDict(
            {
                "chi": r"$\chi$",
                "phi": r"$\phi$",
                "beta": r"$\beta$",
                "rho": r"$\rho$",
                "delta": r"$\delta$",
                "gamma": r"$\gamma$",
                "alpha": r"$\alpha$",
                "mu": r"$\mu$",
                "p": "$p$",
                "q": "$q$",
                "r": "$r$",
            }
        )
        self.model_type = "SEQIAHR IBM"

    def transmission_rules(self) -> list[TransmissionRule]:
        return [
            TransmissionRule(
                source="S",
                target="E",
                infectious_states={"I": 1.0, "A": 1.0},
                rate_param=_seqiahr_effective_beta,
                name="exposure",
                time_varying=True,
            )
        ]

    def progression_rules(self) -> list[ProgressionRule]:
        return [
            ProgressionRule(
                source="E",
                targets={"I": _seqiahr_symptomatic_prob, "A": "p"},
                rate="alpha",
                name="latent_exit",
            ),
            ProgressionRule(
                source="I",
                target="H",
                rate="phi",
                counters=("C",),
                name="hospitalization",
            ),
            ProgressionRule(
                source="I",
                target="R",
                rate="delta",
                name="symptomatic_recovery",
            ),
            ProgressionRule(
                source="A",
                target="R",
                rate="gamma",
                name="asymptomatic_recovery",
            ),
            ProgressionRule(
                source="H",
                target="R",
                rate="rho",
                name="hospital_recovery",
            ),
            ProgressionRule(
                source="H",
                target="D",
                rate="mu",
                name="hospital_death",
            ),
        ]

    @property
    def diagram(self) -> str:
        return r"""flowchart LR
        S(Susceptible) -->|$$\beta(1-\chi(t))$$| E(Exposed)
        E -->|"$$\alpha(1-p)$$"| I(Infectious)
        E -->|$$\alpha p$$| A(Asymptomatic)
        I -->|$$\phi$$| H(Hospitalized)
        I -->|$$\delta$$| R(Removed)
        A -->|$$\gamma$$| R
        H -->|$$\rho$$| R
        H -->|$$\mu$$| D(Deaths)
        """
