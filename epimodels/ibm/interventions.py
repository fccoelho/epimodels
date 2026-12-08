"""
Individual, layer, spatial, and parameter interventions for IBM simulations.

Extends the time-bounded intervention concept of :mod:`epimodels.interventions`
to individual-based models, supporting:
- Parameter overrides/scaling (:class:`ParameterIntervention`)
- Contact-layer closures or reductions (:class:`LayerIntervention`)
- Case isolation (:class:`IsolationIntervention`)
- Pulse or continuous targeted vaccination (:class:`VaccinationIntervention`)
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from epimodels.ibm.population import Population

__all__ = [
    "IBMIntervention",
    "ParameterIntervention",
    "LayerIntervention",
    "IsolationIntervention",
    "VaccinationIntervention",
]


class IBMIntervention:
    """
    Base class for time-bounded interventions in IBM simulations.

    Subclasses may override any subset of:
        - :meth:`prepare_run` — initialize immutable per-replicate run state
        - :meth:`modify_params` — alter effective parameter values during ``[start, end)``
        - :meth:`modify_layer_weights` — scale contact layers in :class:`MultiLayerMixing`
        - :meth:`modify_infectivity` — scale per-individual infectivity vector
        - :meth:`apply_step` — directly transition eligible individuals (e.g. vaccination)

    Args:
        start: Activation time (inclusive).
        end: Deactivation time (exclusive); ``None`` means active until end of simulation.
        name: Optional human-readable label.
    """

    def __init__(
        self,
        start: float,
        end: float | None = None,
        name: str | None = None,
    ) -> None:
        if end is not None and end <= start:
            raise ValueError(
                f"Intervention end ({end}) must be strictly greater than start ({start})"
            )
        self.start = float(start)
        self.end = float(end) if end is not None else None
        self.name = name or type(self).__name__

    def applies_at(self, t: float) -> bool:
        """Whether this intervention is active at time ``t``."""
        return t >= self.start and (self.end is None or t < self.end)

    def boundary_times(self) -> list[float]:
        """Exact timestamps where this intervention turns on or off."""
        times = [self.start]
        if self.end is not None:
            times.append(self.end)
        return times

    def prepare_run(self, population: Population, rng: np.random.Generator) -> Any:
        """Create per-replicate ephemeral state (keeps the intervention immutable)."""
        return None

    def modify_params(
        self, t: float, params: dict[str, Any], run_state: Any
    ) -> dict[str, Any]:
        """Return (possibly modified) parameter dict at time ``t``."""
        return params

    def modify_layer_weights(
        self, t: float, weights: dict[str, float], run_state: Any
    ) -> dict[str, float]:
        """Return (possibly modified) layer multiplier dict at time ``t``."""
        return weights

    def modify_infectivity(
        self,
        t: float,
        state: NDArray[np.int8],
        state_index: Mapping[str, int],
        population: Population,
        infectivity: NDArray[np.float64],
        run_state: Any,
    ) -> NDArray[np.float64]:
        """Return (possibly modified) per-individual infectiousness array at time ``t``."""
        return infectivity

    def apply_step(
        self,
        t: float,
        dt: float,
        state: NDArray[np.int8],
        state_index: Mapping[str, int],
        population: Population,
        rng: np.random.Generator,
        run_state: Any,
    ) -> NDArray[np.int64]:
        """
        Apply direct individual state transitions over interval ``[t, t + dt)``.

        Mutates ``state`` in place and returns the 1D array of modified individual
        indices so the simulation engine can update dwell-time schedules.
        """
        return np.empty(0, dtype=np.int64)


class ParameterIntervention(IBMIntervention):
    """
    Time-bounded modification of a model parameter (mirrors
    :class:`~epimodels.interventions.Intervention`).

    Exactly one of ``factor`` (multiplicative) or ``new_value`` (absolute override)
    must be supplied.
    """

    def __init__(
        self,
        parameter: str,
        start: float,
        end: float | None = None,
        factor: float | None = None,
        new_value: float | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(start=start, end=end, name=name or f"param:{parameter}")
        if (factor is None) == (new_value is None):
            raise ValueError(
                f"ParameterIntervention for '{parameter}' must define exactly one of "
                "'factor' or 'new_value'"
            )
        if factor is not None and factor < 0:
            raise ValueError(f"factor must be non-negative, got {factor}")
        if new_value is not None and new_value < 0:
            raise ValueError(f"new_value must be non-negative, got {new_value}")
        self.parameter = parameter
        self.factor = float(factor) if factor is not None else None
        self.new_value = float(new_value) if new_value is not None else None

    def modify_params(
        self, t: float, params: dict[str, Any], run_state: Any
    ) -> dict[str, Any]:
        if not self.applies_at(t) or self.parameter not in params:
            return params
        updated = dict(params)
        base = updated[self.parameter]
        if isinstance(base, (int, float, np.floating)):
            updated[self.parameter] = (
                float(base) * self.factor if self.factor is not None else self.new_value
            )
        return updated


class LayerIntervention(IBMIntervention):
    """
    Scale the contact weight of a named mixing layer during ``[start, end)``.

    For example, closing schools from day 15 to day 60:
    ``LayerIntervention("school", start=15, end=60, factor=0.0)``.
    """

    def __init__(
        self,
        layer: str,
        start: float,
        end: float | None = None,
        factor: float = 0.0,
        name: str | None = None,
    ) -> None:
        super().__init__(start=start, end=end, name=name or f"layer:{layer}")
        if factor < 0:
            raise ValueError(f"factor must be non-negative, got {factor}")
        self.layer = layer
        self.factor = float(factor)

    def modify_layer_weights(
        self, t: float, weights: dict[str, float], run_state: Any
    ) -> dict[str, float]:
        if not self.applies_at(t):
            return weights
        updated = dict(weights)
        updated[self.layer] = updated.get(self.layer, 1.0) * self.factor
        return updated


class IsolationIntervention(IBMIntervention):
    """
    Reduce the infectiousness of compliant individuals in selected states.

    Args:
        infectious_states: Compartment names subject to isolation (default ``("I",)``).
        start: Activation time.
        end: Deactivation time (``None`` for remainder of run).
        effectiveness: Fractional reduction in transmission (0 = none, 1 = complete).
        compliance: Fraction of individuals who comply with isolation (drawn once
            per replicate so compliance is persistent per individual).
        filter_fn: Optional predicate ``(population) -> bool mask`` to target
            specific subpopulations (e.g. age or geographic zone).
    """

    def __init__(
        self,
        infectious_states: Sequence[str] = ("I",),
        start: float = 0.0,
        end: float | None = None,
        effectiveness: float = 0.8,
        compliance: float = 1.0,
        filter_fn: Callable[[Population], NDArray[np.bool_]] | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(start=start, end=end, name=name or "isolation")
        if not 0.0 <= effectiveness <= 1.0:
            raise ValueError(f"effectiveness must be in [0, 1], got {effectiveness}")
        if not 0.0 <= compliance <= 1.0:
            raise ValueError(f"compliance must be in [0, 1], got {compliance}")
        self.infectious_states = tuple(infectious_states)
        self.effectiveness = float(effectiveness)
        self.compliance = float(compliance)
        self.filter_fn = filter_fn

    def prepare_run(self, population: Population, rng: np.random.Generator) -> NDArray[np.bool_]:
        mask = rng.random(population.n_individuals) < self.compliance
        if self.filter_fn is not None:
            target_mask = np.asarray(self.filter_fn(population), dtype=bool)
            mask &= target_mask
        return mask

    def modify_infectivity(
        self,
        t: float,
        state: NDArray[np.int8],
        state_index: Mapping[str, int],
        population: Population,
        infectivity: NDArray[np.float64],
        run_state: Any,
    ) -> NDArray[np.float64]:
        if not self.applies_at(t):
            return infectivity
        state_codes = [state_index[s] for s in self.infectious_states if s in state_index]
        if not state_codes:
            return infectivity
        in_iso_state = np.isin(state, state_codes)
        compliant = (
            run_state
            if isinstance(run_state, np.ndarray)
            else np.ones(len(state), dtype=bool)
        )
        isolated = in_iso_state & compliant
        if not isolated.any():
            return infectivity
        out = infectivity.copy()
        out[isolated] *= 1.0 - self.effectiveness
        return out


@dataclass
class _VaccinationRunState:
    pulse_applied: bool = False
    eligible_mask: NDArray[np.bool_] | None = None


class VaccinationIntervention(IBMIntervention):
    """
    Targeted pulse or continuous vaccination campaign.

    Moves eligible individuals from ``source_state`` (default ``"S"``) to
    ``target_state`` (default ``"R"``). Supports optional spatial or demographic
    targeting via ``filter_fn(population) -> bool mask``.

    Exactly one of ``fraction`` (one-time pulse at ``start``) or ``rate``
    (continuous per-capita hazard during ``[start, end)``) must be given.

    Args:
        start: Campaign start time.
        end: Campaign end time (relevant for ``rate`` mode).
        rate: Continuous per-capita vaccination hazard rate.
        fraction: One-time fraction of eligible ``source_state`` individuals vaccinated.
        target_state: Immune destination compartment (default ``"R"``).
        source_state: Eligible origin compartment (default ``"S"``).
        efficacy: Probability that a vaccinated individual achieves protection (0..1).
        filter_fn: Optional predicate ``(population) -> bool mask`` (e.g.,
            ``lambda pop: pop.attributes["age"] >= 60`` or a specific geographic zone).
    """

    def __init__(
        self,
        start: float,
        end: float | None = None,
        *,
        rate: float | None = None,
        fraction: float | None = None,
        target_state: str = "R",
        source_state: str = "S",
        efficacy: float = 1.0,
        filter_fn: Callable[[Population], NDArray[np.bool_]] | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(start=start, end=end, name=name or "vaccination")
        if (rate is None) == (fraction is None):
            raise ValueError(
                "VaccinationIntervention must define exactly one of 'rate' or 'fraction'"
            )
        if rate is not None and rate < 0:
            raise ValueError(f"rate must be non-negative, got {rate}")
        if fraction is not None and not 0.0 <= fraction <= 1.0:
            raise ValueError(f"fraction must be in [0, 1], got {fraction}")
        if not 0.0 <= efficacy <= 1.0:
            raise ValueError(f"efficacy must be in [0, 1], got {efficacy}")

        self.rate = float(rate) if rate is not None else None
        self.fraction = float(fraction) if fraction is not None else None
        self.target_state = target_state
        self.source_state = source_state
        self.efficacy = float(efficacy)
        self.filter_fn = filter_fn

    def prepare_run(
        self, population: Population, rng: np.random.Generator
    ) -> _VaccinationRunState:
        mask = (
            np.asarray(self.filter_fn(population), dtype=bool)
            if self.filter_fn is not None
            else None
        )
        return _VaccinationRunState(pulse_applied=False, eligible_mask=mask)

    def apply_step(
        self,
        t: float,
        dt: float,
        state: NDArray[np.int8],
        state_index: Mapping[str, int],
        population: Population,
        rng: np.random.Generator,
        run_state: Any,
    ) -> NDArray[np.int64]:
        if self.source_state not in state_index or self.target_state not in state_index:
            return np.empty(0, dtype=np.int64)
        if not self.applies_at(t):
            return np.empty(0, dtype=np.int64)

        rs = run_state if isinstance(run_state, _VaccinationRunState) else _VaccinationRunState()
        src_code = state_index[self.source_state]
        dst_code = state_index[self.target_state]

        eligible = state == src_code
        if rs.eligible_mask is not None:
            eligible &= rs.eligible_mask
        cand = np.flatnonzero(eligible)
        if cand.size == 0:
            if self.fraction is not None:
                rs.pulse_applied = True
            return np.empty(0, dtype=np.int64)

        if self.fraction is not None:
            if rs.pulse_applied:
                return np.empty(0, dtype=np.int64)
            rs.pulse_applied = True
            prob = self.fraction * self.efficacy
        else:
            assert self.rate is not None
            if dt <= 0.0:
                return np.empty(0, dtype=np.int64)
            prob = 1.0 - float(np.exp(-self.rate * self.efficacy * dt))

        if prob <= 0.0:
            return np.empty(0, dtype=np.int64)

        chosen = cand[rng.random(cand.size) < prob]
        if chosen.size > 0:
            state[chosen] = dst_code
        return chosen.astype(np.int64)
