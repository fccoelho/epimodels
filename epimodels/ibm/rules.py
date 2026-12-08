"""
Declarative disease transition rules and dwell-time distributions for IBM models.

Allows individual-based counterparts of compartmental models (SIR, SIS, SIRS,
SEIR, SEQIAHR, and custom extensions) to declare their transmission and
progression structure concisely while supporting both Markovian (exponential)
and non-Markovian (fixed, Gamma/Erlang, Weibull, custom) sojourn times across
both :class:`~epimodels.ibm.engines.DiscreteTimeEngine` and
:class:`~epimodels.ibm.engines.EventDrivenEngine`.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from epimodels.ibm.population import Population

__all__ = [
    "DwellTime",
    "ExponentialDwell",
    "FixedDwell",
    "GammaDwell",
    "WeibullDwell",
    "CallableDwell",
    "TransmissionRule",
    "ProgressionRule",
    "resolve_value",
]

ValueSpec = str | float | int | Callable[..., Any]


def _callable_arity(fn: Callable[..., Any]) -> int:
    """Count positional parameters of ``fn`` (returning 3 for ``*args``)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return 3
    positional = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return 3
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional += 1
    return positional


def resolve_value(
    spec: ValueSpec,
    t: float,
    params: Mapping[str, Any],
    population: Population,
) -> float | NDArray[np.float64]:
    """
    Resolve a parameter name, numeric literal, or callable into a float or array.

    Callables may accept:
        - 1 argument: ``fn(params)``
        - 2 arguments: ``fn(t, params)``
        - 3+ arguments (or ``*args``): ``fn(t, params, population)``
    """
    if isinstance(spec, str):
        if spec not in params:
            raise KeyError(f"Parameter '{spec}' not found in params")
        val = params[spec]
    elif callable(spec):
        arity = _callable_arity(spec)
        if arity <= 1:
            val = spec(params)
        elif arity == 2:
            val = spec(t, params)
        else:
            val = spec(t, params, population)
    else:
        val = spec

    if np.ndim(val) == 0:
        return float(val)
    return np.asarray(val, dtype=np.float64)


def _select_for_indices(
    value: float | NDArray[np.float64],
    indices: NDArray[np.int64],
    n_total: int,
) -> NDArray[np.float64]:
    """Broadcast a scalar or slice a length-``N`` array to match ``indices``."""
    k = indices.size
    if np.ndim(value) == 0:
        return np.full(k, float(value), dtype=np.float64)
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape == (n_total,):
        return arr[indices]
    if arr.shape == (k,):
        return arr
    raise ValueError(
        f"Resolved value has incompatible shape {arr.shape} for population size {n_total} "
        f"or selection size {k}"
    )


class DwellTime(ABC):
    """
    Abstract sojourn-time distribution for an individual compartment.

    When :attr:`is_memoryless` is True (exponential dwell time), engines can
    evaluate instantaneous exit hazards directly without scheduling per-individual
    exit timestamps. Non-memoryless distributions draw a sojourn duration on
    compartment entry and schedule the exit at ``t_entry + duration``.
    """

    is_memoryless: bool = False

    @abstractmethod
    def sample(
        self,
        indices: NDArray[np.int64],
        t: float,
        params: Mapping[str, Any],
        population: Population,
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        """Sample non-negative sojourn durations for individuals ``indices``."""
        ...

    def hazard_rate(
        self,
        indices: NDArray[np.int64],
        t: float,
        params: Mapping[str, Any],
        population: Population,
    ) -> NDArray[np.float64]:
        """Return instantaneous hazard rates for memoryless distributions."""
        raise NotImplementedError(
            f"{type(self).__name__} is not memoryless and has no constant hazard rate"
        )


class ExponentialDwell(DwellTime):
    """
    Memoryless exponential dwell time with hazard rate ``rate``.

    Matches compartmental ODE and CTMC sojourn assumptions (mean duration ``1 / rate``).
    """

    is_memoryless: bool = True

    def __init__(self, rate: ValueSpec) -> None:
        self.rate = rate

    def hazard_rate(
        self,
        indices: NDArray[np.int64],
        t: float,
        params: Mapping[str, Any],
        population: Population,
    ) -> NDArray[np.float64]:
        val = resolve_value(self.rate, t, params, population)
        rates = _select_for_indices(val, indices, population.n_individuals)
        return np.maximum(rates, 0.0)

    def sample(
        self,
        indices: NDArray[np.int64],
        t: float,
        params: Mapping[str, Any],
        population: Population,
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        rates = self.hazard_rate(indices, t, params, population)
        out = np.full(indices.size, np.inf, dtype=np.float64)
        pos = rates > 0.0
        if pos.any():
            out[pos] = rng.exponential(1.0 / rates[pos])
        return out


class FixedDwell(DwellTime):
    """Deterministic sojourn time of exact length ``duration``."""

    is_memoryless: bool = False

    def __init__(self, duration: ValueSpec) -> None:
        self.duration = duration

    def sample(
        self,
        indices: NDArray[np.int64],
        t: float,
        params: Mapping[str, Any],
        population: Population,
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        val = resolve_value(self.duration, t, params, population)
        durs = _select_for_indices(val, indices, population.n_individuals)
        if np.any(durs < 0.0):
            raise ValueError("FixedDwell duration must be non-negative")
        return durs


class GammaDwell(DwellTime):
    """
    Gamma (including Erlang when ``shape`` is integer) dwell-time distribution.

    Parameterized by ``mean`` and ``shape`` (:math:`k`), with scale
    :math:`\\theta = \\text{mean} / k`.
    """

    is_memoryless: bool = False

    def __init__(self, mean: ValueSpec, shape: ValueSpec = 2.0) -> None:
        self.mean = mean
        self.shape = shape

    def sample(
        self,
        indices: NDArray[np.int64],
        t: float,
        params: Mapping[str, Any],
        population: Population,
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        m_val = resolve_value(self.mean, t, params, population)
        k_val = resolve_value(self.shape, t, params, population)
        means = _select_for_indices(m_val, indices, population.n_individuals)
        shapes = _select_for_indices(k_val, indices, population.n_individuals)
        if np.any(means < 0.0) or np.any(shapes <= 0.0):
            raise ValueError("GammaDwell requires mean >= 0 and shape > 0")
        scales = means / shapes
        return np.asarray(rng.gamma(shapes, scales), dtype=np.float64)


class WeibullDwell(DwellTime):
    """Weibull dwell-time distribution with ``scale`` and ``shape`` parameters."""

    is_memoryless: bool = False

    def __init__(self, scale: ValueSpec, shape: ValueSpec = 2.0) -> None:
        self.scale = scale
        self.shape = shape

    def sample(
        self,
        indices: NDArray[np.int64],
        t: float,
        params: Mapping[str, Any],
        population: Population,
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        sc_val = resolve_value(self.scale, t, params, population)
        sh_val = resolve_value(self.shape, t, params, population)
        scales = _select_for_indices(sc_val, indices, population.n_individuals)
        shapes = _select_for_indices(sh_val, indices, population.n_individuals)
        if np.any(scales < 0.0) or np.any(shapes <= 0.0):
            raise ValueError("WeibullDwell requires scale >= 0 and shape > 0")
        return np.asarray(scales * rng.weibull(shapes), dtype=np.float64)


class CallableDwell(DwellTime):
    """
    Custom individual-level sojourn-time distribution backed by a user callable.

    Args:
        sampler: Callable ``(indices, t, params, population, rng) -> NDArray[np.float64]``
            returning one non-negative dwell duration per index in ``indices``.
    """

    is_memoryless: bool = False

    def __init__(
        self,
        sampler: Callable[
            [NDArray[np.int64], float, Mapping[str, Any], Population, np.random.Generator],
            NDArray[np.float64],
        ],
    ) -> None:
        self.sampler = sampler

    def sample(
        self,
        indices: NDArray[np.int64],
        t: float,
        params: Mapping[str, Any],
        population: Population,
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        durs = np.asarray(
            self.sampler(indices, t, params, population, rng), dtype=np.float64
        )
        if durs.shape != (indices.size,):
            raise ValueError(
                f"CallableDwell returned shape {durs.shape}, expected ({indices.size},)"
            )
        if np.any(durs < 0.0):
            raise ValueError("CallableDwell durations must be non-negative")
        return durs


@dataclass
class TransmissionRule:
    """
    Declarative interaction-driven transmission transition (e.g. ``S -> I`` or ``S -> E``).

    Attributes:
        source: Susceptible (or partially immune) source compartment name.
        target: Destination compartment name after infection.
        infectious_states: Mapping of infectious compartment name -> relative
            infectiousness multiplier (numeric literal, parameter name, or callable).
        rate_param: Transmission rate ``beta`` (parameter name, float, or callable).
        counters: Optional cumulative counter names incremented on each infection.
        name: Descriptive event label.
        time_varying: Set True if ``rate_param`` varies smoothly with time ``t``
            (automatically enabled when ``rate_param`` is a callable taking >= 2 args).
    """

    source: str
    target: str
    infectious_states: dict[str, ValueSpec]
    rate_param: ValueSpec = "beta"
    counters: tuple[str, ...] = ()
    name: str = "infection"
    time_varying: bool = False

    def __post_init__(self) -> None:
        if not self.infectious_states:
            raise ValueError("TransmissionRule requires at least one infectious state")
        if (
            not self.time_varying
            and callable(self.rate_param)
            and _callable_arity(self.rate_param) >= 2
        ):
            self.time_varying = True


@dataclass
class ProgressionRule:
    """
    Declarative spontaneous state progression, branching, or competing-risk rule.

    Examples:
        - Simple exponential recovery:
          ``ProgressionRule("I", target="R", rate="gamma")``
        - Non-exponential incubation period:
          ``ProgressionRule("E", target="I", dwell=GammaDwell(mean=4.0, shape=3))``
        - Branching on exit (e.g. ``SEQIAHR`` symptomatic vs asymptomatic):
          ``ProgressionRule("E", targets={"I": lambda p: 1 - p["p"], "A": "p"}, rate="alpha")``
        - Competing risks from the same compartment (e.g. ``I -> H`` and ``I -> R``):
          declare two ``ProgressionRule``s sharing ``source="I"``.

    Attributes:
        source: Origin compartment name.
        target: Single destination compartment (mutually exclusive with ``targets``).
        targets: Mapping ``{dest_state: branch_probability}`` for branching exits.
        rate: Shorthand for ``ExponentialDwell(rate)`` (mutually exclusive with ``dwell``).
        dwell: Explicit :class:`DwellTime` instance.
        counters: Cumulative counter names incremented whenever this rule fires.
        branch_counters: Optional per-branch counter names ``{dest_state: (counter, ...)}``.
        name: Descriptive rule name.
        time_varying: Whether the rate varies smoothly with time ``t``.
    """

    source: str
    target: str | None = None
    targets: dict[str, ValueSpec] | None = None
    rate: ValueSpec | None = None
    dwell: DwellTime | None = None
    counters: tuple[str, ...] = ()
    branch_counters: dict[str, tuple[str, ...]] = field(default_factory=dict)
    name: str | None = None
    time_varying: bool = False

    def __post_init__(self) -> None:
        if (self.target is None) == (self.targets is None):
            raise ValueError(
                f"ProgressionRule from '{self.source}' must specify exactly one of "
                "'target' or 'targets'"
            )
        if self.targets is not None and not self.targets:
            raise ValueError(f"ProgressionRule from '{self.source}' has empty 'targets'")

        if (self.rate is None) == (self.dwell is None):
            raise ValueError(
                f"ProgressionRule from '{self.source}' must specify exactly one of "
                "'rate' or 'dwell'"
            )
        if self.rate is not None:
            self.dwell = ExponentialDwell(self.rate)
            if not self.time_varying and callable(self.rate) and _callable_arity(self.rate) >= 2:
                self.time_varying = True

        if self.name is None:
            dest_desc = self.target if self.target is not None else "/".join(self.targets or ())
            self.name = f"{self.source}->{dest_desc}"

    @property
    def is_memoryless(self) -> bool:
        """Whether this rule uses a memoryless exponential dwell time."""
        assert self.dwell is not None
        return self.dwell.is_memoryless

    @property
    def destination_names(self) -> tuple[str, ...]:
        """All possible destination compartment names for this rule."""
        if self.target is not None:
            return (self.target,)
        assert self.targets is not None
        return tuple(self.targets.keys())

    def resolve_branch_probabilities(
        self,
        t: float,
        params: Mapping[str, Any],
        population: Population,
    ) -> tuple[tuple[str, ...], NDArray[np.float64]]:
        """Resolve destination names and normalized branching probabilities."""
        if self.target is not None:
            return (self.target,), np.array([1.0], dtype=np.float64)
        assert self.targets is not None
        names = tuple(self.targets.keys())
        probs = np.empty(len(names), dtype=np.float64)
        for i, dest in enumerate(names):
            v = resolve_value(self.targets[dest], t, params, population)
            probs[i] = float(v) if np.ndim(v) == 0 else float(np.mean(v))
        if np.any(probs < 0.0):
            raise ValueError(
                f"Branch probabilities for rule '{self.name}' must be non-negative, got {probs}"
            )
        total = float(probs.sum())
        if total <= 0.0:
            raise ValueError(
                f"Branch probabilities for rule '{self.name}' must sum to > 0, got {probs}"
            )
        return names, probs / total

    def counters_for(self, destination: str) -> tuple[str, ...]:
        """Return all cumulative counter names incremented upon entering ``destination``."""
        extra = self.branch_counters.get(destination, ())
        if not extra:
            return self.counters
        return self.counters + extra
