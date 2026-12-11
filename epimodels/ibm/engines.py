"""
Simulation engines and trajectory containers for Individual-Based Models (IBMs).

Provides two interchangeable engines behind the unified :class:`IBMEngine` interface:

- :class:`DiscreteTimeEngine`: vectorized Structure-of-Arrays (SoA) discrete-time
  stepping with exact step hazard probabilities :math:`1 - e^{-\\lambda \\Delta t}`,
  exact competing-risk branching, and non-exponential dwell-time support. Scales
  efficiently to large synthetic populations.
- :class:`EventDrivenEngine`: exact continuous-time individual-level event-driven
  simulator combining Gillespie hazard stepping for Markovian transitions with a
  min-heap scheduler for non-exponential dwell times and exact intervention boundaries.
"""

from __future__ import annotations

import heapq
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from epimodels.ibm.interventions import IBMIntervention, VaccinationIntervention
from epimodels.ibm.mixing import MixingModel, MultiLayerMixing, _pick_from_weights
from epimodels.ibm.population import Population
from epimodels.ibm.rules import ProgressionRule, TransmissionRule, resolve_value

if TYPE_CHECKING:
    from epimodels.ibm.base import IBMModel

__all__ = [
    "EventLog",
    "IBMTrajectory",
    "IBMEngine",
    "DiscreteTimeEngine",
    "EventDrivenEngine",
]


@dataclass
class EventLog:
    """
    Recorded individual-level transmission events (transmission tree).

    Attributes:
        times: Event timestamps, shape ``(E,)``.
        infectors: Infector individual indices (``-1`` if unattributed), shape ``(E,)``.
        infectees: Newly infected individual indices, shape ``(E,)``.
        layers: Contact/mixing layer name for each transmission, length ``E``.
        zones: Spatial zone label of the infectee (or ``None``), length ``E``.
        initial_infected: Individual indices infected at ``t0`` (for unbiased
            case reproduction number and generation interval calculations).
        t0: Initial simulation timestamp.
    """

    times: NDArray[np.float64] = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    infectors: NDArray[np.int64] = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    infectees: NDArray[np.int64] = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    layers: tuple[str, ...] = ()
    zones: tuple[Any, ...] = ()
    initial_infected: NDArray[np.int64] = field(
        default_factory=lambda: np.empty(0, dtype=np.int64)
    )
    t0: float = 0.0

    @property
    def n_events(self) -> int:
        """Total number of recorded transmission events."""
        return int(self.times.size)

    def secondary_cases(self) -> dict[int, int]:
        """Map each known infected individual index to its secondary-case count (including 0)."""
        counts: dict[int, int] = {int(i): 0 for i in self.initial_infected.tolist()}
        for child in self.infectees.tolist():
            counts.setdefault(int(child), 0)
        for parent in self.infectors.tolist():
            if parent >= 0:
                counts[int(parent)] = counts.get(int(parent), 0) + 1
        return counts

    def generation_intervals(self) -> NDArray[np.float64]:
        """
        Compute realized generation intervals (time between infector's infection
        and infectee's infection) for all transmissions whose infector's infection
        time is known (including individuals seeded at ``t0``).
        """
        inf_time: dict[int, float] = {int(i): self.t0 for i in self.initial_infected.tolist()}
        intervals: list[float] = []
        for t, parent, child in zip(
            self.times.tolist(), self.infectors.tolist(), self.infectees.tolist(), strict=True
        ):
            if parent >= 0 and parent in inf_time:
                intervals.append(float(t) - inf_time[parent])
            inf_time[int(child)] = float(t)
        return np.asarray(intervals, dtype=np.float64)

    def empirical_rt(
        self,
        t_span: tuple[float, float],
        window: float = 1.0,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Compute empirical case reproduction number :math:`R_c(t)` over time bins.

        For each time bin ``[t_k, t_k + window)``, computes the mean number of
        secondary cases caused by individuals who were infected during that bin
        (including zero-offspring cases). Bins with no incident infections have ``nan``.

        Returns:
            ``(bin_centers, rt_values)``.
        """
        if window <= 0:
            raise ValueError(f"window must be positive, got {window}")
        t0, tf = float(t_span[0]), float(t_span[1])
        edges = np.arange(t0, tf + window * 0.5, window, dtype=np.float64)
        if edges.size < 2:
            edges = np.array([t0, tf], dtype=np.float64)
        centers = 0.5 * (edges[:-1] + edges[1:])

        offspring = self.secondary_cases()
        # Collect (infection_time, offspring_count) for every cohort member
        cohort_times: list[float] = []
        cohort_offspring: list[int] = []
        seen: set[int] = set()
        for idx in self.initial_infected.tolist():
            i = int(idx)
            seen.add(i)
            cohort_times.append(self.t0)
            cohort_offspring.append(offspring.get(i, 0))
        for t, child in zip(self.times.tolist(), self.infectees.tolist(), strict=True):
            c = int(child)
            if c not in seen:
                seen.add(c)
                cohort_times.append(float(t))
                cohort_offspring.append(offspring.get(c, 0))

        n_bins = centers.size
        rt = np.full(n_bins, np.nan, dtype=np.float64)
        if not cohort_times:
            return centers, rt

        ct = np.asarray(cohort_times, dtype=np.float64)
        co = np.asarray(cohort_offspring, dtype=np.float64)
        bin_idx = np.searchsorted(edges, ct, side="right") - 1
        valid = (bin_idx >= 0) & (bin_idx < n_bins)
        if not valid.any():
            return centers, rt
        b_valid = bin_idx[valid]
        sums = np.bincount(b_valid, weights=co[valid], minlength=n_bins)
        cnts = np.bincount(b_valid, minlength=n_bins)
        nonzero = cnts > 0
        rt[nonzero] = sums[nonzero] / cnts[nonzero]
        return centers, rt

    def to_dataframe(self) -> Any:
        """Export recorded transmission events as a ``pandas.DataFrame``."""
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "pandas is required for EventLog.to_dataframe(). "
                "Install with: pip install epimodels[dataframe]"
            ) from exc

        return pd.DataFrame(
            {
                "time": self.times,
                "infector": self.infectors,
                "infectee": self.infectees,
                "layer": list(self.layers),
                "zone": list(self.zones),
            }
        )


@dataclass
class IBMTrajectory:
    """
    Container for a single replicate trajectory produced by an :class:`IBMEngine`.

    Attributes:
        times: Recorded timestamps including ``t0``, shape ``(T,)``.
        counts: Aggregate compartment and counter trajectories, shape ``(T, n_vars)``.
        final_states: Final individual compartment codes, shape ``(N,)``.
        zone_counts: Optional mapping ``zone_label -> (T, n_compartments)`` array.
        event_log: Optional :class:`EventLog` (when ``record_events=True``).
        snapshots: Optional mapping ``time -> (N,)`` individual state snapshots.
        steps: Number of simulation steps or events executed.
    """

    times: NDArray[np.float64]
    counts: NDArray[np.int64]
    final_states: NDArray[np.int8]
    zone_counts: dict[Any, NDArray[np.int64]] | None = None
    event_log: EventLog | None = None
    snapshots: dict[float, NDArray[np.int8]] | None = None
    steps: int = 0

    def interpolate_to_grid(self, t_grid: NDArray[np.floating]) -> NDArray[np.float64]:
        """
        Interpolate trajectory onto a regular time grid via right-continuous
        piecewise-constant (step-function) lookup, matching
        :meth:`~epimodels.stochastic.CTMC.solvers.CTMCTrajectory.interpolate_to_grid`.
        """
        grid = np.asarray(t_grid, dtype=np.float64)
        idx = np.searchsorted(self.times, grid, side="right") - 1
        idx = np.clip(idx, 0, self.times.size - 1)
        return self.counts[idx].astype(np.float64)

    @property
    def duration(self) -> float:
        """Total simulated duration."""
        return float(self.times[-1] - self.times[0])


# -- shared engine helpers --------------------------------------------------


def _assemble_counts(
    state: NDArray[np.int8],
    counters: NDArray[np.int64],
    n_compartments: int,
    var_order: list[tuple[bool, int]],
) -> NDArray[np.int64]:
    """Build full count vector in ``model.state_variables`` order."""
    comp_counts = np.bincount(state, minlength=n_compartments)
    row = np.empty(len(var_order), dtype=np.int64)
    for out_idx, (is_counter, src_idx) in enumerate(var_order):
        row[out_idx] = counters[src_idx] if is_counter else comp_counts[src_idx]
    return row


def _tally_zones(
    state: NDArray[np.int8],
    zone_ids: NDArray[np.int64],
    n_zones: int,
    n_compartments: int,
) -> NDArray[np.int64]:
    """Vectorized ``(n_zones, n_compartments)`` compartment counts per zone."""
    valid = zone_ids >= 0
    if not valid.any():
        return np.zeros((n_zones, n_compartments), dtype=np.int64)
    flat_idx = zone_ids[valid] * n_compartments + state[valid].astype(np.int64)
    return np.bincount(flat_idx, minlength=n_zones * n_compartments).reshape(
        n_zones, n_compartments
    )


def _compute_infectious_weights(
    rule: TransmissionRule,
    state: NDArray[np.int8],
    state_index: Mapping[str, int],
    population: Population,
    params: Mapping[str, Any],
    t: float,
    interventions: Sequence[IBMIntervention],
    intervention_states: Sequence[Any],
) -> NDArray[np.float64]:
    """Compute per-individual infectiousness vector for a :class:`TransmissionRule`."""
    n = population.n_individuals
    weights = np.zeros(n, dtype=np.float64)
    base_inf = population.infectivity_array()

    for inf_name, rel_spec in rule.infectious_states.items():
        code = state_index[inf_name]
        mask = state == code
        if not mask.any():
            continue
        rel_val = resolve_value(rel_spec, t, params, population)
        if np.ndim(rel_val) == 0:
            weights[mask] += float(rel_val) * base_inf[mask]
        else:
            rel_arr = np.asarray(rel_val, dtype=np.float64)
            weights[mask] += rel_arr[mask] * base_inf[mask]

    if np.any(weights > 0.0):
        for iv, iv_state in zip(interventions, intervention_states, strict=True):
            weights = iv.modify_infectivity(t, state, state_index, population, weights, iv_state)

    return np.maximum(weights, 0.0)


def _effective_params_and_layers(
    t: float,
    base_params: Mapping[str, Any],
    interventions: Sequence[IBMIntervention],
    intervention_states: Sequence[Any],
) -> tuple[dict[str, Any], dict[str, float]]:
    """Apply active interventions to parameters and layer multipliers at time ``t``."""
    eff_params = dict(base_params)
    layer_mults: dict[str, float] = {}
    for iv, iv_state in zip(interventions, intervention_states, strict=True):
        eff_params = iv.modify_params(t, eff_params, iv_state)
        layer_mults = iv.modify_layer_weights(t, layer_mults, iv_state)
    return eff_params, layer_mults


def _prepare_model_tables(
    model: IBMModel,
) -> tuple[
    list[str],
    dict[str, int],
    dict[str, int],
    list[tuple[bool, int]],
    list[TransmissionRule],
    list[ProgressionRule],
    dict[int, list[int]],
    dict[int, list[int]],
]:
    """Extract indexed compartment, counter, and rule lookup structures from ``model``."""
    counter_vars = set(model.counter_variables)
    compartment_names = [v for v in model.state_variables if v not in counter_vars]
    counter_names = [v for v in model.state_variables if v in counter_vars]

    state_index = {name: i for i, name in enumerate(compartment_names)}
    counter_index = {name: i for i, name in enumerate(counter_names)}

    var_order: list[tuple[bool, int]] = []
    for v in model.state_variables:
        if v in counter_index:
            var_order.append((True, counter_index[v]))
        else:
            var_order.append((False, state_index[v]))

    tx_rules = list(model.transmission_rules())
    prog_rules = list(model.progression_rules())

    mem_by_src: dict[int, list[int]] = {}
    sched_by_src: dict[int, list[int]] = {}
    for r_idx, rule in enumerate(prog_rules):
        src_code = state_index[rule.source]
        if rule.is_memoryless:
            mem_by_src.setdefault(src_code, []).append(r_idx)
        else:
            sched_by_src.setdefault(src_code, []).append(r_idx)

    return (
        compartment_names,
        state_index,
        counter_index,
        var_order,
        tx_rules,
        prog_rules,
        mem_by_src,
        sched_by_src,
    )


def _sample_branch_destinations(
    rule: ProgressionRule,
    n_exits: int,
    t: float,
    params: Mapping[str, Any],
    population: Population,
    state_index: Mapping[str, int],
    rng: np.random.Generator,
) -> tuple[NDArray[np.int8], list[str]]:
    """Sample destination state codes and names for ``n_exits`` individuals exiting via ``rule``."""
    dest_names, probs = rule.resolve_branch_probabilities(t, params, population)
    if len(dest_names) == 1:
        code = np.int8(state_index[dest_names[0]])
        return np.full(n_exits, code, dtype=np.int8), [dest_names[0]] * n_exits

    cumsum = np.cumsum(probs)
    u = rng.random(n_exits)
    picks = np.searchsorted(cumsum, u)
    picks = np.minimum(picks, len(dest_names) - 1)
    dest_codes = np.array([state_index[dest_names[p]] for p in picks], dtype=np.int8)
    chosen_names = [dest_names[int(p)] for p in picks]
    return dest_codes, chosen_names


def _zone_label_for(population: Population, idx: int) -> Any:
    """Return the zone label for individual ``idx`` or ``None``."""
    z_ids = population.spatial.zone_ids
    if z_ids is None:
        return None
    z = int(z_ids[idx])
    if z < 0:
        return None
    if population.spatial.zone_labels is not None:
        return population.spatial.zone_labels[z]
    return z


class IBMEngine(ABC):
    """
    Abstract base class for individual-based simulation engines.

    Subclasses implement :meth:`run` to simulate one replicate trajectory of an
    :class:`~epimodels.ibm.base.IBMModel` on a :class:`Population` with a given
    :class:`MixingModel` and a sequence of :class:`IBMIntervention` objects.
    """

    @abstractmethod
    def run(
        self,
        model: IBMModel,
        population: Population,
        initial_states: NDArray[np.int8],
        initial_counters: NDArray[np.int64],
        t_span: tuple[float, float],
        params: Mapping[str, Any],
        mixing: MixingModel,
        interventions: Sequence[IBMIntervention],
        rng: np.random.Generator,
        *,
        record_events: bool = False,
        record_zones: bool = False,
        snapshot_times: Sequence[float] | None = None,
    ) -> IBMTrajectory:
        """Execute a single stochastic replicate and return its :class:`IBMTrajectory`."""
        ...


class DiscreteTimeEngine(IBMEngine):
    """
    Vectorized Structure-of-Arrays (SoA) discrete-time IBM simulator.

    Advances simulation time in fixed steps ``dt`` (clamping the final step to
    ``tf``). At each step:

    1. Applies active interventions (parameter overrides, layer scaling, isolation).
    2. Computes per-individual forces of infection :math:`\\lambda_i(t)` via ``mixing``
       and infects susceptibles with exact step probability :math:`1 - e^{-\\lambda_i \\Delta t}`
       (using exact competing-risk selection when multiple transmission rules share a source).
    3. Executes non-exponential scheduled exits and Markovian progression rules
       synchronously from the start-of-step state snapshot (exact competing-risk
       selection for multiple outgoing rates).
    4. Applies direct state-action interventions (e.g. vaccination) and optional
       :meth:`~epimodels.ibm.base.IBMModel.on_step` hooks.

    Args:
        dt: Time step size (must be strictly positive; default ``1.0``).
    """

    def __init__(self, dt: float = 1.0) -> None:
        if dt <= 0:
            raise ValueError(f"dt must be positive, got {dt}")
        self.dt = float(dt)

    def run(
        self,
        model: IBMModel,
        population: Population,
        initial_states: NDArray[np.int8],
        initial_counters: NDArray[np.int64],
        t_span: tuple[float, float],
        params: Mapping[str, Any],
        mixing: MixingModel,
        interventions: Sequence[IBMIntervention],
        rng: np.random.Generator,
        *,
        record_events: bool = False,
        record_zones: bool = False,
        snapshot_times: Sequence[float] | None = None,
    ) -> IBMTrajectory:
        t0, tf = float(t_span[0]), float(t_span[1])
        mixing.prepare(population)

        (
            compartment_names,
            state_index,
            counter_index,
            var_order,
            tx_rules,
            prog_rules,
            mem_by_src,
            sched_by_src,
        ) = _prepare_model_tables(model)

        n_comp = len(compartment_names)
        n_ind = population.n_individuals
        state = np.array(initial_states, dtype=np.int8, copy=True)
        counters = np.array(initial_counters, dtype=np.int64, copy=True)

        # Schedule initial non-memoryless dwell times
        exit_time = np.full(n_ind, np.inf, dtype=np.float64)
        exit_rule = np.full(n_ind, -1, dtype=np.int64)
        iv_states = [iv.prepare_run(population, rng) for iv in interventions]

        eff_params0, _ = _effective_params_and_layers(t0, params, interventions, iv_states)
        self._schedule_entries(
            np.arange(n_ind, dtype=np.int64),
            state,
            t0,
            eff_params0,
            population,
            prog_rules,
            sched_by_src,
            exit_time,
            exit_rule,
            rng,
        )

        # Build time grid
        n_full = int(np.floor((tf - t0) / self.dt + 1e-12))
        grid_list = [t0 + k * self.dt for k in range(n_full + 1)]
        if grid_list[-1] < tf - 1e-12:
            grid_list.append(tf)
        else:
            grid_list[-1] = tf
        times = np.asarray(grid_list, dtype=np.float64)
        n_steps = times.size - 1

        counts_arr = np.empty((times.size, len(var_order)), dtype=np.int64)
        counts_arr[0] = _assemble_counts(state, counters, n_comp, var_order)

        # Optional spatial zone tracking
        do_zones = record_zones and population.spatial.has_zones
        zone_tensor: NDArray[np.int64] | None = None
        if do_zones:
            assert population.spatial.zone_ids is not None
            n_zones = population.spatial.n_zones
            zone_tensor = np.empty((times.size, n_zones, n_comp), dtype=np.int64)
            zone_tensor[0] = _tally_zones(state, population.spatial.zone_ids, n_zones, n_comp)

        # Optional event log
        ev_times: list[float] = []
        ev_infectors: list[int] = []
        ev_infectees: list[int] = []
        ev_layers: list[str] = []
        ev_zones: list[Any] = []
        init_inf_codes = sorted(
            {state_index[inf_s] for r in tx_rules for inf_s in r.infectious_states}
        )
        initial_infected = (
            np.flatnonzero(np.isin(state, init_inf_codes)).astype(np.int64)
            if record_events and init_inf_codes
            else np.empty(0, dtype=np.int64)
        )

        # Optional snapshots
        snap_sorted = sorted(float(s) for s in snapshot_times) if snapshot_times else []
        snap_ptr = 0
        snapshots: dict[float, NDArray[np.int8]] | None = {} if snap_sorted else None
        if snapshots is not None:
            while snap_ptr < len(snap_sorted) and snap_sorted[snap_ptr] <= t0 + 1e-12:
                snapshots[snap_sorted[snap_ptr]] = state.copy()
                snap_ptr += 1

        # Group transmission rules by source compartment for competing-risk transmission
        tx_by_src: dict[int, list[TransmissionRule]] = {}
        for tr in tx_rules:
            tx_by_src.setdefault(state_index[tr.source], []).append(tr)

        for step in range(n_steps):
            t_cur = float(times[step])
            t_next = float(times[step + 1])
            step_dt = t_next - t_cur

            eff_params, layer_mults = _effective_params_and_layers(
                t_cur, params, interventions, iv_states
            )
            prev_state = state.copy()
            changed_mask = np.zeros(n_ind, dtype=bool)

            # 1. Transmission rules (competing across rules sharing a source compartment)
            for src_code, rules_for_src in tx_by_src.items():
                eligible = np.flatnonzero(prev_state == src_code)
                if eligible.size == 0:
                    continue

                hazards_list: list[NDArray[np.float64]] = []
                inf_weights_list: list[NDArray[np.float64]] = []
                betas_list: list[float | NDArray[np.float64]] = []

                for tr in rules_for_src:
                    inf_w = _compute_infectious_weights(
                        tr,
                        prev_state,
                        state_index,
                        population,
                        eff_params,
                        t_cur,
                        interventions,
                        iv_states,
                    )
                    beta_val = resolve_value(tr.rate_param, t_cur, eff_params, population)
                    foi = mixing.force_of_infection(
                        population,
                        prev_state,
                        inf_w,
                        beta_val,
                        t_cur,
                        layer_multipliers=layer_mults or None,
                    )
                    hazards_list.append(np.maximum(foi[eligible], 0.0))
                    inf_weights_list.append(inf_w)
                    betas_list.append(beta_val)

                total_h = np.zeros(eligible.size, dtype=np.float64)
                for h_arr in hazards_list:
                    total_h += h_arr

                prob_inf = 1.0 - np.exp(-total_h * step_dt)
                infected_local = np.flatnonzero(rng.random(eligible.size) < prob_inf)
                if infected_local.size == 0:
                    continue

                if len(rules_for_src) == 1:
                    tr = rules_for_src[0]
                    dst_code = np.int8(state_index[tr.target])
                    chosen_inds = eligible[infected_local]
                    state[chosen_inds] = dst_code
                    changed_mask[chosen_inds] = True
                    for c_name in tr.counters:
                        counters[counter_index[c_name]] += chosen_inds.size

                    if record_events:
                        for ind_idx in chosen_inds.tolist():
                            parent, layer_name = mixing.sample_infector(
                                int(ind_idx),
                                population,
                                prev_state,
                                inf_weights_list[0],
                                betas_list[0],
                                t_cur,
                                rng,
                                layer_multipliers=layer_mults or None,
                            )
                            ev_times.append(t_next)
                            ev_infectors.append(parent)
                            ev_infectees.append(int(ind_idx))
                            ev_layers.append(layer_name)
                            ev_zones.append(_zone_label_for(population, int(ind_idx)))
                else:
                    h_mat = np.vstack([h[infected_local] for h in hazards_list])
                    h_sum = np.maximum(h_mat.sum(axis=0), 1e-30)
                    cumsum = np.cumsum(h_mat / h_sum, axis=0)
                    u = rng.random(infected_local.size)
                    winning_rules = np.argmax(cumsum >= u[None, :], axis=0)

                    for r_pos, tr in enumerate(rules_for_src):
                        sel = infected_local[winning_rules == r_pos]
                        if sel.size == 0:
                            continue
                        chosen_inds = eligible[sel]
                        state[chosen_inds] = np.int8(state_index[tr.target])
                        changed_mask[chosen_inds] = True
                        for c_name in tr.counters:
                            counters[counter_index[c_name]] += chosen_inds.size
                        if record_events:
                            for ind_idx in chosen_inds.tolist():
                                parent, layer_name = mixing.sample_infector(
                                    int(ind_idx),
                                    population,
                                    prev_state,
                                    inf_weights_list[r_pos],
                                    betas_list[r_pos],
                                    t_cur,
                                    rng,
                                    layer_multipliers=layer_mults or None,
                                )
                                ev_times.append(t_next)
                                ev_infectors.append(parent)
                                ev_infectees.append(int(ind_idx))
                                ev_layers.append(layer_name)
                                ev_zones.append(_zone_label_for(population, int(ind_idx)))

            # 2. Scheduled (non-memoryless) exits due by t_next
            due = np.flatnonzero((~changed_mask) & (exit_time <= t_next + 1e-12) & (exit_rule >= 0))
            if due.size > 0:
                due_rules = exit_rule[due]
                for r_idx in np.unique(due_rules).tolist():
                    rule = prog_rules[int(r_idx)]
                    sub = due[due_rules == r_idx]
                    dest_codes, dest_names = _sample_branch_destinations(
                        rule, sub.size, t_cur, eff_params, population, state_index, rng
                    )
                    state[sub] = dest_codes
                    changed_mask[sub] = True
                    for dname in dest_names:
                        for c_name in rule.counters_for(dname):
                            counters[counter_index[c_name]] += 1

            # 3. Memoryless (exponential) progression rules (exact competing risks per source)
            for src_code, rule_indices in mem_by_src.items():
                eligible = np.flatnonzero((prev_state == src_code) & (~changed_mask))
                if eligible.size == 0:
                    continue

                rate_arrays = []
                for r_idx in rule_indices:
                    dwell = prog_rules[r_idx].dwell
                    assert dwell is not None
                    rate_arrays.append(dwell.hazard_rate(eligible, t_cur, eff_params, population))

                total_r = np.zeros(eligible.size, dtype=np.float64)
                for r_arr in rate_arrays:
                    total_r += r_arr

                prob_exit = 1.0 - np.exp(-total_r * step_dt)
                exiting_local = np.flatnonzero(rng.random(eligible.size) < prob_exit)
                if exiting_local.size == 0:
                    continue

                if len(rule_indices) == 1:
                    rule = prog_rules[rule_indices[0]]
                    chosen_inds = eligible[exiting_local]
                    dest_codes, dest_names = _sample_branch_destinations(
                        rule, chosen_inds.size, t_cur, eff_params, population, state_index, rng
                    )
                    state[chosen_inds] = dest_codes
                    changed_mask[chosen_inds] = True
                    for dname in dest_names:
                        for c_name in rule.counters_for(dname):
                            counters[counter_index[c_name]] += 1
                else:
                    r_mat = np.vstack([ra[exiting_local] for ra in rate_arrays])
                    r_sum = np.maximum(r_mat.sum(axis=0), 1e-30)
                    cumsum = np.cumsum(r_mat / r_sum, axis=0)
                    u = rng.random(exiting_local.size)
                    winners = np.argmax(cumsum >= u[None, :], axis=0)
                    for pos, r_idx in enumerate(rule_indices):
                        sel = exiting_local[winners == pos]
                        if sel.size == 0:
                            continue
                        rule = prog_rules[r_idx]
                        chosen_inds = eligible[sel]
                        dest_codes, dest_names = _sample_branch_destinations(
                            rule, chosen_inds.size, t_cur, eff_params, population, state_index, rng
                        )
                        state[chosen_inds] = dest_codes
                        changed_mask[chosen_inds] = True
                        for dname in dest_names:
                            for c_name in rule.counters_for(dname):
                                counters[counter_index[c_name]] += 1

            # 4. Direct state-action interventions (e.g. vaccination)
            for iv, iv_state in zip(interventions, iv_states, strict=True):
                iv_changed = iv.apply_step(
                    t_cur, step_dt, state, state_index, population, rng, iv_state
                )
                if iv_changed.size > 0:
                    changed_mask[iv_changed] = True

            # 5. Model custom hook
            before_hook = state.copy()
            model.on_step(t_next, state, population, eff_params, rng)
            changed_mask |= state != before_hook

            # 6. Reschedule non-memoryless dwell times for individuals whose state changed
            changed_inds = np.flatnonzero(changed_mask).astype(np.int64)
            if changed_inds.size > 0:
                exit_time[changed_inds] = np.inf
                exit_rule[changed_inds] = -1
                self._schedule_entries(
                    changed_inds,
                    state,
                    t_next,
                    eff_params,
                    population,
                    prog_rules,
                    sched_by_src,
                    exit_time,
                    exit_rule,
                    rng,
                )

            counts_arr[step + 1] = _assemble_counts(state, counters, n_comp, var_order)
            if zone_tensor is not None:
                assert population.spatial.zone_ids is not None
                zone_tensor[step + 1] = _tally_zones(
                    state, population.spatial.zone_ids, population.spatial.n_zones, n_comp
                )

            if snapshots is not None:
                while snap_ptr < len(snap_sorted) and snap_sorted[snap_ptr] <= t_next + 1e-12:
                    snapshots[snap_sorted[snap_ptr]] = state.copy()
                    snap_ptr += 1

        zone_dict: dict[Any, NDArray[np.int64]] | None = None
        if zone_tensor is not None:
            labels = (
                population.spatial.zone_labels
                if population.spatial.zone_labels is not None
                else tuple(range(population.spatial.n_zones))
            )
            zone_dict = {lab: zone_tensor[:, zi, :] for zi, lab in enumerate(labels)}

        event_log = (
            EventLog(
                times=np.asarray(ev_times, dtype=np.float64),
                infectors=np.asarray(ev_infectors, dtype=np.int64),
                infectees=np.asarray(ev_infectees, dtype=np.int64),
                layers=tuple(ev_layers),
                zones=tuple(ev_zones),
                initial_infected=initial_infected,
                t0=t0,
            )
            if record_events
            else None
        )

        return IBMTrajectory(
            times=times,
            counts=counts_arr,
            final_states=state,
            zone_counts=zone_dict,
            event_log=event_log,
            snapshots=snapshots,
            steps=n_steps,
        )

    @staticmethod
    def _schedule_entries(
        indices: NDArray[np.int64],
        state: NDArray[np.int8],
        t: float,
        params: Mapping[str, Any],
        population: Population,
        prog_rules: list[ProgressionRule],
        sched_by_src: Mapping[int, list[int]],
        exit_time: NDArray[np.float64],
        exit_rule: NDArray[np.int64],
        rng: np.random.Generator,
    ) -> None:
        """Schedule minimum latent exit time across non-memoryless rules for ``indices``."""
        if not sched_by_src or indices.size == 0:
            return
        sub_states = state[indices]
        for src_code, r_indices in sched_by_src.items():
            matched = indices[sub_states == src_code]
            if matched.size == 0:
                continue
            best_tau = np.full(matched.size, np.inf, dtype=np.float64)
            best_rule = np.full(matched.size, -1, dtype=np.int64)
            for r_idx in r_indices:
                dwell = prog_rules[r_idx].dwell
                assert dwell is not None
                tau = dwell.sample(matched, t, params, population, rng)
                better = tau < best_tau
                best_tau[better] = tau[better]
                best_rule[better] = r_idx
            valid = np.isfinite(best_tau)
            if valid.any():
                exit_time[matched[valid]] = t + best_tau[valid]
                exit_rule[matched[valid]] = best_rule[valid]


class EventDrivenEngine(IBMEngine):
    """
    Continuous-time individual-level event-driven IBM simulator.

    Combines exact Gillespie/next-reaction hazard stepping for Markovian
    transmission and progression events with a min-heap scheduler for
    non-exponential dwell times and exact intervention boundary timestamps.

    Under :class:`~epimodels.ibm.mixing.WellMixed` with exponential dwell times,
    this engine reproduces the exact CTMC stochastic process and converges in
    the mean to the corresponding deterministic ODE model as :math:`N \\to \\infty`.

    Args:
        max_step: Optional maximum horizon between rate re-evaluations when
            smoothly time-varying rates or mixing schedules are present.
            Automatically defaults to ``0.25`` when time-varying rules or
            scheduled multi-layer mixing are detected; ``None`` means unbounded
            exact event jumps for time-homogeneous models.
        max_events: Optional safety cap on total events simulated per replicate.
    """

    def __init__(
        self,
        max_step: float | None = None,
        max_events: int | None = None,
    ) -> None:
        if max_step is not None and max_step <= 0:
            raise ValueError(f"max_step must be positive, got {max_step}")
        if max_events is not None and max_events < 1:
            raise ValueError(f"max_events must be >= 1, got {max_events}")
        self.max_step = float(max_step) if max_step is not None else None
        self.max_events = int(max_events) if max_events is not None else None

    def run(
        self,
        model: IBMModel,
        population: Population,
        initial_states: NDArray[np.int8],
        initial_counters: NDArray[np.int64],
        t_span: tuple[float, float],
        params: Mapping[str, Any],
        mixing: MixingModel,
        interventions: Sequence[IBMIntervention],
        rng: np.random.Generator,
        *,
        record_events: bool = False,
        record_zones: bool = False,
        snapshot_times: Sequence[float] | None = None,
    ) -> IBMTrajectory:
        t0, tf = float(t_span[0]), float(t_span[1])
        mixing.prepare(population)

        (
            compartment_names,
            state_index,
            counter_index,
            var_order,
            tx_rules,
            prog_rules,
            mem_by_src,
            sched_by_src,
        ) = _prepare_model_tables(model)

        n_comp = len(compartment_names)
        n_ind = population.n_individuals
        state = np.array(initial_states, dtype=np.int8, copy=True)
        counters = np.array(initial_counters, dtype=np.int64, copy=True)
        state_version = np.zeros(n_ind, dtype=np.int64)

        iv_states = [iv.prepare_run(population, rng) for iv in interventions]

        # Collect intervention start/end boundaries strictly inside (t0, tf)
        boundary_set = {
            bt
            for iv in interventions
            for bt in iv.boundary_times()
            if t0 < bt < tf
        }
        boundaries = sorted(boundary_set)
        b_ptr = 0

        # Detect smoothly time-varying dynamics
        has_time_varying = (
            any(r.time_varying for r in tx_rules)
            or any(r.time_varying for r in prog_rules)
            or (isinstance(mixing, MultiLayerMixing) and mixing.schedule is not None)
        )
        eff_max_step = self.max_step if self.max_step is not None else (
            0.25 if has_time_varying else None
        )

        # Min-heap of (exit_time, individual_idx, expected_version, rule_idx)
        heap: list[tuple[float, int, int, int]] = []

        def schedule_for(
            indices: NDArray[np.int64], t_now: float, p_now: Mapping[str, Any]
        ) -> None:
            if not sched_by_src or indices.size == 0:
                return
            sub_states = state[indices]
            for src_code, r_indices in sched_by_src.items():
                matched = indices[sub_states == src_code]
                if matched.size == 0:
                    continue
                best_tau = np.full(matched.size, np.inf, dtype=np.float64)
                best_rule = np.full(matched.size, -1, dtype=np.int64)
                for r_idx in r_indices:
                    dwell = prog_rules[r_idx].dwell
                    assert dwell is not None
                    tau = dwell.sample(matched, t_now, p_now, population, rng)
                    better = tau < best_tau
                    best_tau[better] = tau[better]
                    best_rule[better] = r_idx
                valid = np.isfinite(best_tau)
                for idx_i, tau_i, rule_i in zip(
                    matched[valid].tolist(),
                    best_tau[valid].tolist(),
                    best_rule[valid].tolist(),
                    strict=True,
                ):
                    heapq.heappush(
                        heap,
                        (
                            t_now + float(tau_i),
                            int(idx_i),
                            int(state_version[idx_i]),
                            int(rule_i),
                        ),
                    )

        # Apply any pulse interventions active at t0
        eff_params, layer_mults = _effective_params_and_layers(t0, params, interventions, iv_states)
        for iv, iv_state in zip(interventions, iv_states, strict=True):
            if (
                isinstance(iv, VaccinationIntervention)
                and iv.fraction is not None
                and iv.applies_at(t0)
            ):
                changed = iv.apply_step(t0, 0.0, state, state_index, population, rng, iv_state)
                if changed.size > 0:
                    state_version[changed] += 1

        schedule_for(np.arange(n_ind, dtype=np.int64), t0, eff_params)

        # Trajectory buffers
        times_list: list[float] = [t0]
        counts_list: list[NDArray[np.int64]] = [
            _assemble_counts(state, counters, n_comp, var_order)
        ]

        do_zones = record_zones and population.spatial.has_zones
        zone_frames: list[NDArray[np.int64]] = []
        if do_zones:
            assert population.spatial.zone_ids is not None
            zone_frames.append(
                _tally_zones(state, population.spatial.zone_ids, population.spatial.n_zones, n_comp)
            )

        ev_times: list[float] = []
        ev_infectors: list[int] = []
        ev_infectees: list[int] = []
        ev_layers: list[str] = []
        ev_zones: list[Any] = []
        init_inf_codes = sorted(
            {state_index[inf_s] for r in tx_rules for inf_s in r.infectious_states}
        )
        initial_infected = (
            np.flatnonzero(np.isin(state, init_inf_codes)).astype(np.int64)
            if record_events and init_inf_codes
            else np.empty(0, dtype=np.int64)
        )

        snap_sorted = sorted(float(s) for s in snapshot_times) if snapshot_times else []
        snap_ptr = 0
        snapshots: dict[float, NDArray[np.int8]] | None = {} if snap_sorted else None

        def flush_snapshots_up_to(t_limit: float) -> None:
            nonlocal snap_ptr
            if snapshots is None:
                return
            while snap_ptr < len(snap_sorted) and snap_sorted[snap_ptr] <= t_limit + 1e-12:
                snapshots[snap_sorted[snap_ptr]] = state.copy()
                snap_ptr += 1

        flush_snapshots_up_to(t0)

        t = t0
        events_fired = 0

        while t < tf:
            if self.max_events is not None and events_fired >= self.max_events:
                break

            eff_params, layer_mults = _effective_params_and_layers(
                t, params, interventions, iv_states
            )

            # Build Markovian event channels: (kind, payload, rate)
            # kind: "tx", "prog", "vacc"
            channel_rates: list[float] = []
            channel_meta: list[tuple[str, Any]] = []

            # Transmission channels
            for tr in tx_rules:
                src_code = state_index[tr.source]
                eligible = np.flatnonzero(state == src_code)
                if eligible.size == 0:
                    continue
                inf_w = _compute_infectious_weights(
                    tr, state, state_index, population, eff_params, t, interventions, iv_states
                )
                if not np.any(inf_w > 0.0):
                    continue
                beta_val = resolve_value(tr.rate_param, t, eff_params, population)
                foi = mixing.force_of_infection(
                    population,
                    state,
                    inf_w,
                    beta_val,
                    t,
                    layer_multipliers=layer_mults or None,
                )
                elig_foi = np.maximum(foi[eligible], 0.0)
                rate_sum = float(elig_foi.sum())
                if rate_sum > 0.0:
                    channel_rates.append(rate_sum)
                    channel_meta.append(("tx", (tr, eligible, elig_foi, inf_w, beta_val)))

            # Memoryless progression channels
            for src_code, rule_indices in mem_by_src.items():
                eligible = np.flatnonzero(state == src_code)
                if eligible.size == 0:
                    continue
                for r_idx in rule_indices:
                    rule = prog_rules[r_idx]
                    assert rule.dwell is not None
                    ind_rates = rule.dwell.hazard_rate(eligible, t, eff_params, population)
                    rate_sum = float(ind_rates.sum())
                    if rate_sum > 0.0:
                        channel_rates.append(rate_sum)
                        channel_meta.append(("prog", (rule, eligible, ind_rates)))

            # Continuous vaccination intervention channels
            for iv, iv_state in zip(interventions, iv_states, strict=True):
                if (
                    isinstance(iv, VaccinationIntervention)
                    and iv.rate is not None
                    and iv.rate > 0.0
                    and iv.efficacy > 0.0
                    and iv.applies_at(t)
                    and iv.source_state in state_index
                    and iv.target_state in state_index
                ):
                    src_code = state_index[iv.source_state]
                    mask = state == src_code
                    if iv_state is not None and iv_state.eligible_mask is not None:
                        mask &= iv_state.eligible_mask
                    elig = np.flatnonzero(mask)
                    if elig.size > 0:
                        v_rate = iv.rate * iv.efficacy * float(elig.size)
                        channel_rates.append(v_rate)
                        channel_meta.append(("vacc", (iv, elig)))

            total_rate = float(sum(channel_rates))
            t_markov = t + float(rng.exponential(1.0 / total_rate)) if total_rate > 0.0 else np.inf

            # Clean stale heap entries
            while heap and state_version[heap[0][1]] != heap[0][2]:
                heapq.heappop(heap)
            t_sched = heap[0][0] if heap else np.inf
            t_bound = boundaries[b_ptr] if b_ptr < len(boundaries) else np.inf
            t_horizon = (t + eff_max_step) if eff_max_step is not None else np.inf

            t_next = min(t_markov, t_sched, t_bound, t_horizon)
            if t_next > tf:
                flush_snapshots_up_to(tf)
                break

            # Snapshots strictly before the event time reflect pre-event state
            if snapshots is not None:
                while snap_ptr < len(snap_sorted) and snap_sorted[snap_ptr] < t_next:
                    snapshots[snap_sorted[snap_ptr]] = state.copy()
                    snap_ptr += 1

            t = t_next

            # Dispatch earliest event
            if t_bound <= t_markov and t_bound <= t_sched and t_bound <= t_horizon:
                b_ptr += 1
                eff_at_b, _ = _effective_params_and_layers(t, params, interventions, iv_states)
                changed_any = False
                for iv, iv_state in zip(interventions, iv_states, strict=True):
                    if (
                        isinstance(iv, VaccinationIntervention)
                        and iv.fraction is not None
                        and iv.applies_at(t)
                    ):
                        changed = iv.apply_step(
                            t, 0.0, state, state_index, population, rng, iv_state
                        )
                        if changed.size > 0:
                            state_version[changed] += 1
                            schedule_for(changed, t, eff_at_b)
                            changed_any = True
                if changed_any:
                    times_list.append(t)
                    counts_list.append(_assemble_counts(state, counters, n_comp, var_order))
                    if do_zones:
                        assert population.spatial.zone_ids is not None
                        zone_frames.append(
                            _tally_zones(
                                state,
                                population.spatial.zone_ids,
                                population.spatial.n_zones,
                                n_comp,
                            )
                        )
                flush_snapshots_up_to(t)
                continue

            if t_sched <= t_markov and t_sched <= t_horizon:
                _, ind_idx, _, r_idx = heapq.heappop(heap)
                rule = prog_rules[r_idx]
                eff_now, _ = _effective_params_and_layers(t, params, interventions, iv_states)
                dest_codes, dest_names = _sample_branch_destinations(
                    rule, 1, t, eff_now, population, state_index, rng
                )
                state[ind_idx] = dest_codes[0]
                state_version[ind_idx] += 1
                for c_name in rule.counters_for(dest_names[0]):
                    counters[counter_index[c_name]] += 1
                schedule_for(np.array([ind_idx], dtype=np.int64), t, eff_now)
                events_fired += 1
            elif t_horizon < t_markov:
                # Advance smoothly varying rate horizon without firing an event
                flush_snapshots_up_to(t)
                continue
            else:
                # Markovian event fires
                r_arr = np.asarray(channel_rates, dtype=np.float64)
                cumsum = np.cumsum(r_arr)
                ch_idx = int(np.searchsorted(cumsum, rng.uniform(0.0, total_rate)))
                if ch_idx >= len(channel_meta):
                    ch_idx = len(channel_meta) - 1
                kind, payload = channel_meta[ch_idx]

                if kind == "tx":
                    tr, eligible, elig_foi, inf_w, beta_val = payload
                    target_idx = _pick_from_weights(eligible.astype(np.int64), elig_foi, rng)
                    if record_events:
                        parent, layer_name = mixing.sample_infector(
                            target_idx,
                            population,
                            state,
                            inf_w,
                            beta_val,
                            t,
                            rng,
                            layer_multipliers=layer_mults or None,
                        )
                        ev_times.append(t)
                        ev_infectors.append(parent)
                        ev_infectees.append(target_idx)
                        ev_layers.append(layer_name)
                        ev_zones.append(_zone_label_for(population, target_idx))

                    state[target_idx] = np.int8(state_index[tr.target])
                    state_version[target_idx] += 1
                    for c_name in tr.counters:
                        counters[counter_index[c_name]] += 1
                    schedule_for(np.array([target_idx], dtype=np.int64), t, eff_params)
                elif kind == "prog":
                    rule, eligible, ind_rates = payload
                    if np.all(ind_rates == ind_rates[0]):
                        ind_idx = int(eligible[int(rng.integers(eligible.size))])
                    else:
                        ind_idx = _pick_from_weights(eligible.astype(np.int64), ind_rates, rng)
                    dest_codes, dest_names = _sample_branch_destinations(
                        rule, 1, t, eff_params, population, state_index, rng
                    )
                    state[ind_idx] = dest_codes[0]
                    state_version[ind_idx] += 1
                    for c_name in rule.counters_for(dest_names[0]):
                        counters[counter_index[c_name]] += 1
                    schedule_for(np.array([ind_idx], dtype=np.int64), t, eff_params)
                else:  # "vacc"
                    iv, eligible = payload
                    ind_idx = int(eligible[int(rng.integers(eligible.size))])
                    state[ind_idx] = np.int8(state_index[iv.target_state])
                    state_version[ind_idx] += 1
                    schedule_for(np.array([ind_idx], dtype=np.int64), t, eff_params)

                events_fired += 1

            model.on_step(t, state, population, eff_params, rng)
            times_list.append(t)
            counts_list.append(_assemble_counts(state, counters, n_comp, var_order))
            if do_zones:
                assert population.spatial.zone_ids is not None
                zone_frames.append(
                    _tally_zones(
                        state, population.spatial.zone_ids, population.spatial.n_zones, n_comp
                    )
                )
            flush_snapshots_up_to(t)

        # Ensure trajectory spans to tf
        if times_list[-1] < tf:
            times_list.append(tf)
            counts_list.append(_assemble_counts(state, counters, n_comp, var_order))
            if do_zones:
                assert population.spatial.zone_ids is not None
                zone_frames.append(
                    _tally_zones(
                        state, population.spatial.zone_ids, population.spatial.n_zones, n_comp
                    )
                )
        flush_snapshots_up_to(tf)

        zone_dict: dict[Any, NDArray[np.int64]] | None = None
        if do_zones:
            z_stack = np.stack(zone_frames, axis=0)
            labels = (
                population.spatial.zone_labels
                if population.spatial.zone_labels is not None
                else tuple(range(population.spatial.n_zones))
            )
            zone_dict = {lab: z_stack[:, zi, :] for zi, lab in enumerate(labels)}

        event_log = (
            EventLog(
                times=np.asarray(ev_times, dtype=np.float64),
                infectors=np.asarray(ev_infectors, dtype=np.int64),
                infectees=np.asarray(ev_infectees, dtype=np.int64),
                layers=tuple(ev_layers),
                zones=tuple(ev_zones),
                initial_infected=initial_infected,
                t0=t0,
            )
            if record_events
            else None
        )

        return IBMTrajectory(
            times=np.asarray(times_list, dtype=np.float64),
            counts=np.stack(counts_list, axis=0),
            final_states=state,
            zone_counts=zone_dict,
            event_log=event_log,
            snapshots=snapshots,
            steps=events_fired,
        )
