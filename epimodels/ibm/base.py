"""
Base class for Individual-Based Models (IBMs) in ``epimodels``.

:class:`IBMModel` inherits from :class:`~epimodels.BaseModel`, follows the
calling and multi-replicate conventions of :class:`~epimodels.stochastic.CTMC.CTMCModel`,
and adds individual-level population, spatial/layered mixing, dual simulation
engines, interventions, zone-stratified outputs, and transmission-tree analysis.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
from numpy.typing import NDArray

from epimodels import BaseModel
from epimodels.exceptions import ValidationError
from epimodels.ibm.engines import (
    DiscreteTimeEngine,
    EventLog,
    IBMEngine,
    IBMTrajectory,
)
from epimodels.ibm.interventions import IBMIntervention
from epimodels.ibm.mixing import MixingModel, WellMixed
from epimodels.ibm.population import Population
from epimodels.ibm.rules import ProgressionRule, TransmissionRule

__all__ = ["IBMModel"]


def _run_single_ibm_replicate(args: tuple[Any, ...]) -> IBMTrajectory:
    """Module-level worker for parallel replicate execution via ``ProcessPoolExecutor``."""
    (
        model,
        population,
        inits,
        t_span,
        params,
        mixing,
        engine,
        interventions,
        seed_val,
        record_events,
        record_zones,
        snapshot_times,
    ) = args
    rng = np.random.default_rng(seed_val)
    initial_states, initial_counters = model.initialize_states(inits, population, rng)
    traj: IBMTrajectory = engine.run(
        model=model,
        population=population,
        initial_states=initial_states,
        initial_counters=initial_counters,
        t_span=t_span,
        params=params,
        mixing=mixing,
        interventions=interventions,
        rng=rng,
        record_events=record_events,
        record_zones=record_zones,
        snapshot_times=snapshot_times,
    )
    return traj


class IBMModel(BaseModel, ABC):
    """
    Abstract base class for Individual-Based Epidemic Models.

    Subclasses implement :meth:`transmission_rules` and :meth:`progression_rules`
    (and set ``state_variables``, ``parameters``, and ``model_type`` in ``__init__``).
    Optional hooks :meth:`initialize_states` and :meth:`on_step` allow arbitrary
    individual-level customization beyond declarative rules.

    All constructor arguments are optional so concrete models support zero-argument
    instantiation (e.g. ``SIR()``), consistent with :mod:`epimodels.registry` and
    :mod:`epimodels.io`.

    Args:
        population: Optional :class:`Population`, ``pandas.DataFrame``,
            ``geopandas.GeoDataFrame``, or :class:`SyntheticPopulationProtocol` object.
            When omitted, a homogeneous population of size ``totpop`` is created on call.
        mixing: Optional :class:`MixingModel` (defaults to :class:`WellMixed`).
        engine: Optional :class:`IBMEngine` (defaults to :class:`DiscreteTimeEngine(dt=1.0)`).
        interventions: Optional sequence of :class:`IBMIntervention` objects.
    """

    counter_variables: set[str]

    def __init__(
        self,
        population: Population | Any | None = None,
        mixing: MixingModel | None = None,
        engine: IBMEngine | None = None,
        interventions: Sequence[IBMIntervention] | None = None,
    ) -> None:
        super().__init__()
        self.counter_variables = set()
        self.population: Population | None = (
            Population.from_synthetic(population) if population is not None else None
        )
        self.mixing: MixingModel = mixing if mixing is not None else WellMixed()
        self.engine: IBMEngine = engine if engine is not None else DiscreteTimeEngine(dt=1.0)
        self.interventions: list[IBMIntervention] = list(interventions or [])

        self._trajectories: list[IBMTrajectory] = []
        self._n_reps: int = 0
        self._t_grid: NDArray[np.float64] | None = None
        self._t_span: tuple[float, float] | None = None
        self._last_population: Population | None = None

    @abstractmethod
    def transmission_rules(self) -> list[TransmissionRule]:
        """Return declarative interaction-driven transmission rules."""
        ...

    @abstractmethod
    def progression_rules(self) -> list[ProgressionRule]:
        """Return declarative spontaneous state progression rules."""
        ...

    def on_step(
        self,
        t: float,
        state: NDArray[np.int8],
        population: Population,
        params: Mapping[str, Any],
        rng: np.random.Generator,
    ) -> None:
        """
        Optional hook executed after each discrete step or event.

        Subclasses may override this to implement custom individual-level feedback,
        demography, behavioral adaptation, or logging.
        """
        return None

    @property
    def compartment_names(self) -> list[str]:
        """Mutually exclusive individual compartment names (excluding cumulative counters)."""
        return [v for v in self.state_variables if v not in self.counter_variables]

    @property
    def counter_names(self) -> list[str]:
        """Cumulative counter variable names in ``state_variables`` order."""
        return [v for v in self.state_variables if v in self.counter_variables]

    @property
    def diagram(self) -> str:
        """Mermaid diagram of the model (override in subclasses)."""
        return ""

    def __repr__(self) -> str:
        diag = self.diagram
        if diag:
            return f"```mermaid\n{diag}\n```"
        return f"<{type(self).__name__} (IBMModel)>"

    # -- initialization -----------------------------------------------------

    def initialize_states(
        self,
        inits: Any,
        population: Population,
        rng: np.random.Generator,
    ) -> tuple[NDArray[np.int8], NDArray[np.int64]]:
        """
        Convert ``inits`` into per-individual initial compartment codes and
        initial cumulative counter values.

        Supported ``inits`` formats:
            - Sequence of integer counts in ``state_variables`` order
              (e.g. ``[990, 10, 0]``). Individuals are assigned by random permutation.
            - Mapping ``{var_name: count_or_index_sequence}`` (e.g. ``{"I": 10}``
              or ``{"I": [0, 5, 12]}``). Unassigned individuals default to ``"S"``
              (or the first compartment).
            - Length-``N`` 1D array of integer compartment codes or string names.
            - Callable ``fn(population, rng) -> NDArray`` returning length-``N``
              state codes or names.
        """
        comp_names = self.compartment_names
        cnt_names = self.counter_names
        state_index = {name: i for i, name in enumerate(comp_names)}
        counter_index = {name: i for i, name in enumerate(cnt_names)}
        n_ind = population.n_individuals
        default_comp = state_index.get("S", 0)
        counters = np.zeros(len(cnt_names), dtype=np.int64)

        # 1. Callable initializer
        if callable(inits):
            raw = np.asarray(inits(population, rng))
            return self._parse_individual_state_array(raw, n_ind, state_index), counters

        # 2. Dict / Mapping initializer
        if isinstance(inits, Mapping):
            unknown = set(inits.keys()) - set(self.state_variables.keys())
            if unknown:
                raise ValidationError(
                    f"Unknown state variable(s) in inits: {sorted(unknown)}. "
                    f"Valid variables: {list(self.state_variables.keys())}"
                )

            states = np.full(n_ind, -1, dtype=np.int8)
            assigned_mask = np.zeros(n_ind, dtype=bool)
            count_specs: dict[int, int] = {}

            for var_name, val in inits.items():
                if var_name in counter_index:
                    c_int = self._require_nonneg_int(val, f"inits['{var_name}']")
                    counters[counter_index[var_name]] = c_int
                    continue
                code = state_index[var_name]
                if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(
                    val, bool
                ):
                    count_specs[code] = self._require_nonneg_int(val, f"inits['{var_name}']")
                else:
                    idx_arr = np.asarray(val, dtype=np.int64)
                    if idx_arr.ndim != 1:
                        raise ValidationError(
                            f"Index specification for inits['{var_name}'] must be 1D"
                        )
                    if idx_arr.size > 0 and (idx_arr.min() < 0 or idx_arr.max() >= n_ind):
                        raise ValidationError(
                            f"Individual index out of range [0, {n_ind}) in inits['{var_name}']"
                        )
                    if np.any(assigned_mask[idx_arr]):
                        raise ValidationError(
                            "Individual index assigned to multiple compartments "
                            f"in inits['{var_name}']"
                        )
                    states[idx_arr] = np.int8(code)
                    assigned_mask[idx_arr] = True

            remaining_idx = np.flatnonzero(~assigned_mask)
            total_requested = sum(count_specs.values())
            if total_requested > remaining_idx.size:
                raise ValidationError(
                    f"Initial compartment counts ({total_requested}) exceed unassigned "
                    f"population ({remaining_idx.size})"
                )

            perm = rng.permutation(remaining_idx)
            cursor = 0
            for code, cnt in count_specs.items():
                if cnt > 0:
                    states[perm[cursor : cursor + cnt]] = np.int8(code)
                    cursor += cnt

            if cursor < perm.size:
                if default_comp in count_specs and total_requested < remaining_idx.size:
                    assigned_total = total_requested + int(assigned_mask.sum())
                    raise ValidationError(
                        f"Sum of explicit compartment counts ({assigned_total}) "
                        f"does not equal population size ({n_ind})"
                    )
                states[perm[cursor:]] = np.int8(default_comp)

            return states, counters

        # 3. Individual-level array vs count sequence
        arr = np.asarray(inits)
        if arr.ndim != 1:
            raise ValidationError(f"inits must be 1D, got shape {arr.shape}")

        is_individual_array = (
            arr.dtype.kind in ("U", "S", "O")
            or (arr.size == n_ind and arr.size != len(self.state_variables))
            or (arr.size == n_ind and arr.dtype == np.int8)
        )
        if is_individual_array:
            return self._parse_individual_state_array(arr, n_ind, state_index), counters

        # 4. Count sequence in state_variables order
        if arr.size != len(self.state_variables):
            raise ValidationError(
                f"Expected {len(self.state_variables)} initial conditions "
                f"({list(self.state_variables.keys())}), got {arr.size}"
            )

        comp_counts: list[tuple[int, int]] = []
        for i, (var_name, raw_val) in enumerate(
            zip(self.state_variables.keys(), inits, strict=True)
        ):
            val_int = self._require_nonneg_int(raw_val, f"inits[{i}] ({var_name})")
            if var_name in counter_index:
                counters[counter_index[var_name]] = val_int
            else:
                comp_counts.append((state_index[var_name], val_int))

        total_comp = sum(c for _, c in comp_counts)
        if total_comp != n_ind:
            raise ValidationError(
                f"Sum of initial compartment counts ({total_comp}) must equal "
                f"population size ({n_ind})"
            )

        states = np.empty(n_ind, dtype=np.int8)
        perm = rng.permutation(n_ind)
        cursor = 0
        for code, cnt in comp_counts:
            if cnt > 0:
                states[perm[cursor : cursor + cnt]] = np.int8(code)
                cursor += cnt
        return states, counters

    @staticmethod
    def _require_nonneg_int(value: Any, label: str) -> int:
        if isinstance(value, bool):
            raise ValidationError(f"{label} must be a non-negative integer, got bool")
        if isinstance(value, (float, np.floating)):
            if value != int(value):
                raise ValidationError(
                    f"{label} must be an integer for IBM models, got {value}"
                )
            value = int(value)
        elif isinstance(value, (int, np.integer)):
            value = int(value)
        else:
            raise ValidationError(f"{label} must be a non-negative integer, got {value!r}")
        if value < 0:
            raise ValidationError(f"{label} must be non-negative, got {value}")
        return int(value)

    @staticmethod
    def _parse_individual_state_array(
        arr: NDArray[Any],
        n_ind: int,
        state_index: Mapping[str, int],
    ) -> NDArray[np.int8]:
        if arr.shape != (n_ind,):
            raise ValidationError(
                f"Individual initial state array must have length {n_ind}, got {arr.shape}"
            )
        if arr.dtype.kind in ("U", "S", "O"):
            out = np.empty(n_ind, dtype=np.int8)
            for i, name in enumerate(arr.tolist()):
                if name not in state_index:
                    raise ValidationError(
                        f"Unknown compartment name '{name}' at index {i}. "
                        f"Valid compartments: {list(state_index.keys())}"
                    )
                out[i] = np.int8(state_index[name])
            return out
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValidationError("Individual state code array must have integer or string dtype")
        codes = arr.astype(np.int8)
        n_comp = len(state_index)
        if codes.size > 0 and (int(codes.min()) < 0 or int(codes.max()) >= n_comp):
            raise ValidationError(
                f"Individual state codes must be in [0, {n_comp}), "
                f"got range [{int(codes.min())}, {int(codes.max())}]"
            )
        return codes

    # -- simulation ---------------------------------------------------------

    def __call__(
        self,
        inits: Any,
        trange: list[float],
        totpop: int | Mapping[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        *,
        population: Population | Any | None = None,
        mixing: MixingModel | None = None,
        engine: IBMEngine | None = None,
        interventions: Sequence[IBMIntervention] | None = None,
        reps: int = 1,
        seed: int | None = None,
        n_jobs: int = 1,
        n_points: int | None = None,
        record_events: bool = False,
        record_zones: bool = False,
        snapshot_times: Sequence[float] | None = None,
        validate: bool = True,
        **kwargs: Any,
    ) -> None:
        """
        Run the individual-based epidemic simulation.

        Supports both the standard ``epimodels`` positional call
        ``model(inits, trange, totpop, params, ...)`` (auto-generating a
        homogeneous population of size ``totpop``) and synthetic-population calls
        ``model(inits, trange, params=..., population=pop, mixing=...)``.

        Args:
            inits: Initial compartment counts, dict, individual state array, or callable.
            trange: Simulation interval ``[t0, tf]``.
            totpop: Total population size (optional when ``population`` is provided).
                If a ``dict`` is passed as the 3rd positional argument while
                ``params`` is ``None``, it is treated as ``params``.
            params: Dictionary of model parameter values.
            population: Optional population override for this call.
            mixing: Optional :class:`MixingModel` override for this call.
            engine: Optional :class:`IBMEngine` override for this call.
            interventions: Optional sequence of :class:`IBMIntervention`s for this call.
            reps: Number of stochastic replicates (default ``1``).
            seed: Random seed for reproducibility.
            n_jobs: Number of parallel worker processes (default ``1`` = serial).
            n_points: Output time grid resolution. When ``None`` and using
                :class:`DiscreteTimeEngine`, uses the natural simulation steps;
                for :class:`EventDrivenEngine`, defaults to ``101``.
            record_events: If True, record the full transmission tree (:class:`EventLog`).
            record_zones: If True and the population has spatial zones, record
                per-zone compartment counts.
            snapshot_times: Optional sequence of timestamps at which to store
                complete individual state vectors.
            validate: Whether to validate inputs (default ``True``).
        """
        # Convenience: allow model(inits, trange, params_dict) when population is attached
        if isinstance(totpop, Mapping) and params is None:
            params = dict(totpop)
            totpop = None

        if params is None:
            raise ValidationError("params dictionary is required")

        # Resolve population
        if population is not None:
            pop = Population.from_synthetic(population)
        elif self.population is not None:
            pop = self.population
        elif totpop is not None:
            n_val = self._require_nonneg_int(totpop, "totpop")
            if n_val < 1:
                raise ValidationError(f"totpop must be >= 1, got {totpop}")
            pop = Population.uniform(n_val)
        else:
            raise ValidationError(
                "Either totpop or a Population (at construction or call time) must be provided"
            )

        if totpop is not None:
            n_val = self._require_nonneg_int(totpop, "totpop")
            if n_val != pop.n_individuals:
                raise ValidationError(
                    f"totpop ({n_val}) does not match population size ({pop.n_individuals})"
                )

        active_mixing = mixing if mixing is not None else self.mixing
        active_engine = engine if engine is not None else self.engine
        active_interventions = (
            list(interventions) if interventions is not None else list(self.interventions)
        )

        if validate:
            self.validate_parameters(params)
            self.validate_time_range(trange)
            if reps < 1:
                raise ValidationError(f"reps must be >= 1, got {reps}")
            if n_jobs < 1:
                raise ValidationError(f"n_jobs must be >= 1, got {n_jobs}")
            if n_points is not None and n_points < 2:
                raise ValidationError(f"n_points must be >= 2, got {n_points}")

        self.param_values = OrderedDict(
            (k, params[k]) for k in self.parameters if k in params
        )

        t_span = (float(trange[0]), float(trange[1]))
        params_with_N = dict(params)
        params_with_N["N"] = pop.n_individuals
        active_mixing.prepare(pop)

        trajectories = self._run_replicates(
            pop=pop,
            inits=inits,
            t_span=t_span,
            params=params_with_N,
            mixing=active_mixing,
            engine=active_engine,
            interventions=active_interventions,
            reps=reps,
            seed=seed,
            n_jobs=n_jobs,
            record_events=record_events,
            record_zones=record_zones,
            snapshot_times=list(snapshot_times) if snapshot_times is not None else None,
        )

        # Build output time grid
        if n_points is not None:
            t_grid = np.linspace(t_span[0], t_span[1], n_points, dtype=np.float64)
        elif isinstance(active_engine, DiscreteTimeEngine):
            t_grid = trajectories[0].times.copy()
        else:
            t_grid = np.linspace(t_span[0], t_span[1], 101, dtype=np.float64)

        var_names = list(self.state_variables.keys())
        n_vars = len(var_names)
        all_states = np.empty((reps, t_grid.size, n_vars), dtype=np.float64)
        for i, traj in enumerate(trajectories):
            if (
                n_points is None
                and isinstance(active_engine, DiscreteTimeEngine)
                and traj.times.size == t_grid.size
                and np.allclose(traj.times, t_grid)
            ):
                all_states[i] = traj.counts.astype(np.float64)
            else:
                all_states[i] = traj.interpolate_to_grid(t_grid)

        self.traces = {"time": t_grid}
        for vi, vname in enumerate(var_names):
            if reps == 1:
                self.traces[vname] = all_states[0, :, vi]
            else:
                self.traces[vname] = all_states[:, :, vi]

        self._trajectories = trajectories
        self._n_reps = reps
        self._t_grid = t_grid
        self._t_span = t_span
        self._last_population = pop

    def _run_replicates(
        self,
        *,
        pop: Population,
        inits: Any,
        t_span: tuple[float, float],
        params: dict[str, Any],
        mixing: MixingModel,
        engine: IBMEngine,
        interventions: list[IBMIntervention],
        reps: int,
        seed: int | None,
        n_jobs: int,
        record_events: bool,
        record_zones: bool,
        snapshot_times: list[float] | None,
    ) -> list[IBMTrajectory]:
        if n_jobs == 1 or reps == 1:
            rng = np.random.default_rng(seed)
            out: list[IBMTrajectory] = []
            for _ in range(reps):
                init_states, init_counters = self.initialize_states(inits, pop, rng)
                traj = engine.run(
                    model=self,
                    population=pop,
                    initial_states=init_states,
                    initial_counters=init_counters,
                    t_span=t_span,
                    params=params,
                    mixing=mixing,
                    interventions=interventions,
                    rng=rng,
                    record_events=record_events,
                    record_zones=record_zones,
                    snapshot_times=snapshot_times,
                )
                out.append(traj)
            return out

        base_seed = (
            int(seed)
            if seed is not None
            else int(np.random.default_rng().integers(0, 2**31))
        )
        worker_model = self.copy(include_traces=False)
        args_list = [
            (
                worker_model,
                pop,
                inits,
                t_span,
                params,
                mixing,
                engine,
                interventions,
                base_seed + i,
                record_events,
                record_zones,
                snapshot_times,
            )
            for i in range(reps)
        ]

        trajectories: list[IBMTrajectory | None] = [None] * reps
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            futures = {
                executor.submit(_run_single_ibm_replicate, args): i
                for i, args in enumerate(args_list)
            }
            for future in as_completed(futures):
                trajectories[futures[future]] = future.result()

        return [t for t in trajectories if t is not None]

    # -- result accessors ---------------------------------------------------

    def _require_run(self) -> None:
        if not self.traces or not self._trajectories:
            raise ValueError("No simulation results. Run the model first.")

    def get_trajectory(self, replicate: int = 0) -> IBMTrajectory:
        """Return the raw :class:`IBMTrajectory` for replicate ``replicate``."""
        self._require_run()
        if replicate < 0 or replicate >= self._n_reps:
            raise IndexError(
                f"Replicate index {replicate} out of range [0, {self._n_reps})"
            )
        return self._trajectories[replicate]

    def get_replicate(self, i: int) -> dict[str, NDArray[np.float64]]:
        """Return grid-aligned trace dictionary for replicate ``i``."""
        self._require_run()
        if i < 0 or i >= self._n_reps:
            raise IndexError(f"Replicate index {i} out of range [0, {self._n_reps})")
        result: dict[str, NDArray[np.float64]] = {"time": self.traces["time"]}
        for vname in self.state_variables:
            data = self.traces[vname]
            result[vname] = data if self._n_reps == 1 else data[i]
        return result

    def get_mean(self) -> dict[str, NDArray[np.float64]]:
        """Return mean trajectory across replicates."""
        self._require_run()
        result: dict[str, NDArray[np.float64]] = {"time": self.traces["time"]}
        for vname in self.state_variables:
            data = self.traces[vname]
            result[vname] = data if self._n_reps == 1 else data.mean(axis=0)
        return result

    def get_variance(self) -> dict[str, NDArray[np.float64]]:
        """Return variance trajectory across replicates."""
        self._require_run()
        result: dict[str, NDArray[np.float64]] = {"time": self.traces["time"]}
        for vname in self.state_variables:
            data = self.traces[vname]
            result[vname] = np.zeros_like(data) if self._n_reps == 1 else data.var(axis=0)
        return result

    def get_quantiles(
        self, quantiles: Sequence[float] | None = None
    ) -> dict[float, dict[str, NDArray[np.float64]]]:
        """Return quantile trajectories across replicates."""
        self._require_run()
        q_list = list(quantiles) if quantiles is not None else [0.025, 0.5, 0.975]
        result: dict[float, dict[str, NDArray[np.float64]]] = {}
        for q in q_list:
            sub: dict[str, NDArray[np.float64]] = {"time": self.traces["time"]}
            for vname in self.state_variables:
                data = self.traces[vname]
                sub[vname] = data if self._n_reps == 1 else np.quantile(data, q, axis=0)
            result[q] = sub
        return result

    def get_event_log(self, replicate: int = 0) -> EventLog:
        """Return the :class:`EventLog` (transmission tree) for ``replicate``."""
        traj = self.get_trajectory(replicate)
        if traj.event_log is None:
            raise ValueError(
                "Event log was not recorded. Re-run with record_events=True."
            )
        return traj.event_log

    def empirical_rt(
        self, window: float = 1.0, replicate: int = 0
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Compute empirical case reproduction number :math:`R_c(t)` from the transmission tree."""
        assert self._t_span is not None
        return self.get_event_log(replicate).empirical_rt(self._t_span, window=window)

    def get_zone_traces(
        self, replicate: int = 0
    ) -> dict[Any, dict[str, NDArray[np.float64]]]:
        """
        Return per-zone compartment traces interpolated onto the output time grid.

        Requires ``record_zones=True`` and a population with ``spatial.zone_ids``.
        """
        traj = self.get_trajectory(replicate)
        if traj.zone_counts is None:
            raise ValueError(
                "Zone counts were not recorded. Re-run with record_zones=True "
                "on a Population with spatial.zone_ids."
            )
        assert self._t_grid is not None
        grid = self._t_grid
        idx = np.searchsorted(traj.times, grid, side="right") - 1
        idx = np.clip(idx, 0, traj.times.size - 1)

        comp_names = self.compartment_names
        out: dict[Any, dict[str, NDArray[np.float64]]] = {}
        for z_label, z_arr in traj.zone_counts.items():
            interp = z_arr[idx].astype(np.float64)
            z_dict: dict[str, NDArray[np.float64]] = {"time": grid}
            for ci, cname in enumerate(comp_names):
                z_dict[cname] = interp[:, ci]
            out[z_label] = z_dict
        return out

    def get_final_population(
        self, replicate: int = 0, as_geodataframe: bool = False
    ) -> Any:
        """
        Return the simulated :class:`Population` joined with final individual states
        as a ``pandas.DataFrame`` (or ``geopandas.GeoDataFrame`` if ``as_geodataframe=True``).
        """
        traj = self.get_trajectory(replicate)
        assert self._last_population is not None
        if as_geodataframe:
            return self._last_population.to_geodataframe(
                states=traj.final_states, state_names=self.compartment_names
            )
        return self._last_population.to_dataframe(
            states=traj.final_states, state_names=self.compartment_names
        )

    def summary(self) -> dict[str, Any]:
        """Return epidemic summary statistics (mirroring :meth:`CTMCModel.summary`)."""
        self._require_run()
        assert self._last_population is not None

        stats: dict[str, Any] = {
            "model": self.model_type or type(self).__name__,
            "n_individuals": self._last_population.n_individuals,
            "reps": self._n_reps,
        }
        time = self.traces["time"]
        stats["t_start"] = float(time[0])
        stats["t_end"] = float(time[-1])

        mean_data = self.get_mean()
        if "I" in mean_data:
            I_mean = mean_data["I"]
            stats["peak_I_mean"] = float(I_mean.max())
            stats["peak_time_mean"] = float(time[int(I_mean.argmax())])
        if "S" in mean_data:
            stats["final_S_mean"] = float(mean_data["S"][-1])
        if "R" in mean_data:
            stats["final_R_mean"] = float(mean_data["R"][-1])
        if "S" in mean_data and "I" in mean_data:
            s0 = float(mean_data["S"][0])
            s_final = float(mean_data["S"][-1])
            if s0 > 0:
                stats["attack_rate_mean"] = float((s0 - s_final) / s0)

        if self._n_reps > 1 and "I" in self.traces:
            I_data = self.traces["I"]
            extinct = sum(1 for i in range(self._n_reps) if I_data[i][-1] < 1)
            peaks = [float(I_data[i].max()) for i in range(self._n_reps)]
            stats["extinction_probability"] = extinct / self._n_reps
            stats["peak_I_median"] = float(np.median(peaks))
            stats["peak_I_ci"] = (
                float(np.quantile(peaks, 0.025)),
                float(np.quantile(peaks, 0.975)),
            )

        return stats

    def to_dataframe(self, replicate: int | None = None) -> Any:
        """
        Return simulation traces as a ``pandas.DataFrame``.

        Args:
            replicate: If ``None``, returns the ensemble mean; if an integer,
                returns that specific replicate.
        """
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "pandas is required for to_dataframe(). "
                "Install with: pip install epimodels[dataframe]"
            ) from exc

        self._require_run()
        data = self.get_replicate(replicate) if replicate is not None else self.get_mean()
        return pd.DataFrame(data)

    def plot_traces(  # type: ignore[override]
        self,
        vars: list[str] | None = None,
        show_ci: bool = True,
        show_reps: bool = False,
        alpha: float = 0.1,
        ci: float = 0.95,
        ax: Any = None,
    ) -> Any:
        """
        Plot simulation trajectories (mean + optional CI band and replicates).

        Args:
            vars: State variables to plot (defaults to all ``state_variables``).
            show_ci: Show credible interval band for multi-replicate runs.
            show_reps: Overlay individual replicate trajectories.
            alpha: Transparency for individual replicate traces.
            ci: Interval width (default ``0.95``).
            ax: Optional Matplotlib ``Axes``; created if ``None``.

        Returns:
            Matplotlib ``Axes``.
        """
        from matplotlib import pyplot as plt

        self._require_run()
        if ax is None:
            _, ax = plt.subplots()

        plot_vars = list(self.state_variables.keys()) if vars is None else vars
        time = self.traces["time"]

        for vname in plot_vars:
            if vname not in self.state_variables:
                continue
            data = self.traces[vname]
            if self._n_reps > 1 and show_reps:
                for i in range(self._n_reps):
                    ax.plot(time, data[i], alpha=alpha, linewidth=0.5)

            mean = data.mean(axis=0) if self._n_reps > 1 else data
            ax.plot(time, mean, linewidth=2, label=vname)

            if self._n_reps > 1 and show_ci:
                lo_q = (1.0 - ci) / 2.0
                hi_q = 1.0 - lo_q
                lo = np.quantile(data, lo_q, axis=0)
                hi = np.quantile(data, hi_q, axis=0)
                ax.fill_between(time, lo, hi, alpha=0.2)

        ax.legend(loc=0)
        ax.grid(True)
        ax.set_xlabel("Time")
        ax.set_ylabel("Count")
        ax.set_title(f"{self.model_type} (IBM)")
        return ax

    def reset(self) -> None:
        """Clear simulation results and internal trajectory cache."""
        super().reset()
        self._trajectories = []
        self._n_reps = 0
        self._t_grid = None
        self._t_span = None
        self._last_population = None
