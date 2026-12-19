"""
Pluggable contact, layered, network, and spatial mixing models for IBM simulations.

Each :class:`MixingModel` computes the per-individual instantaneous force of
infection :math:`\\lambda_i(t)` given a :class:`~epimodels.ibm.population.Population`
and the per-individual infectiousness vector, and supports optional exact
transmission-tree attribution via :meth:`MixingModel.sample_infector`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.spatial import cKDTree

from epimodels.ibm.population import (
    EARTH_RADIUS_KM,
    Population,
    pairwise_distances,
)
from epimodels.tools.contact_matrix import DEFAULT_AGE_BOUNDS, polymod_like_contact_matrix
from epimodels.tools.contact_matrix import enforce_reciprocity as _enforce_reciprocity

__all__ = [
    "MixingModel",
    "WellMixed",
    "GroupMixing",
    "SpatialKernelMixing",
    "MobilityMatrixMixing",
    "NetworkMixing",
    "MultiLayerMixing",
    "AgeContactMatrixMixing",
]


def _pick_from_weights(
    indices: NDArray[np.int64],
    weights: NDArray[np.float64],
    rng: np.random.Generator,
) -> int:
    """Sample one index from ``indices`` proportionally to positive ``weights``."""
    total = float(weights.sum())
    if indices.size == 0 or total <= 0.0:
        return -1
    probs = weights / total
    cumsum = np.cumsum(probs)
    pos = int(np.searchsorted(cumsum, rng.random()))
    if pos >= indices.size:
        pos = int(indices.size) - 1
    return int(indices[pos])


class MixingModel(ABC):
    """
    Abstract base class for contact and spatial mixing structures.

    Subclasses compute the instantaneous force of infection (hazard rate)
    experienced by every individual in the population.
    """

    name: str = "mixing"

    def prepare(self, population: Population) -> None:
        """
        Optional hook called once before simulation starts to precompute
        population-dependent structures (e.g., spatial kernel matrices).
        """
        return None

    @abstractmethod
    def force_of_infection(
        self,
        population: Population,
        state: NDArray[np.int8],
        infectious_weights: NDArray[np.float64],
        beta: float | NDArray[np.float64],
        t: float,
        layer_multipliers: Mapping[str, float] | None = None,
    ) -> NDArray[np.float64]:
        """
        Compute the instantaneous infection hazard rate for every individual.

        Args:
            population: The :class:`Population` being simulated.
            state: Current individual compartment codes, shape ``(N,)``.
            infectious_weights: Non-negative infectiousness contribution of each
                individual (0 for non-infectious individuals), shape ``(N,)``.
            beta: Scalar or length-``N`` baseline transmission rate.
            t: Current simulation time.
            layer_multipliers: Optional per-layer scalar multipliers (from interventions).

        Returns:
            Float64 array of shape ``(N,)`` with instantaneous hazard rates.
        """
        ...

    @abstractmethod
    def sample_infector(
        self,
        target_idx: int,
        population: Population,
        state: NDArray[np.int8],
        infectious_weights: NDArray[np.float64],
        beta: float | NDArray[np.float64],
        t: float,
        rng: np.random.Generator,
        layer_multipliers: Mapping[str, float] | None = None,
    ) -> tuple[int, str]:
        """
        Sample the infector individual index and layer name for a newly infected target.

        Invoked only when event/transmission-tree recording is enabled.

        Returns:
            ``(infector_index, layer_name)`` where ``infector_index == -1`` if
            no infector could be attributed.
        """
        ...


class WellMixed(MixingModel):
    """
    Homogeneous (mean-field) mixing across the entire population.

    With ``frequency_dependent=True`` (default), each individual experiences
    :math:`\\lambda_i = w \\cdot \\beta \\cdot s_i \\cdot \\frac{\\sum_j I_j}{N}`,
    matching standard compartmental ODE and CTMC models in ``epimodels``.

    Args:
        frequency_dependent: If True divide by ``N``; if False use density-dependent
            mass action :math:`\\beta \\sum_j I_j`.
        weight: Overall layer weight multiplier.
        name: Layer label for multi-layer compositions and event logs.
    """

    def __init__(
        self,
        frequency_dependent: bool = True,
        weight: float = 1.0,
        name: str = "well_mixed",
    ) -> None:
        if weight < 0:
            raise ValueError(f"weight must be non-negative, got {weight}")
        self.frequency_dependent = frequency_dependent
        self.weight = float(weight)
        self.name = name

    def _effective_weight(self, layer_multipliers: Mapping[str, float] | None) -> float:
        mult = 1.0 if layer_multipliers is None else float(layer_multipliers.get(self.name, 1.0))
        return self.weight * mult

    def force_of_infection(
        self,
        population: Population,
        state: NDArray[np.int8],
        infectious_weights: NDArray[np.float64],
        beta: float | NDArray[np.float64],
        t: float,
        layer_multipliers: Mapping[str, float] | None = None,
    ) -> NDArray[np.float64]:
        n = population.n_individuals
        eff_w = self._effective_weight(layer_multipliers)
        total_inf = float(infectious_weights.sum())
        if eff_w <= 0.0 or total_inf <= 0.0:
            return np.zeros(n, dtype=np.float64)

        pressure = total_inf / n if self.frequency_dependent else total_inf
        susc = population.susceptibility_array()
        return np.asarray(eff_w * beta * susc * pressure, dtype=np.float64)

    def sample_infector(
        self,
        target_idx: int,
        population: Population,
        state: NDArray[np.int8],
        infectious_weights: NDArray[np.float64],
        beta: float | NDArray[np.float64],
        t: float,
        rng: np.random.Generator,
        layer_multipliers: Mapping[str, float] | None = None,
    ) -> tuple[int, str]:
        inf_idx = np.flatnonzero(infectious_weights > 0.0)
        if inf_idx.size == 0:
            return -1, self.name
        w = infectious_weights[inf_idx]
        if target_idx in inf_idx and inf_idx.size > 1:
            mask = inf_idx != target_idx
            inf_idx = inf_idx[mask]
            w = w[mask]
        chosen = _pick_from_weights(inf_idx.astype(np.int64), w, rng)
        return chosen, self.name


class GroupMixing(MixingModel):
    """
    Vectorized :math:`O(N)` mixing within discrete groups (households, schools,
    workplaces, or geographic zones).

    Individuals with negative group IDs (``< 0``) are treated as non-members
    and receive zero force of infection from this layer.

    Args:
        group_name: Key in ``population.groups`` (or ``"zone"`` to use
            ``population.spatial.zone_ids``).
        weight: Layer contact weight multiplier.
        denominator: How group infectious load is normalized:
            - ``"n"``: divide by group size :math:`N_g` (default).
            - ``"n_minus_1"``: divide by :math:`\\max(N_g - 1, 1)` (zero for singletons).
            - ``"density"``: unnormalized sum of infectious weights in the group.
        name: Optional layer name (defaults to ``group_name``).
    """

    def __init__(
        self,
        group_name: str,
        weight: float = 1.0,
        denominator: Literal["n", "n_minus_1", "density"] = "n",
        name: str | None = None,
    ) -> None:
        if weight < 0:
            raise ValueError(f"weight must be non-negative, got {weight}")
        if denominator not in ("n", "n_minus_1", "density"):
            raise ValueError(
                f"denominator must be 'n', 'n_minus_1', or 'density', got {denominator!r}"
            )
        self.group_name = group_name
        self.weight = float(weight)
        self.denominator = denominator
        self.name = name or group_name

    def _effective_weight(self, layer_multipliers: Mapping[str, float] | None) -> float:
        mult = 1.0 if layer_multipliers is None else float(layer_multipliers.get(self.name, 1.0))
        return self.weight * mult

    def force_of_infection(
        self,
        population: Population,
        state: NDArray[np.int8],
        infectious_weights: NDArray[np.float64],
        beta: float | NDArray[np.float64],
        t: float,
        layer_multipliers: Mapping[str, float] | None = None,
    ) -> NDArray[np.float64]:
        n = population.n_individuals
        eff_w = self._effective_weight(layer_multipliers)
        if eff_w <= 0.0 or not np.any(infectious_weights > 0.0):
            return np.zeros(n, dtype=np.float64)

        groups = population.get_group(self.group_name)
        valid = groups >= 0
        if not valid.any():
            return np.zeros(n, dtype=np.float64)

        g_valid = groups[valid]
        n_groups = int(g_valid.max()) + 1
        group_inf = np.bincount(g_valid, weights=infectious_weights[valid], minlength=n_groups)
        group_size = np.bincount(g_valid, minlength=n_groups).astype(np.float64)

        # Subtract self-contribution (0 for susceptibles, prevents self-hazard otherwise)
        others_inf = np.maximum(group_inf[g_valid] - infectious_weights[valid], 0.0)
        sizes = group_size[g_valid]

        if self.denominator == "n":
            pressure_valid = others_inf / np.maximum(sizes, 1.0)
        elif self.denominator == "n_minus_1":
            pressure_valid = np.where(sizes > 1.0, others_inf / np.maximum(sizes - 1.0, 1.0), 0.0)
        else:
            pressure_valid = others_inf

        pressure = np.zeros(n, dtype=np.float64)
        pressure[valid] = pressure_valid
        susc = population.susceptibility_array()
        return np.asarray(eff_w * beta * susc * pressure, dtype=np.float64)

    def sample_infector(
        self,
        target_idx: int,
        population: Population,
        state: NDArray[np.int8],
        infectious_weights: NDArray[np.float64],
        beta: float | NDArray[np.float64],
        t: float,
        rng: np.random.Generator,
        layer_multipliers: Mapping[str, float] | None = None,
    ) -> tuple[int, str]:
        groups = population.get_group(self.group_name)
        g = int(groups[target_idx])
        if g < 0:
            return -1, self.name
        members = np.flatnonzero((groups == g) & (infectious_weights > 0.0))
        if members.size == 0:
            return -1, self.name
        mask = members != target_idx
        members = members[mask]
        if members.size == 0:
            return -1, self.name
        chosen = _pick_from_weights(members.astype(np.int64), infectious_weights[members], rng)
        return chosen, self.name


def _eval_kernel(
    dist: NDArray[np.float64],
    kernel: Literal["exponential", "gaussian", "power_law", "cutoff"]
    | Callable[[NDArray[np.float64]], NDArray[np.float64]],
    scale: float,
    power: float,
) -> NDArray[np.float64]:
    """Evaluate a distance decay kernel on a distance array."""
    if callable(kernel):
        return np.asarray(kernel(dist), dtype=np.float64)
    if kernel == "exponential":
        return np.exp(-dist / scale)
    if kernel == "gaussian":
        return np.exp(-0.5 * (dist / scale) ** 2)
    if kernel == "power_law":
        return (1.0 + dist / scale) ** (-power)
    if kernel == "cutoff":
        return (dist <= scale).astype(np.float64)
    raise ValueError(
        f"Unknown spatial kernel '{kernel}'. "
        "Use 'exponential', 'gaussian', 'power_law', 'cutoff', or a callable."
    )


def _coords_to_unit_sphere(coords_lon_lat: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert ``(lon, lat)`` degrees to 3D unit-sphere Cartesian coordinates."""
    lon = np.radians(coords_lon_lat[:, 0])
    lat = np.radians(coords_lon_lat[:, 1])
    cos_lat = np.cos(lat)
    return np.column_stack([cos_lat * np.cos(lon), cos_lat * np.sin(lon), np.sin(lat)])


class SpatialKernelMixing(MixingModel):
    """
    Distance-decay spatial mixing over real geographic or planar coordinates.

    Supports both:

    - **Individual-level** coordinates (``use_zones=False``): uses a ``cKDTree``
      (exact Euclidean or exact 3D unit-sphere chord query for Haversine km)
      when ``cutoff`` is given, producing a sparse CSR weight matrix.
    - **Zone-level** aggregation (``use_zones=True``): aggregates infectious load
      over discrete zones (e.g., census tracts / municipalities / H3 hexes) and
      couples zones via a :math:`(Z, Z)` kernel matrix in :math:`O(N + Z^2)`.

    Args:
        kernel: ``"exponential"``, ``"gaussian"``, ``"power_law"``, ``"cutoff"``,
            or a custom callable ``f(distances) -> weights``.
        scale: Characteristic distance scale (in coordinate units, or km for geographic CRS).
        cutoff: Optional maximum interaction distance; enables sparse KD-tree construction.
        power: Exponent for ``"power_law"`` kernel ``(1 + d / scale) ** (-power)``.
        weight: Layer weight multiplier.
        use_zones: If True, compute kernel coupling between zone centroids instead
            of individual coordinates.
        normalize: If True (default), normalize kernel weights so that a fully
            infectious neighborhood yields unit pressure (preserving ``beta`` scale).
        exclude_self: For individual-level mixing, exclude self-loops.
        name: Layer name.
    """

    def __init__(
        self,
        kernel: Literal["exponential", "gaussian", "power_law", "cutoff"]
        | Callable[[NDArray[np.float64]], NDArray[np.float64]] = "exponential",
        scale: float = 1.0,
        cutoff: float | None = None,
        power: float = 2.0,
        weight: float = 1.0,
        use_zones: bool = False,
        normalize: bool = True,
        exclude_self: bool = True,
        name: str = "spatial",
    ) -> None:
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        if cutoff is not None and cutoff <= 0:
            raise ValueError(f"cutoff must be positive, got {cutoff}")
        if weight < 0:
            raise ValueError(f"weight must be non-negative, got {weight}")
        self.kernel = kernel
        self.scale = float(scale)
        self.cutoff = float(cutoff) if cutoff is not None else None
        self.power = float(power)
        self.weight = float(weight)
        self.use_zones = use_zones
        self.normalize = normalize
        self.exclude_self = exclude_self
        self.name = name

        self._cached_pop_id: int | None = None
        self._cached_n: int = 0
        self._ind_matrix: sparse.csr_matrix | None = None
        self._zone_kernel: NDArray[np.float64] | None = None

    def _effective_weight(self, layer_multipliers: Mapping[str, float] | None) -> float:
        mult = 1.0 if layer_multipliers is None else float(layer_multipliers.get(self.name, 1.0))
        return self.weight * mult

    def prepare(self, population: Population) -> None:
        """Build and cache the spatial kernel matrix for ``population``."""
        pop_key = id(population)
        if self._cached_pop_id == pop_key and self._cached_n == population.n_individuals:
            if self.use_zones and self._zone_kernel is not None:
                return
            if not self.use_zones and self._ind_matrix is not None:
                return

        coord_sys = population.spatial.coordinate_system
        if self.use_zones:
            centroids = population.spatial.get_zone_centroids()
            dists = pairwise_distances(centroids, centroids, coordinate_system=coord_sys)
            kmat = _eval_kernel(dists, self.kernel, self.scale, self.power)
            if self.cutoff is not None:
                kmat = np.where(dists <= self.cutoff, kmat, 0.0)
            self._zone_kernel = np.asarray(kmat, dtype=np.float64)
            self._ind_matrix = None
        else:
            if population.spatial.coordinates is None:
                raise ValueError(
                    "SpatialKernelMixing requires population.spatial.coordinates "
                    "(or set use_zones=True with zone centroids)."
                )
            coords = population.spatial.coordinates
            n = population.n_individuals
            effective_cutoff = self.cutoff
            if effective_cutoff is None and self.kernel == "cutoff":
                effective_cutoff = self.scale

            if effective_cutoff is not None:
                if coord_sys == "geographic":
                    sphere = _coords_to_unit_sphere(coords)
                    max_chord = 2.0 * np.sin(
                        min(effective_cutoff / (2.0 * EARTH_RADIUS_KM), np.pi / 2.0)
                    )
                    tree = cKDTree(sphere)
                    pairs = tree.query_pairs(r=max_chord, output_type="ndarray")
                    if pairs.size > 0:
                        diff = sphere[pairs[:, 0]] - sphere[pairs[:, 1]]
                        chord = np.linalg.norm(diff, axis=1)
                        pair_dist = (
                            2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord * 0.5, 0.0, 1.0))
                        )
                    else:
                        pair_dist = np.empty(0, dtype=np.float64)
                else:
                    tree = cKDTree(coords)
                    pairs = tree.query_pairs(r=effective_cutoff, output_type="ndarray")
                    if pairs.size > 0:
                        diff = coords[pairs[:, 0]] - coords[pairs[:, 1]]
                        pair_dist = np.linalg.norm(diff, axis=1)
                    else:
                        pair_dist = np.empty(0, dtype=np.float64)

                if pairs.size > 0:
                    w_vals = _eval_kernel(pair_dist, self.kernel, self.scale, self.power)
                    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
                    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
                    data = np.concatenate([w_vals, w_vals])
                else:
                    rows = np.empty(0, dtype=np.int64)
                    cols = np.empty(0, dtype=np.int64)
                    data = np.empty(0, dtype=np.float64)

                if not self.exclude_self:
                    diag_w = _eval_kernel(
                        np.zeros(n, dtype=np.float64), self.kernel, self.scale, self.power
                    )
                    rows = np.concatenate([rows, np.arange(n, dtype=np.int64)])
                    cols = np.concatenate([cols, np.arange(n, dtype=np.int64)])
                    data = np.concatenate([data, diag_w])

                mat = sparse.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float64)
            else:
                dists = pairwise_distances(coords, coords, coordinate_system=coord_sys)
                kmat = _eval_kernel(dists, self.kernel, self.scale, self.power)
                if self.exclude_self:
                    np.fill_diagonal(kmat, 0.0)
                mat = sparse.csr_matrix(kmat, dtype=np.float64)

            if self.normalize:
                row_sums = np.asarray(mat.sum(axis=1)).ravel()
                inv_sums = np.where(row_sums > 0.0, 1.0 / row_sums, 0.0)
                mat = sparse.diags(inv_sums) @ mat
                mat = mat.tocsr()

            self._ind_matrix = mat
            self._zone_kernel = None

        self._cached_pop_id = pop_key
        self._cached_n = population.n_individuals

    def force_of_infection(
        self,
        population: Population,
        state: NDArray[np.int8],
        infectious_weights: NDArray[np.float64],
        beta: float | NDArray[np.float64],
        t: float,
        layer_multipliers: Mapping[str, float] | None = None,
    ) -> NDArray[np.float64]:
        n = population.n_individuals
        eff_w = self._effective_weight(layer_multipliers)
        if eff_w <= 0.0 or not np.any(infectious_weights > 0.0):
            return np.zeros(n, dtype=np.float64)

        self.prepare(population)
        susc = population.susceptibility_array()

        if self.use_zones:
            assert self._zone_kernel is not None
            z_ids = population.spatial.zone_ids
            if z_ids is None:
                raise ValueError(
                    "SpatialKernelMixing(use_zones=True) requires population.spatial.zone_ids"
                )
            n_z = self._zone_kernel.shape[0]
            valid = z_ids >= 0
            z_valid = z_ids[valid]
            z_inf = np.bincount(z_valid, weights=infectious_weights[valid], minlength=n_z)
            z_pop = np.bincount(z_valid, minlength=n_z).astype(np.float64)

            num = self._zone_kernel @ z_inf
            if self.normalize:
                denom = self._zone_kernel @ z_pop
                z_pressure = np.where(denom > 0.0, num / denom, 0.0)
            else:
                z_pressure = num

            pressure = np.zeros(n, dtype=np.float64)
            pressure[valid] = z_pressure[z_valid]
            return np.asarray(eff_w * beta * susc * pressure, dtype=np.float64)

        assert self._ind_matrix is not None
        pressure = np.asarray(self._ind_matrix @ infectious_weights, dtype=np.float64)
        return np.asarray(eff_w * beta * susc * pressure, dtype=np.float64)

    def sample_infector(
        self,
        target_idx: int,
        population: Population,
        state: NDArray[np.int8],
        infectious_weights: NDArray[np.float64],
        beta: float | NDArray[np.float64],
        t: float,
        rng: np.random.Generator,
        layer_multipliers: Mapping[str, float] | None = None,
    ) -> tuple[int, str]:
        self.prepare(population)
        if self.use_zones:
            assert self._zone_kernel is not None
            z_ids = population.spatial.zone_ids
            if z_ids is None:
                return -1, self.name
            tz = int(z_ids[target_idx])
            if tz < 0:
                return -1, self.name
            n_z = self._zone_kernel.shape[0]
            valid = z_ids >= 0
            z_inf = np.bincount(z_ids[valid], weights=infectious_weights[valid], minlength=n_z)
            zone_weights = self._zone_kernel[tz] * z_inf
            src_zone = _pick_from_weights(np.arange(n_z, dtype=np.int64), zone_weights, rng)
            if src_zone < 0:
                return -1, self.name
            candidates = np.flatnonzero((z_ids == src_zone) & (infectious_weights > 0.0))
            candidates = candidates[candidates != target_idx]
            chosen = _pick_from_weights(
                candidates.astype(np.int64), infectious_weights[candidates], rng
            )
            return chosen, self.name

        assert self._ind_matrix is not None
        row_start = int(self._ind_matrix.indptr[target_idx])
        row_end = int(self._ind_matrix.indptr[target_idx + 1])
        cols = self._ind_matrix.indices[row_start:row_end]
        if cols.size == 0:
            return -1, self.name
        w = self._ind_matrix.data[row_start:row_end] * infectious_weights[cols]
        chosen = _pick_from_weights(cols.astype(np.int64), w, rng)
        return chosen, self.name


class MobilityMatrixMixing(MixingModel):
    """
    Origin-destination (OD) mobility / commuting mixing across geographic zones.

    Given a :math:`(Z, Z)` matrix :math:`M` where :math:`M_{ab}` is the fraction
    of time residents of zone :math:`a` spend in zone :math:`b`:

    .. math::

        I^{\\text{dest}}_b = \\sum_c M_{cb} W_c, \\quad
        N^{\\text{dest}}_b = \\sum_c M_{cb} N_c, \\quad
        \\Lambda^{\\text{orig}}_a = \\sum_b M_{ab} \\frac{I^{\\text{dest}}_b}{N^{\\text{dest}}_b}

    Accepts both dense NumPy arrays and ``scipy.sparse`` matrices so large
    census/commuting networks run in :math:`O(N + \\text{nnz}(M))`.

    Args:
        matrix: ``(Z, Z)`` non-negative OD matrix (dense or sparse).
        weight: Layer weight multiplier.
        zone_group: Group name in ``population.groups`` (defaults to ``"zone"``,
            which reads ``population.spatial.zone_ids``).
        row_normalize: If True (default), normalize non-zero rows of ``matrix`` to sum to 1.
        name: Layer name.
    """

    def __init__(
        self,
        matrix: NDArray[np.floating] | sparse.spmatrix,
        weight: float = 1.0,
        zone_group: str = "zone",
        row_normalize: bool = True,
        name: str = "mobility",
    ) -> None:
        if weight < 0:
            raise ValueError(f"weight must be non-negative, got {weight}")
        if sparse.issparse(matrix):
            mat: sparse.csr_matrix = matrix.tocsr().astype(np.float64)  # type: ignore[union-attr]
        else:
            arr = np.asarray(matrix, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
                raise ValueError(f"Mobility matrix must be square 2D, got shape {arr.shape}")
            mat = sparse.csr_matrix(arr, dtype=np.float64)

        if mat.shape[0] != mat.shape[1]:
            raise ValueError(f"Mobility matrix must be square, got shape {mat.shape}")
        if mat.data.size > 0 and np.any(mat.data < 0):
            raise ValueError("Mobility matrix entries must be non-negative")

        if row_normalize:
            row_sums = np.asarray(mat.sum(axis=1)).ravel()
            inv_sums = np.where(row_sums > 0.0, 1.0 / row_sums, 0.0)
            mat = (sparse.diags(inv_sums) @ mat).tocsr()

        self.matrix: sparse.csr_matrix = mat
        self.n_zones: int = int(mat.shape[0])
        self.weight = float(weight)
        self.zone_group = zone_group
        self.name = name

    def _effective_weight(self, layer_multipliers: Mapping[str, float] | None) -> float:
        mult = 1.0 if layer_multipliers is None else float(layer_multipliers.get(self.name, 1.0))
        return self.weight * mult

    def force_of_infection(
        self,
        population: Population,
        state: NDArray[np.int8],
        infectious_weights: NDArray[np.float64],
        beta: float | NDArray[np.float64],
        t: float,
        layer_multipliers: Mapping[str, float] | None = None,
    ) -> NDArray[np.float64]:
        n = population.n_individuals
        eff_w = self._effective_weight(layer_multipliers)
        if eff_w <= 0.0 or not np.any(infectious_weights > 0.0):
            return np.zeros(n, dtype=np.float64)

        z_ids = population.get_group(self.zone_group)
        valid = z_ids >= 0
        if not valid.any():
            return np.zeros(n, dtype=np.float64)
        z_valid = z_ids[valid]
        if int(z_valid.max()) >= self.n_zones:
            raise ValueError(
                f"Zone index {int(z_valid.max())} out of bounds for mobility matrix "
                f"of size {self.n_zones}"
            )

        z_inf = np.bincount(z_valid, weights=infectious_weights[valid], minlength=self.n_zones)
        z_pop = np.bincount(z_valid, minlength=self.n_zones).astype(np.float64)

        dest_inf = np.asarray(self.matrix.T @ z_inf, dtype=np.float64)
        dest_pop = np.asarray(self.matrix.T @ z_pop, dtype=np.float64)
        dest_prev = np.where(dest_pop > 0.0, dest_inf / dest_pop, 0.0)
        orig_pressure = np.asarray(self.matrix @ dest_prev, dtype=np.float64)

        pressure = np.zeros(n, dtype=np.float64)
        pressure[valid] = orig_pressure[z_valid]
        susc = population.susceptibility_array()
        return np.asarray(eff_w * beta * susc * pressure, dtype=np.float64)

    def sample_infector(
        self,
        target_idx: int,
        population: Population,
        state: NDArray[np.int8],
        infectious_weights: NDArray[np.float64],
        beta: float | NDArray[np.float64],
        t: float,
        rng: np.random.Generator,
        layer_multipliers: Mapping[str, float] | None = None,
    ) -> tuple[int, str]:
        z_ids = population.get_group(self.zone_group)
        tz = int(z_ids[target_idx])
        if tz < 0:
            return -1, self.name

        valid = z_ids >= 0
        z_valid = z_ids[valid]
        z_inf = np.bincount(z_valid, weights=infectious_weights[valid], minlength=self.n_zones)
        z_pop = np.bincount(z_valid, minlength=self.n_zones).astype(np.float64)
        dest_inf = np.asarray(self.matrix.T @ z_inf, dtype=np.float64)
        dest_pop = np.asarray(self.matrix.T @ z_pop, dtype=np.float64)
        dest_prev = np.where(dest_pop > 0.0, dest_inf / dest_pop, 0.0)

        # Pick destination zone where exposure happened
        r0, r1 = int(self.matrix.indptr[tz]), int(self.matrix.indptr[tz + 1])
        dest_cols = self.matrix.indices[r0:r1]
        dest_weights = self.matrix.data[r0:r1] * dest_prev[dest_cols]
        dest_zone = _pick_from_weights(dest_cols.astype(np.int64), dest_weights, rng)
        if dest_zone < 0:
            return -1, self.name

        # Pick origin zone of the infector who visited dest_zone
        col_vec = np.asarray(self.matrix[:, dest_zone].toarray(), dtype=np.float64).ravel()
        src_weights = np.asarray(col_vec * z_inf, dtype=np.float64)
        src_zone = _pick_from_weights(np.arange(self.n_zones, dtype=np.int64), src_weights, rng)
        if src_zone < 0:
            return -1, self.name

        candidates = np.flatnonzero((z_ids == src_zone) & (infectious_weights > 0.0))
        candidates = candidates[candidates != target_idx]
        chosen = _pick_from_weights(
            candidates.astype(np.int64), infectious_weights[candidates], rng
        )
        return chosen, self.name


def _graph_to_csr(graph: Any, n_nodes: int | None = None) -> sparse.csr_matrix:
    """Convert a sparse matrix, 2D array, adjacency dict, or NetworkX graph to CSR."""
    if sparse.issparse(graph):
        mat: sparse.csr_matrix = graph.tocsr().astype(np.float64)  # type: ignore[attr-defined]
        if mat.shape[0] != mat.shape[1]:
            raise ValueError(f"Adjacency matrix must be square, got {mat.shape}")
        return mat

    if hasattr(graph, "adj") and hasattr(graph, "nodes"):  # NetworkX-like
        nodes = list(graph.nodes())
        index = {node: i for i, node in enumerate(nodes)}
        n = len(nodes)
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        for u in nodes:
            ui = index[u]
            for v, edata in graph.adj[u].items():
                rows.append(ui)
                cols.append(index[v])
                w = edata.get("weight", 1.0) if isinstance(edata, Mapping) else 1.0
                data.append(float(w))
        return sparse.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float64)

    if isinstance(graph, Mapping):
        nodes = list(graph.keys())
        index = {node: i for i, node in enumerate(nodes)}
        n = len(nodes)
        rows = []
        cols = []
        data = []
        for u in nodes:
            ui = index[u]
            neighbors = graph[u]
            for v in neighbors:
                rows.append(ui)
                cols.append(index[v])
                data.append(1.0)
        return sparse.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float64)

    arr = np.asarray(graph, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
        return sparse.csr_matrix(arr, dtype=np.float64)

    raise TypeError(
        "graph must be a scipy.sparse matrix, 2D adjacency array, "
        "adjacency dict {node: neighbors}, or a NetworkX graph"
    )


class NetworkMixing(MixingModel):
    """
    Contact-network mixing backed by a sparse CSR adjacency matrix.

    Accepts ``scipy.sparse`` matrices, 2D NumPy adjacency arrays, adjacency
    dictionaries ``{node: neighbors}``, or duck-typed NetworkX graphs (matching
    :mod:`epimodels.network` without requiring ``networkx``).

    Args:
        graph: Network representation with ``N`` nodes matching the population size.
        weight: Layer weight multiplier.
        normalize_by_degree: If True, divide each node's incoming infection load
            by its weighted degree (frequency-dependent network mixing); if False
            (default), hazard scales linearly with the number of infectious neighbors
            (matching :class:`~epimodels.network.NetworkSIR`).
        name: Layer name.
    """

    def __init__(
        self,
        graph: Any,
        weight: float = 1.0,
        normalize_by_degree: bool = False,
        name: str = "network",
    ) -> None:
        if weight < 0:
            raise ValueError(f"weight must be non-negative, got {weight}")
        adj = _graph_to_csr(graph)
        if normalize_by_degree:
            deg = np.asarray(adj.sum(axis=1)).ravel()
            inv_deg = np.where(deg > 0.0, 1.0 / deg, 0.0)
            adj = (sparse.diags(inv_deg) @ adj).tocsr()
        self.adj: sparse.csr_matrix = adj
        self.n_nodes: int = int(adj.shape[0])
        self.weight = float(weight)
        self.normalize_by_degree = normalize_by_degree
        self.name = name

    def _effective_weight(self, layer_multipliers: Mapping[str, float] | None) -> float:
        mult = 1.0 if layer_multipliers is None else float(layer_multipliers.get(self.name, 1.0))
        return self.weight * mult

    def force_of_infection(
        self,
        population: Population,
        state: NDArray[np.int8],
        infectious_weights: NDArray[np.float64],
        beta: float | NDArray[np.float64],
        t: float,
        layer_multipliers: Mapping[str, float] | None = None,
    ) -> NDArray[np.float64]:
        n = population.n_individuals
        if n != self.n_nodes:
            raise ValueError(
                f"NetworkMixing graph has {self.n_nodes} nodes, "
                f"but population has {n} individuals"
            )
        eff_w = self._effective_weight(layer_multipliers)
        if eff_w <= 0.0 or not np.any(infectious_weights > 0.0):
            return np.zeros(n, dtype=np.float64)

        pressure = np.asarray(self.adj @ infectious_weights, dtype=np.float64)
        susc = population.susceptibility_array()
        return np.asarray(eff_w * beta * susc * pressure, dtype=np.float64)

    def sample_infector(
        self,
        target_idx: int,
        population: Population,
        state: NDArray[np.int8],
        infectious_weights: NDArray[np.float64],
        beta: float | NDArray[np.float64],
        t: float,
        rng: np.random.Generator,
        layer_multipliers: Mapping[str, float] | None = None,
    ) -> tuple[int, str]:
        r0 = int(self.adj.indptr[target_idx])
        r1 = int(self.adj.indptr[target_idx + 1])
        cols = self.adj.indices[r0:r1]
        if cols.size == 0:
            return -1, self.name
        w = self.adj.data[r0:r1] * infectious_weights[cols]
        chosen = _pick_from_weights(cols.astype(np.int64), w, rng)
        return chosen, self.name


class MultiLayerMixing(MixingModel):
    """
    Composite mixing across multiple named contact/spatial layers (e.g.,
    household + school + workplace + spatial community).

    Supports an optional time-varying ``schedule(t) -> {layer_name: multiplier}``
    (e.g., weekday/weekend schedules) as well as dynamic intervention overrides
    via :class:`~epimodels.ibm.interventions.LayerIntervention`.

    Args:
        layers: Sequence of ``(layer_name, mixing_model, weight)`` tuples,
            ``MixingModel`` instances, or a mapping ``{layer_name: mixing_model}``.
        schedule: Optional callable ``schedule(t)`` returning a mapping of
            layer names to multiplicative weights at time ``t``.
        name: Composite mixing label.
    """

    def __init__(
        self,
        layers: Sequence[MixingModel | tuple[str, MixingModel, float]]
        | Mapping[str, MixingModel | tuple[MixingModel, float]],
        schedule: Callable[[float], Mapping[str, float]] | None = None,
        name: str = "multi_layer",
    ) -> None:
        parsed: list[tuple[str, MixingModel, float]] = []
        if isinstance(layers, Mapping):
            for lname, item in layers.items():
                if isinstance(item, tuple):
                    model, w = item
                    parsed.append((str(lname), model, float(w)))
                else:
                    parsed.append((str(lname), item, 1.0))
        else:
            for entry in layers:
                if isinstance(entry, MixingModel):
                    parsed.append((entry.name, entry, 1.0))
                else:
                    lname, model, w = entry
                    parsed.append((str(lname), model, float(w)))

        if not parsed:
            raise ValueError("MultiLayerMixing requires at least one layer")
        for lname, _, w in parsed:
            if w < 0:
                raise ValueError(f"Weight for layer '{lname}' must be non-negative, got {w}")

        self.layers: list[tuple[str, MixingModel, float]] = parsed
        self.schedule = schedule
        self.name = name

    def prepare(self, population: Population) -> None:
        for _, layer, _ in self.layers:
            layer.prepare(population)

    def _layer_multiplier(
        self,
        lname: str,
        base_weight: float,
        t: float,
        layer_multipliers: Mapping[str, float] | None,
    ) -> float:
        mult = base_weight
        if self.schedule is not None:
            sched = self.schedule(t)
            if lname in sched:
                mult *= float(sched[lname])
        if layer_multipliers is not None and lname in layer_multipliers:
            mult *= float(layer_multipliers[lname])
        return mult

    def force_of_infection(
        self,
        population: Population,
        state: NDArray[np.int8],
        infectious_weights: NDArray[np.float64],
        beta: float | NDArray[np.float64],
        t: float,
        layer_multipliers: Mapping[str, float] | None = None,
    ) -> NDArray[np.float64]:
        total = np.zeros(population.n_individuals, dtype=np.float64)
        for lname, layer, base_w in self.layers:
            eff_w = self._layer_multiplier(lname, base_w, t, layer_multipliers)
            if eff_w <= 0.0:
                continue
            # Pass layer_multipliers=None for this layer since we already applied
            # the named layer multiplier here (avoiding double scaling when lname == layer.name).
            sub_mults = (
                {k: v for k, v in layer_multipliers.items() if k != lname}
                if layer_multipliers is not None
                else None
            )
            total += eff_w * layer.force_of_infection(
                population, state, infectious_weights, beta, t, layer_multipliers=sub_mults
            )
        return total

    def sample_infector(
        self,
        target_idx: int,
        population: Population,
        state: NDArray[np.int8],
        infectious_weights: NDArray[np.float64],
        beta: float | NDArray[np.float64],
        t: float,
        rng: np.random.Generator,
        layer_multipliers: Mapping[str, float] | None = None,
    ) -> tuple[int, str]:
        layer_hazards: list[float] = []
        active_layers: list[tuple[str, MixingModel]] = []
        for lname, layer, base_w in self.layers:
            eff_w = self._layer_multiplier(lname, base_w, t, layer_multipliers)
            if eff_w <= 0.0:
                continue
            sub_mults = (
                {k: v for k, v in layer_multipliers.items() if k != lname}
                if layer_multipliers is not None
                else None
            )
            foi = layer.force_of_infection(
                population, state, infectious_weights, beta, t, layer_multipliers=sub_mults
            )
            h = float(eff_w * foi[target_idx])
            if h > 0.0:
                layer_hazards.append(h)
                active_layers.append((lname, layer))

        if not active_layers:
            return -1, self.name

        weights = np.asarray(layer_hazards, dtype=np.float64)
        chosen_pos = _pick_from_weights(
            np.arange(len(active_layers), dtype=np.int64), weights, rng
        )
        chosen_name, chosen_layer = active_layers[chosen_pos]
        infector, _ = chosen_layer.sample_infector(
            target_idx, population, state, infectious_weights, beta, t, rng
        )
        return infector, chosen_name


class AgeContactMatrixMixing(MixingModel):
    """
    Age-structured mixing driven by an ``(A, A)`` age-group contact matrix.

    The individual-based counterpart of the force of infection used by
    :class:`~epimodels.continuous.age_structured.AgeStructuredSEIR`:

    .. math::

        \\lambda_i = w \\cdot \\beta \\cdot s_i \\cdot
                     \\sum_j C_{a_i j} \\, \\frac{W_j}{N_j}

    where :math:`a_i` is the age-group index of individual :math:`i` (ages are
    binned with ``age_bounds``), :math:`W_j` the total infectious weight in
    group :math:`j` and :math:`N_j` its actual size in the population.

    Args:
        contact_matrix: ``(A, A)`` array of per-capita contact rates, where
            ``A = len(age_bounds)``. When ``None`` (default) a parametric
            POLYMOD-shaped matrix is generated with
            :func:`~epimodels.tools.contact_matrix.polymod_like_contact_matrix`
            using the population's actual age-group sizes, so it is reciprocal
            by construction for the demography being simulated.
        age_bounds: Strictly increasing lower age edges in years; the last
            group is open-ended (defaults to
            :data:`~epimodels.tools.contact_matrix.DEFAULT_AGE_BOUNDS`).
        age_attribute: Name of the ``population.attributes`` entry holding
            individual ages in years (default ``"age"``).
        weight: Layer weight multiplier.
        enforce_reciprocity: If ``True`` (default), a user-supplied matrix is
            reconciled with the actual age-group sizes via
            :func:`~epimodels.tools.contact_matrix.enforce_reciprocity` so that
            ``N_i C_ij == N_j C_ji`` holds exactly.
        name: Layer name for multi-layer compositions and event logs.
    """

    def __init__(
        self,
        contact_matrix: NDArray[np.floating] | None = None,
        age_bounds: Sequence[float] = DEFAULT_AGE_BOUNDS,
        age_attribute: str = "age",
        weight: float = 1.0,
        enforce_reciprocity: bool = True,
        name: str = "age_contacts",
    ) -> None:
        bounds = tuple(float(a) for a in age_bounds)
        if len(bounds) < 2:
            raise ValueError(f"age_bounds must define at least one group, got {bounds}")
        if any(b2 <= b1 for b1, b2 in zip(bounds, bounds[1:], strict=False)):
            raise ValueError(f"age_bounds must be strictly increasing, got {bounds}")
        if weight < 0:
            raise ValueError(f"weight must be non-negative, got {weight}")
        self.age_bounds: tuple[float, ...] = bounds
        self.n_ages: int = len(bounds)
        self.age_attribute = age_attribute
        self.weight = float(weight)
        self.enforce_reciprocity = enforce_reciprocity
        self.name = name

        self._user_matrix: NDArray[np.float64] | None = None
        if contact_matrix is not None:
            mat = np.asarray(contact_matrix, dtype=np.float64)
            if mat.shape != (self.n_ages, self.n_ages):
                raise ValueError(
                    f"contact_matrix must have shape ({self.n_ages}, {self.n_ages}) to "
                    f"match age_bounds, got {mat.shape}"
                )
            self._user_matrix = mat

        # Cache populated by prepare()
        self._cached_pop_id: int | None = None
        self._cached_n: int = 0
        self._matrix: NDArray[np.float64] | None = None
        self._group_idx: NDArray[np.int64] | None = None
        self._group_sizes: NDArray[np.float64] | None = None

    def _effective_weight(self, layer_multipliers: Mapping[str, float] | None) -> float:
        mult = 1.0 if layer_multipliers is None else float(layer_multipliers.get(self.name, 1.0))
        return self.weight * mult

    @property
    def is_prepared(self) -> bool:
        """Whether :meth:`prepare` has resolved ages and the contact matrix."""
        return self._matrix is not None and self._group_sizes is not None

    def prepare(self, population: Population) -> None:
        """
        Bin individual ages and resolve the contact matrix against the
        population's actual age-group sizes (cached per population).
        """
        pop_key = id(population)
        if self._cached_pop_id == pop_key and self._cached_n == population.n_individuals:
            return

        if self.age_attribute not in population.attributes:
            raise ValueError(
                f"AgeContactMatrixMixing requires a population attribute named "
                f"'{self.age_attribute}' with individual ages in years. Available "
                f"attributes: {sorted(population.attributes)}"
            )
        ages = np.asarray(population.attributes[self.age_attribute], dtype=np.float64)
        if ages.shape != (population.n_individuals,):
            raise ValueError(
                f"Attribute '{self.age_attribute}' has shape {ages.shape}, expected "
                f"({population.n_individuals},)"
            )
        if np.isnan(ages).any():
            raise ValueError(
                f"Attribute '{self.age_attribute}' contains NaN ages; every individual "
                "needs a known age for age-structured mixing"
            )

        # Bin ages: np.digitize with right=False sends ages equal to an interior
        # bound to the higher group; the last group is open-ended.
        group_idx = np.digitize(
            ages, np.asarray(self.age_bounds[1:], dtype=np.float64), right=False
        ).astype(np.int64)
        group_idx = np.clip(group_idx, 0, self.n_ages - 1)

        sizes = np.bincount(group_idx, minlength=self.n_ages).astype(np.float64)
        if self._user_matrix is None:
            # Parametric POLYMOD-shaped matrix; empty groups only shape the
            # affinity structure, so substitute 1 to keep the generator happy.
            matrix = polymod_like_contact_matrix(self.age_bounds, np.maximum(sizes, 1.0))
            matrix = np.asarray(matrix, dtype=np.float64)
        elif self.enforce_reciprocity:
            if np.any(sizes <= 0.0):
                empty = [i for i, s in enumerate(sizes) if s <= 0.0]
                raise ValueError(
                    f"Cannot enforce reciprocity: age groups {empty} are empty in this "
                    "population. Use coarser age_bounds (see "
                    "epimodels.tools.contact_matrix.aggregate_contact_matrix) or set "
                    "enforce_reciprocity=False."
                )
            matrix = np.asarray(_enforce_reciprocity(self._user_matrix, sizes), dtype=np.float64)
        else:
            matrix = self._user_matrix

        self._matrix = matrix
        self._group_idx = group_idx
        self._group_sizes = sizes
        self._cached_pop_id = pop_key
        self._cached_n = population.n_individuals

    def next_generation_matrix(
        self, group_sizes: NDArray[np.floating] | None = None
    ) -> NDArray[np.float64]:
        """
        Next-generation operator :math:`K_{ij} = N_i C_{ij} / N_j`.

        The basic reproduction number is ``rho(K) * beta / gamma`` where
        ``rho`` is the spectral radius. The operator is generally **not
        symmetric**; compute its spectral radius with
        :func:`numpy.linalg.eigvals`, never ``eigvalsh``.

        Args:
            group_sizes: Optional length-``A`` group sizes; defaults to the
                sizes cached by :meth:`prepare` (i.e. from the last run).

        Raises:
            ValueError: If no population has been prepared and no explicit
                sizes are given.
        """
        if group_sizes is not None:
            sizes = np.asarray(group_sizes, dtype=np.float64)
            if sizes.shape != (self.n_ages,):
                raise ValueError(
                    f"group_sizes must have shape ({self.n_ages},), got {sizes.shape}"
                )
            matrix = (
                self._matrix
                if self._matrix is not None
                else (
                    self._user_matrix
                    if self._user_matrix is not None
                    else None
                )
            )
            if matrix is None:
                raise ValueError(
                    "No contact matrix available: supply contact_matrix= or call "
                    "prepare(population) first"
                )
        else:
            if self._matrix is None or self._group_sizes is None:
                raise ValueError(
                    "No age-group sizes available: attach a population and run the "
                    "model (or call prepare) before computing the next-generation matrix"
                )
            sizes = self._group_sizes
            matrix = self._matrix

        occupied = sizes > 0.0
        ratio = np.zeros((self.n_ages, self.n_ages), dtype=np.float64)
        np.divide(
            sizes[:, None], sizes[None, :], out=ratio, where=occupied[None, :] & occupied[:, None]
        )
        return np.asarray(matrix * ratio, dtype=np.float64)

    def force_of_infection(
        self,
        population: Population,
        state: NDArray[np.int8],
        infectious_weights: NDArray[np.float64],
        beta: float | NDArray[np.float64],
        t: float,
        layer_multipliers: Mapping[str, float] | None = None,
    ) -> NDArray[np.float64]:
        n = population.n_individuals
        eff_w = self._effective_weight(layer_multipliers)
        if eff_w <= 0.0 or not np.any(infectious_weights > 0.0):
            return np.zeros(n, dtype=np.float64)

        self.prepare(population)
        assert self._matrix is not None
        assert self._group_idx is not None
        assert self._group_sizes is not None

        group_load = np.bincount(
            self._group_idx, weights=infectious_weights, minlength=self.n_ages
        ).astype(np.float64)
        pressure_per_group = np.divide(
            group_load,
            self._group_sizes,
            out=np.zeros(self.n_ages, dtype=np.float64),
            where=self._group_sizes > 0.0,
        )
        pressure = self._matrix @ pressure_per_group
        susc = population.susceptibility_array()
        return np.asarray(eff_w * beta * susc * pressure[self._group_idx], dtype=np.float64)

    def sample_infector(
        self,
        target_idx: int,
        population: Population,
        state: NDArray[np.int8],
        infectious_weights: NDArray[np.float64],
        beta: float | NDArray[np.float64],
        t: float,
        rng: np.random.Generator,
        layer_multipliers: Mapping[str, float] | None = None,
    ) -> tuple[int, str]:
        self.prepare(population)
        assert self._matrix is not None
        assert self._group_idx is not None

        group_load = np.bincount(
            self._group_idx, weights=infectious_weights, minlength=self.n_ages
        ).astype(np.float64)
        a_target = int(self._group_idx[target_idx])
        group_weights = self._matrix[a_target] * group_load
        src_group = _pick_from_weights(
            np.arange(self.n_ages, dtype=np.int64), group_weights, rng
        )
        if src_group < 0:
            return -1, self.name

        members = np.flatnonzero(
            (self._group_idx == src_group) & (infectious_weights > 0.0)
        )
        members = members[members != target_idx]
        if members.size == 0:
            return -1, self.name
        chosen = _pick_from_weights(
            members.astype(np.int64), infectious_weights[members], rng
        )
        return chosen, self.name
