"""
Individual-level population and geographic space representations for IBM simulations.

Provides a Structure-of-Arrays (SoA) :class:`Population` container, a lightweight
:class:`SpatialInfo` descriptor for planar and geographic coordinates/zones, and a
:class:`SyntheticPopulationProtocol` contract designed for seamless integration with
external synthetic-population generators over real geographic spaces.

Note:
    ``pandas`` and ``geopandas`` are optional dependencies. :meth:`Population.from_dataframe`
    and :meth:`Population.from_synthetic` duck-type ``DataFrame`` and ``GeoDataFrame``
    objects without requiring hard GIS imports.
"""

from __future__ import annotations

import copy as copy_module
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "Population",
    "SpatialInfo",
    "SyntheticPopulationProtocol",
    "haversine_distance_matrix",
    "pairwise_distances",
]

EARTH_RADIUS_KM = 6371.0088

_GEOGRAPHIC_CRS_TOKENS = (
    "4326",
    "4269",
    "4674",  # SIRGAS 2000 geographic
    "WGS84",
    "WGS 84",
    "CRS84",
    "GEOGCS",
    "GEOGCRS",
)


def _infer_coordinate_system(crs: Any) -> Literal["euclidean", "geographic"]:
    """Infer whether a CRS object or string represents geographic (lon/lat) coordinates."""
    if crs is None:
        return "euclidean"
    is_geo = getattr(crs, "is_geographic", None)
    if isinstance(is_geo, bool):
        return "geographic" if is_geo else "euclidean"
    crs_str = str(crs).upper()
    for token in _GEOGRAPHIC_CRS_TOKENS:
        if token in crs_str:
            return "geographic"
    return "euclidean"


def _is_missing_scalar(value: Any) -> bool:
    """Return True if a scalar represents a missing value without requiring pandas."""
    if value is None:
        return True
    if isinstance(value, (float, np.floating)):
        return bool(np.isnan(value))
    return type(value).__name__ in ("NAType", "NaTType")


def _encode_group_array(values: Any) -> tuple[NDArray[np.int64], tuple[Any, ...]]:
    """
    Encode arbitrary group identifiers to contiguous integers ``0..G-1``.

    Missing values (``None``, ``NaN``, ``pd.NA``) and negative integers are encoded
    as ``-1`` (indicating non-membership in that layer).

    Returns:
        ``(encoded_ids, labels)`` where ``labels[k]`` is the original identifier
        for encoded group ``k``.
    """
    arr = np.asarray(values)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.int64), ()

    if np.issubdtype(arr.dtype, np.integer):
        int_arr = arr.astype(np.int64, copy=False)
        valid_mask = int_arr >= 0
        if not valid_mask.any():
            return np.full(n, -1, dtype=np.int64), ()
        unique_vals, inv = np.unique(int_arr[valid_mask], return_inverse=True)
        encoded = np.full(n, -1, dtype=np.int64)
        encoded[valid_mask] = inv.astype(np.int64)
        return encoded, tuple(int(v) for v in unique_vals)

    if np.issubdtype(arr.dtype, np.floating):
        valid_mask = ~np.isnan(arr)
        if not valid_mask.any():
            return np.full(n, -1, dtype=np.int64), ()
        valid_vals = arr[valid_mask]
        # Treat negative floats as non-membership as well if all non-NaN are integer-like
        if np.all(valid_vals == np.floor(valid_vals)):
            valid_int = valid_vals.astype(np.int64)
            nonneg = valid_int >= 0
            full_valid = np.zeros(n, dtype=bool)
            full_valid[valid_mask] = nonneg
            if not full_valid.any():
                return np.full(n, -1, dtype=np.int64), ()
            unique_vals, inv = np.unique(valid_int[nonneg], return_inverse=True)
            encoded = np.full(n, -1, dtype=np.int64)
            encoded[full_valid] = inv.astype(np.int64)
            return encoded, tuple(int(v) for v in unique_vals)
        unique_vals, inv = np.unique(valid_vals, return_inverse=True)
        encoded = np.full(n, -1, dtype=np.int64)
        encoded[valid_mask] = inv.astype(np.int64)
        return encoded, tuple(float(v) for v in unique_vals)

    # String, categorical, or object arrays
    encoded = np.full(n, -1, dtype=np.int64)
    label_to_idx: dict[Any, int] = {}
    labels_list: list[Any] = []
    for i, val in enumerate(arr.tolist()):
        if _is_missing_scalar(val):
            continue
        idx = label_to_idx.get(val)
        if idx is None:
            idx = len(labels_list)
            label_to_idx[val] = idx
            labels_list.append(val)
        encoded[i] = idx
    return encoded, tuple(labels_list)


def haversine_distance_matrix(
    coords_a: NDArray[np.floating],
    coords_b: NDArray[np.floating] | None = None,
) -> NDArray[np.float64]:
    """
    Compute great-circle Haversine distances in kilometers.

    Coordinates follow the standard geospatial ``(lon, lat)`` order in degrees
    (column 0 = longitude / x, column 1 = latitude / y).

    Args:
        coords_a: Array of shape ``(M, 2)`` in degrees ``(lon, lat)``.
        coords_b: Optional array of shape ``(K, 2)``. Defaults to ``coords_a``.

    Returns:
        Distance matrix of shape ``(M, K)`` in kilometers.
    """
    a = np.asarray(coords_a, dtype=np.float64)
    b = a if coords_b is None else np.asarray(coords_b, dtype=np.float64)

    lon_a = np.radians(a[:, 0])[:, None]
    lat_a = np.radians(a[:, 1])[:, None]
    lon_b = np.radians(b[:, 0])[None, :]
    lat_b = np.radians(b[:, 1])[None, :]

    dlat = lat_b - lat_a
    dlon = lon_b - lon_a

    h = np.sin(dlat * 0.5) ** 2 + np.cos(lat_a) * np.cos(lat_b) * np.sin(dlon * 0.5) ** 2
    h = np.clip(h, 0.0, 1.0)
    return np.asarray(2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(h)), dtype=np.float64)


def pairwise_distances(
    coords_a: NDArray[np.floating],
    coords_b: NDArray[np.floating] | None = None,
    coordinate_system: Literal["euclidean", "geographic"] = "euclidean",
) -> NDArray[np.float64]:
    """
    Compute pairwise distances between coordinate arrays.

    Args:
        coords_a: Array of shape ``(M, 2)``.
        coords_b: Optional array of shape ``(K, 2)``. Defaults to ``coords_a``.
        coordinate_system: ``"euclidean"`` for planar distance or ``"geographic"``
            for great-circle Haversine distance in kilometers (expects ``(lon, lat)``).

    Returns:
        Distance matrix of shape ``(M, K)``.
    """
    if coordinate_system == "geographic":
        return haversine_distance_matrix(coords_a, coords_b)
    if coordinate_system == "euclidean":
        from scipy.spatial.distance import cdist

        a = np.asarray(coords_a, dtype=np.float64)
        b = a if coords_b is None else np.asarray(coords_b, dtype=np.float64)
        return np.asarray(cdist(a, b, metric="euclidean"), dtype=np.float64)
    raise ValueError(
        f"Unknown coordinate_system '{coordinate_system}'. Use 'euclidean' or 'geographic'."
    )


@dataclass
class SpatialInfo:
    """
    Geographic and spatial metadata associated with a :class:`Population`.

    Coordinates use ``(x, y)`` order for projected/planar spaces and ``(lon, lat)``
    in degrees for geographic CRS (matching GeoJSON, Shapely, and GeoPandas).

    Attributes:
        coordinates: Optional ``(N, 2)`` float64 array of individual positions.
        crs: Optional Coordinate Reference System string (e.g. ``"EPSG:4326"``).
        coordinate_system: ``"euclidean"`` (planar) or ``"geographic"`` (Haversine km).
        zone_ids: Optional ``(N,)`` integer-encoded zone indices (``-1`` = unassigned).
        zone_labels: Optional tuple mapping encoded zone index -> original zone label.
        zone_centroids: Optional ``(Z, 2)`` float64 array of zone representative points.
        zone_metadata: Optional mapping of per-zone arrays (e.g. area, name).
    """

    coordinates: NDArray[np.float64] | None = None
    crs: str | None = None
    coordinate_system: Literal["euclidean", "geographic"] = "euclidean"
    zone_ids: NDArray[np.int64] | None = None
    zone_labels: tuple[Any, ...] | None = None
    zone_centroids: NDArray[np.float64] | None = None
    zone_metadata: dict[str, NDArray[Any]] = field(default_factory=dict)

    @property
    def has_coordinates(self) -> bool:
        """Whether individual-level coordinates are available."""
        return self.coordinates is not None

    @property
    def has_zones(self) -> bool:
        """Whether discrete spatial zones are assigned to individuals."""
        return self.zone_ids is not None

    @property
    def n_zones(self) -> int:
        """Number of discrete spatial zones."""
        if self.zone_labels is not None:
            return len(self.zone_labels)
        if self.zone_centroids is not None:
            return int(self.zone_centroids.shape[0])
        if self.zone_ids is not None:
            valid = self.zone_ids[self.zone_ids >= 0]
            return int(valid.max()) + 1 if valid.size > 0 else 0
        return 0

    def get_zone_centroids(self) -> NDArray[np.float64]:
        """
        Return ``(Z, 2)`` zone centroids, computing them from individual coordinates
        if explicit ``zone_centroids`` were not provided.
        """
        if self.zone_centroids is not None:
            return self.zone_centroids
        if self.coordinates is None or self.zone_ids is None:
            raise ValueError(
                "Cannot determine zone centroids without either explicit zone_centroids "
                "or both coordinates and zone_ids."
            )
        n_z = self.n_zones
        valid = self.zone_ids >= 0
        z_valid = self.zone_ids[valid]
        counts = np.bincount(z_valid, minlength=n_z).astype(np.float64)
        safe_counts = np.where(counts > 0, counts, 1.0)
        cx = np.bincount(z_valid, weights=self.coordinates[valid, 0], minlength=n_z) / safe_counts
        cy = np.bincount(z_valid, weights=self.coordinates[valid, 1], minlength=n_z) / safe_counts
        return np.column_stack([cx, cy])


@runtime_checkable
class SyntheticPopulationProtocol(Protocol):
    """
    Structural protocol for external synthetic-population generators.

    Any object exposing ``to_dataframe()`` (returning a ``pandas.DataFrame`` or
    ``geopandas.GeoDataFrame``) and ``n_individuals`` can be passed directly to
    :meth:`Population.from_synthetic` or as the ``population`` argument of any
    :class:`~epimodels.ibm.base.IBMModel`.
    """

    @property
    def n_individuals(self) -> int: ...

    def to_dataframe(self) -> Any: ...


def _extract_column_array(df: Any, col: str) -> NDArray[Any]:
    """Extract a 1D numpy array from a DataFrame-like column."""
    series = df[col]
    if hasattr(series, "to_numpy"):
        return np.asarray(series.to_numpy())
    return np.asarray(series)


def _extract_geometry_coords(
    df: Any, geometry_col: str
) -> tuple[NDArray[np.float64] | None, str | None]:
    """
    Duck-type extract ``(x, y)`` coordinates and CRS from a GeoDataFrame geometry column.

    Returns ``(None, None)`` if no usable point geometry column is found.
    """
    cols = list(df.columns)
    if geometry_col not in cols:
        return None, None

    geom = df[geometry_col]
    # GeoSeries exposes .x and .y properties for Point geometries
    if hasattr(geom, "x") and hasattr(geom, "y"):
        try:
            x = np.asarray(geom.x, dtype=np.float64)
            y = np.asarray(geom.y, dtype=np.float64)
            crs_obj = getattr(df, "crs", None) or getattr(geom, "crs", None)
            crs_str = str(crs_obj) if crs_obj is not None else None
            return np.column_stack([x, y]), crs_str
        except Exception:
            # Non-point geometries (e.g. Polygons): try centroid fallback
            if hasattr(geom, "centroid"):
                cent = geom.centroid
                x = np.asarray(cent.x, dtype=np.float64)
                y = np.asarray(cent.y, dtype=np.float64)
                crs_obj = getattr(df, "crs", None) or getattr(geom, "crs", None)
                crs_str = str(crs_obj) if crs_obj is not None else None
                return np.column_stack([x, y]), crs_str
            raise

    # Sequence of shapely-like Point objects (each with .x and .y)
    values = list(geom)
    if values and hasattr(values[0], "x") and hasattr(values[0], "y"):
        coords = np.array([[float(p.x), float(p.y)] for p in values], dtype=np.float64)
        crs_obj = getattr(df, "crs", None)
        crs_str = str(crs_obj) if crs_obj is not None else None
        return coords, crs_str

    return None, None


class Population:
    """
    Structure-of-Arrays (SoA) representation of an individual-based population.

    Stores individual attributes, place/group memberships (households, schools,
    workplaces, census zones), and geographic coordinates/metadata in contiguous
    NumPy arrays so simulation engines operate in vectorized $O(N)$ time.

    Args:
        n_individuals: Number of individuals $N$.
        ids: Optional ``(N,)`` array of individual identifiers (defaults to ``0..N-1``).
        attributes: Mapping of attribute name -> 1D array of length $N$.
        groups: Mapping of layer name -> 1D integer-encoded group array of length $N$
            (negative entries mean non-membership).
        group_labels: Optional mapping of layer name -> tuple of original group IDs.
        spatial: Optional :class:`SpatialInfo` describing coordinates and zones.
        metadata: Optional free-form provenance metadata dict.
    """

    def __init__(
        self,
        n_individuals: int,
        *,
        ids: NDArray[Any] | None = None,
        attributes: dict[str, NDArray[Any]] | None = None,
        groups: dict[str, NDArray[np.int64]] | None = None,
        group_labels: dict[str, tuple[Any, ...]] | None = None,
        spatial: SpatialInfo | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if n_individuals < 1:
            raise ValueError(f"n_individuals must be >= 1, got {n_individuals}")

        self.n_individuals: int = int(n_individuals)
        if ids is None:
            self.ids: NDArray[Any] = np.arange(self.n_individuals, dtype=np.int64)
        else:
            ids_arr = np.asarray(ids)
            if ids_arr.shape != (self.n_individuals,):
                raise ValueError(
                    f"ids must have shape ({self.n_individuals},), got {ids_arr.shape}"
                )
            self.ids = ids_arr

        self.attributes: dict[str, NDArray[Any]] = {}
        for name, arr in (attributes or {}).items():
            a = np.asarray(arr)
            if a.shape[0] != self.n_individuals:
                raise ValueError(
                    f"Attribute '{name}' has length {a.shape[0]}, expected {self.n_individuals}"
                )
            self.attributes[name] = a

        self.groups: dict[str, NDArray[np.int64]] = {}
        self.group_labels: dict[str, tuple[Any, ...]] = dict(group_labels or {})
        for name, raw in (groups or {}).items():
            arr_g = np.asarray(raw)
            if arr_g.shape != (self.n_individuals,):
                raise ValueError(
                    f"Group '{name}' has shape {arr_g.shape}, expected ({self.n_individuals},)"
                )
            if name in self.group_labels and np.issubdtype(arr_g.dtype, np.integer):
                self.groups[name] = arr_g.astype(np.int64, copy=False)
            else:
                encoded, labels = _encode_group_array(arr_g)
                self.groups[name] = encoded
                self.group_labels[name] = labels

        self.spatial: SpatialInfo = spatial if spatial is not None else SpatialInfo()
        self._validate_spatial()
        self.metadata: dict[str, Any] = dict(metadata or {})

    def _validate_spatial(self) -> None:
        sp = self.spatial
        if sp.coordinates is not None:
            coords = np.asarray(sp.coordinates, dtype=np.float64)
            if coords.shape != (self.n_individuals, 2):
                raise ValueError(
                    f"spatial.coordinates must have shape ({self.n_individuals}, 2), "
                    f"got {coords.shape}"
                )
            sp.coordinates = coords
        if sp.zone_ids is not None:
            z = np.asarray(sp.zone_ids)
            if z.shape != (self.n_individuals,):
                raise ValueError(
                    f"spatial.zone_ids must have shape ({self.n_individuals},), got {z.shape}"
                )
            if sp.zone_labels is None or not np.issubdtype(z.dtype, np.integer):
                encoded, labels = _encode_group_array(z)
                sp.zone_ids = encoded
                sp.zone_labels = labels
            else:
                sp.zone_ids = z.astype(np.int64, copy=False)

    def __len__(self) -> int:
        return self.n_individuals

    def __repr__(self) -> str:
        parts = [f"n={self.n_individuals}"]
        if self.attributes:
            parts.append(f"attributes={list(self.attributes)}")
        if self.groups:
            parts.append(f"groups={list(self.groups)}")
        if self.spatial.has_coordinates:
            parts.append(f"coords={self.spatial.coordinate_system}")
        if self.spatial.has_zones:
            parts.append(f"zones={self.spatial.n_zones}")
        return f"Population({', '.join(parts)})"

    # -- factories ----------------------------------------------------------

    @classmethod
    def uniform(
        cls,
        n_individuals: int,
        *,
        coordinates: NDArray[np.floating] | None = None,
        crs: str | None = None,
        coordinate_system: Literal["euclidean", "geographic"] | None = None,
        zone_ids: Any | None = None,
        **attributes: Any,
    ) -> Population:
        """
        Create a homogeneous population of size ``n_individuals``.

        Scalar keyword arguments in ``attributes`` are broadcast to length ``N``;
        1D array arguments are stored directly.
        """
        attr_arrays: dict[str, NDArray[Any]] = {}
        for key, val in attributes.items():
            if np.ndim(val) == 0:
                attr_arrays[key] = np.full(n_individuals, val)
            else:
                attr_arrays[key] = np.asarray(val)

        coord_sys = (
            coordinate_system
            if coordinate_system is not None
            else _infer_coordinate_system(crs)
        )
        spatial = SpatialInfo(
            coordinates=np.asarray(coordinates, dtype=np.float64)
            if coordinates is not None
            else None,
            crs=crs,
            coordinate_system=coord_sys,
            zone_ids=zone_ids,
        )
        return cls(n_individuals, attributes=attr_arrays, spatial=spatial)

    @classmethod
    def from_arrays(
        cls,
        n_individuals: int | None = None,
        *,
        ids: NDArray[Any] | None = None,
        attributes: Mapping[str, Any] | None = None,
        groups: Mapping[str, Any] | None = None,
        coordinates: NDArray[np.floating] | None = None,
        zone_ids: Any | None = None,
        zone_centroids: NDArray[np.floating] | None = None,
        crs: str | None = None,
        coordinate_system: Literal["euclidean", "geographic"] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Population:
        """Construct a :class:`Population` from NumPy arrays or sequences."""
        inferred_n = n_individuals
        if inferred_n is None:
            if ids is not None:
                inferred_n = len(ids)
            elif coordinates is not None:
                inferred_n = len(coordinates)
            elif zone_ids is not None:
                inferred_n = len(zone_ids)
            elif attributes:
                first_val = next(iter(attributes.values()))
                inferred_n = len(first_val)
            elif groups:
                first_grp = next(iter(groups.values()))
                inferred_n = len(first_grp)
            else:
                raise ValueError(
                    "Cannot infer n_individuals; pass n_individuals or at least one array."
                )

        attr_dict = {k: np.asarray(v) for k, v in (attributes or {}).items()}
        group_dict: dict[str, NDArray[np.int64]] = {}
        group_labels: dict[str, tuple[Any, ...]] = {}
        for gname, gvals in (groups or {}).items():
            encoded, labels = _encode_group_array(gvals)
            group_dict[gname] = encoded
            group_labels[gname] = labels

        coord_sys = (
            coordinate_system
            if coordinate_system is not None
            else _infer_coordinate_system(crs)
        )
        spatial = SpatialInfo(
            coordinates=np.asarray(coordinates, dtype=np.float64)
            if coordinates is not None
            else None,
            crs=str(crs) if crs is not None else None,
            coordinate_system=coord_sys,
            zone_ids=zone_ids,
            zone_centroids=np.asarray(zone_centroids, dtype=np.float64)
            if zone_centroids is not None
            else None,
        )
        return cls(
            inferred_n,
            ids=ids,
            attributes=attr_dict,
            groups=group_dict,
            group_labels=group_labels,
            spatial=spatial,
            metadata=metadata,
        )

    @classmethod
    def from_dataframe(
        cls,
        df: Any,
        *,
        x_col: str | None = None,
        y_col: str | None = None,
        geometry_col: str = "geometry",
        zone_col: str | None = None,
        group_cols: Sequence[str] | Mapping[str, str] | None = None,
        id_col: str | None = None,
        crs: Any | None = None,
        coordinate_system: Literal["euclidean", "geographic"] | None = None,
        zone_centroids: NDArray[np.floating] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Population:
        """
        Construct a :class:`Population` from a ``pandas.DataFrame`` or
        ``geopandas.GeoDataFrame`` (duck-typed without hard GIS imports).

        Coordinate extraction precedence:
            1. Explicit ``x_col`` and ``y_col``.
            2. Point ``geometry_col`` (default ``"geometry"`` on GeoDataFrames),
               also reading ``df.crs`` when present.
            3. Automatic fallback to ``("lon", "lat")``, ``("longitude", "latitude")``,
               or ``("x", "y")`` if those column pairs exist.

        Args:
            df: DataFrame or GeoDataFrame with one row per individual.
            x_col: Explicit column for x / longitude coordinate.
            y_col: Explicit column for y / latitude coordinate.
            geometry_col: Geometry column name for GeoDataFrames.
            zone_col: Column naming each individual's geographic zone (e.g. census tract).
            group_cols: Column names for mixing layers (list of column names, or
                mapping ``{layer_name: column_name}``, e.g.
                ``{"household": "hh_id", "school": "school_id"}``).
            id_col: Optional column of unique individual IDs.
            crs: Optional CRS override (defaults to ``df.crs`` if present).
            coordinate_system: ``"euclidean"`` or ``"geographic"`` (auto-inferred
                from CRS or lon/lat column names when omitted).
            zone_centroids: Optional ``(Z, 2)`` array of zone centroids.
            metadata: Optional metadata dict.
        """
        if not (hasattr(df, "columns") and hasattr(df, "__getitem__")):
            raise TypeError(
                f"Expected a DataFrame or GeoDataFrame with .columns, got {type(df).__name__}"
            )

        columns = list(df.columns)
        n = len(df)
        if n == 0:
            raise ValueError("Cannot construct Population from an empty DataFrame")

        consumed_cols: set[str] = set()
        coords: NDArray[np.float64] | None = None
        detected_crs: Any = crs if crs is not None else getattr(df, "crs", None)
        detected_coord_sys = coordinate_system

        if (x_col is None) != (y_col is None):
            raise ValueError("Both x_col and y_col must be provided together.")

        if x_col is not None and y_col is not None:
            x = np.asarray(_extract_column_array(df, x_col), dtype=np.float64)
            y = np.asarray(_extract_column_array(df, y_col), dtype=np.float64)
            coords = np.column_stack([x, y])
            consumed_cols.update({x_col, y_col})
            if detected_coord_sys is None and x_col.lower() in ("lon", "longitude"):
                detected_coord_sys = "geographic"
        else:
            coords, geom_crs = _extract_geometry_coords(df, geometry_col)
            if coords is not None:
                consumed_cols.add(geometry_col)
                if detected_crs is None and geom_crs is not None:
                    detected_crs = geom_crs
            else:
                coord_pairs: tuple[
                    tuple[str, str, Literal["euclidean", "geographic"]], ...
                ] = (
                    ("lon", "lat", "geographic"),
                    ("longitude", "latitude", "geographic"),
                    ("x", "y", "euclidean"),
                )
                for cx, cy, csys in coord_pairs:
                    if cx in columns and cy in columns:
                        x = np.asarray(_extract_column_array(df, cx), dtype=np.float64)
                        y = np.asarray(_extract_column_array(df, cy), dtype=np.float64)
                        coords = np.column_stack([x, y])
                        consumed_cols.update({cx, cy})
                        if detected_coord_sys is None:
                            detected_coord_sys = csys
                        break

        if detected_coord_sys is None:
            detected_coord_sys = _infer_coordinate_system(detected_crs)

        ids: NDArray[Any] | None = None
        if id_col is not None:
            if id_col not in columns:
                raise KeyError(f"id_col '{id_col}' not found in DataFrame columns")
            ids = _extract_column_array(df, id_col)
            consumed_cols.add(id_col)

        zone_ids: Any | None = None
        if zone_col is not None:
            if zone_col not in columns:
                raise KeyError(f"zone_col '{zone_col}' not found in DataFrame columns")
            zone_ids = _extract_column_array(df, zone_col)
            consumed_cols.add(zone_col)

        groups: dict[str, Any] = {}
        if group_cols is not None:
            if isinstance(group_cols, Mapping):
                col_map = dict(group_cols)
            else:
                col_map = {col: col for col in group_cols}
            for layer_name, col_name in col_map.items():
                if col_name not in columns:
                    raise KeyError(
                        f"Group column '{col_name}' not found in DataFrame columns"
                    )
                groups[layer_name] = _extract_column_array(df, col_name)
                consumed_cols.add(col_name)

        attributes: dict[str, NDArray[Any]] = {}
        for col in columns:
            if col in consumed_cols or col == geometry_col:
                continue
            attributes[str(col)] = _extract_column_array(df, col)

        return cls.from_arrays(
            n,
            ids=ids,
            attributes=attributes,
            groups=groups,
            coordinates=coords,
            zone_ids=zone_ids,
            zone_centroids=zone_centroids,
            crs=str(detected_crs) if detected_crs is not None else None,
            coordinate_system=detected_coord_sys,
            metadata=metadata,
        )

    @classmethod
    def from_synthetic(cls, source: Any, **kwargs: Any) -> Population:
        """
        Build a :class:`Population` from any supported synthetic-population object.

        Accepts:
            - An existing :class:`Population` instance
            - An object exposing ``to_geodataframe()`` or ``to_dataframe()``
              (satisfying :class:`SyntheticPopulationProtocol`)
            - A ``geopandas.GeoDataFrame`` or ``pandas.DataFrame``
            - An array-backed object with ``n_individuals`` and ``attributes``
            - A mapping of ``{column_name: 1D_array}``
        """
        if isinstance(source, Population):
            return source

        extra_meta: dict[str, Any] = dict(kwargs.pop("metadata", None) or {})
        if hasattr(source, "metadata") and isinstance(source.metadata, Mapping):
            merged = dict(source.metadata)
            merged.update(extra_meta)
            extra_meta = merged

        # Auto-pick optional defaults advertised by synthetic population objects
        for hint_attr, kw_name in (
            ("group_columns", "group_cols"),
            ("zone_column", "zone_col"),
            ("id_column", "id_col"),
            ("crs", "crs"),
            ("zone_centroids", "zone_centroids"),
        ):
            if kw_name not in kwargs and hasattr(source, hint_attr):
                val = getattr(source, hint_attr)
                if val is not None:
                    kwargs[kw_name] = val

        if hasattr(source, "to_geodataframe") and callable(source.to_geodataframe):
            gdf = source.to_geodataframe()
            return cls.from_dataframe(gdf, metadata=extra_meta or None, **kwargs)

        if hasattr(source, "to_dataframe") and callable(source.to_dataframe):
            df = source.to_dataframe()
            return cls.from_dataframe(df, metadata=extra_meta or None, **kwargs)

        if hasattr(source, "columns") and hasattr(source, "__getitem__"):
            return cls.from_dataframe(source, metadata=extra_meta or None, **kwargs)

        if hasattr(source, "n_individuals") and hasattr(source, "attributes"):
            return cls.from_arrays(
                int(source.n_individuals),
                ids=getattr(source, "ids", None),
                attributes=source.attributes,
                groups=getattr(source, "groups", None),
                coordinates=getattr(source, "coordinates", None),
                zone_ids=getattr(source, "zone_ids", None),
                zone_centroids=kwargs.get("zone_centroids"),
                crs=kwargs.get("crs"),
                coordinate_system=kwargs.get("coordinate_system"),
                metadata=extra_meta or None,
            )

        if isinstance(source, Mapping):
            return cls.from_arrays(
                attributes=source,
                metadata=extra_meta or None,
                **kwargs,
            )

        raise TypeError(
            f"Unsupported synthetic population source of type {type(source).__name__}. "
            "Expected a Population, DataFrame, GeoDataFrame, dict of arrays, or "
            "SyntheticPopulationProtocol object."
        )

    # -- synthpop_br adapter ------------------------------------------------

    @classmethod
    def from_synthpop(
        cls,
        source: Any | None = None,
        *,
        individuos: Any | None = None,
        domicilios: Any | None = None,
        keep_attributes: Sequence[str] | None = (
            "sexo",
            "cor",
            "alfabetizacao",
            "tipo_domicilio",
            "faixa_etaria",
        ),
        age_attribute: str = "age",
        household_group: str = "household",
        metadata: dict[str, Any] | None = None,
    ) -> Population:
        """
        Build a :class:`Population` from the output of
        `synthpop_br <https://github.com/Mosqlimate-project/synthetic-pop>`_
        (Mosqlimate synthetic populations over IBGE Census 2022 data).

        The expected schema follows the ``synthpop_br`` output tables:

        - ``individuos``: ``DataFrame`` with ``individuo`` (person id),
          ``cod_setor`` (census tract code), ``sexo`` (``"M"``/``"F"``),
          ``idade`` (age in years), ``id_domicilio`` (dwelling id), plus
          optional ``cor``/``alfabetizacao``/``tipo_domicilio``/``faixa_etaria``.
        - ``domicilios``: ``GeoDataFrame`` of dwellings keyed by ``domicilio``
          with EPSG:4326 point geometry (column ``localizacao``).

        Mapping performed:
            ``idade`` -> ``attributes[age_attribute]`` (default ``"age"``),
            ``sexo`` -> ``attributes["sex"]``, ``id_domicilio`` ->
            ``groups[household_group]``, ``cod_setor`` -> spatial zones, and
            dwelling point coordinates -> ``spatial.coordinates`` joined by
            ``id_domicilio`` (geographic CRS). Attributes listed in
            ``keep_attributes`` are preserved verbatim.

        Args:
            source: A ``SyntheticPopulation`` object (exposing ``.individuos``
                and ``.domicilios``), or a path to a saved population
                (``.gpkg``; read lazily with geopandas). Optional when
                ``individuos``/``domicilios`` are passed explicitly.
            individuos: Individuals ``DataFrame`` (overrides ``source``).
            domicilios: Dwellings ``GeoDataFrame`` (overrides ``source``).
                When omitted (or geometry unavailable) a non-spatial population
                is built.
            keep_attributes: Individual columns to keep as attributes (use
                ``None`` to keep none; ``idade``/``sexo`` are always mapped).
            age_attribute: Name for the age attribute (default ``"age"``).
            household_group: Name for the dwelling-membership group layer
                (default ``"household"``).
            metadata: Extra metadata merged into the population.

        Returns:
            A :class:`Population` with one individual per ``individuos`` row.
        """
        ind_df, dom_df, extra_meta = cls._resolve_synthpop_tables(source, individuos, domicilios)

        merged_meta: dict[str, Any] = dict(extra_meta or {})
        if metadata:
            merged_meta.update(metadata)

        columns = list(ind_df.columns)
        for required in ("idade", "id_domicilio"):
            if required not in columns:
                raise ValueError(
                    f"individuos table is missing required column '{required}'. "
                    f"Available columns: {columns}"
                )

        n = len(ind_df)
        if n == 0:
            raise ValueError("individuos table is empty")

        ids = (
            _extract_column_array(ind_df, "individuo")
            if "individuo" in columns
            else None
        )

        attributes: dict[str, NDArray[Any]] = {
            age_attribute: _extract_column_array(ind_df, "idade")
        }
        if "sexo" in columns:
            attributes["sex"] = _extract_column_array(ind_df, "sexo")
        for col in keep_attributes or ():
            if col in columns and col not in ("idade", "sexo"):
                attributes[col] = _extract_column_array(ind_df, col)

        groups = {household_group: _extract_column_array(ind_df, "id_domicilio")}

        zone_ids: Any | None = None
        if "cod_setor" in columns:
            zone_ids = _extract_column_array(ind_df, "cod_setor")

        coords: NDArray[np.float64] | None = None
        crs: str | None = None
        if dom_df is not None:
            coords, crs = cls._join_synthpop_coordinates(ind_df, dom_df)

        return cls.from_arrays(
            n,
            ids=ids,
            attributes=attributes,
            groups=groups,
            coordinates=coords,
            zone_ids=zone_ids,
            crs=crs,
            metadata=merged_meta or None,
        )

    @staticmethod
    def _resolve_synthpop_tables(
        source: Any,
        individuos: Any | None,
        domicilios: Any | None,
    ) -> tuple[Any, Any | None, dict[str, Any] | None]:
        """Resolve the individuos/domicilios tables from ``source`` or explicit args."""
        if individuos is not None:
            extra_meta = None
            if source is not None and hasattr(source, "metadata") and isinstance(
                source.metadata, Mapping
            ):
                extra_meta = dict(source.metadata)
            return individuos, domicilios, extra_meta

        if source is None:
            raise ValueError(
                "Provide either a synthpop_br SyntheticPopulation (or path) as "
                "'source', or explicit 'individuos'/'domicilios' tables"
            )

        if isinstance(source, (str, Path)):
            return Population._read_synthpop_file(source)

        ind = getattr(source, "individuos", None)
        dom = getattr(source, "domicilios", None)
        if ind is None:
            raise TypeError(
                f"source of type {type(source).__name__} has no 'individuos' attribute; "
                "expected a synthpop_br SyntheticPopulation, a file path, or explicit "
                "individuos/domicilios tables"
            )
        extra_meta = None
        src_meta = getattr(source, "metadata", None)
        if isinstance(src_meta, Mapping):
            extra_meta = dict(src_meta)
        return ind, dom, extra_meta

    @staticmethod
    def _read_synthpop_file(path: str | Path) -> tuple[Any, Any | None, dict[str, Any] | None]:
        """Read a saved synthpop_br population (currently GeoPackage ``.gpkg``)."""
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix != ".gpkg":
            raise ValueError(
                f"Only .gpkg paths are auto-loaded; for '{suffix}' files pass the "
                "individuos/domicilios tables explicitly (see "
                "synthpop_br.SyntheticPopulation.save_population)"
            )
        if not path.exists():
            raise FileNotFoundError(f"Synthetic population file not found: {path}")
        try:
            import geopandas as gpd  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "geopandas is required to read synthpop_br GeoPackage files. "
                "Install with: pip install geopandas"
            ) from exc
        individuos = gpd.read_file(path, layer="individuos")
        domicilios = gpd.read_file(path, layer="domicilios")
        return individuos, domicilios, {"source_file": str(path)}

    @staticmethod
    def _join_synthpop_coordinates(
        individuos: Any, domicilios: Any
    ) -> tuple[NDArray[np.float64] | None, str | None]:
        """Map dwelling point coordinates onto individuals via ``id_domicilio``."""
        dom_columns = list(domicilios.columns)
        if "domicilio" not in dom_columns:
            return None, None

        geometry_col = None
        for candidate in ("localizacao", "geometry"):
            if candidate in dom_columns:
                geometry_col = candidate
                break
        if geometry_col is None:
            return None, None
        coords_dom, crs_obj = _extract_geometry_coords(domicilios, geometry_col)
        if coords_dom is None:
            return None, None

        dwelling_ids = np.asarray(_extract_column_array(domicilios, "domicilio"))
        person_ids = np.asarray(_extract_column_array(individuos, "id_domicilio"))

        # Map dwelling id -> row index (values are ints per the synthpop_br schema)
        order = np.argsort(dwelling_ids, kind="stable")
        sorted_ids = dwelling_ids[order]
        pos = np.searchsorted(sorted_ids, person_ids)
        pos_clipped = np.clip(pos, 0, sorted_ids.size - 1)
        matched = sorted_ids[pos_clipped] == person_ids

        coords = np.full((len(person_ids), 2), np.nan, dtype=np.float64)
        if matched.any():
            coords[matched] = coords_dom[order[pos_clipped[matched]]]
        if not matched.all():
            import warnings

            warnings.warn(
                f"{int((~matched).sum())} individuals have no matching dwelling in "
                "domicilios (id_domicilio not found); their coordinates are missing "
                "and spatial mixing layers will not be built. Falling back to a "
                "non-spatial population.",
                UserWarning,
                stacklevel=2,
            )
            return None, None

        crs_str = str(crs_obj) if crs_obj is not None else None
        if crs_str is None:
            crs_str = str(getattr(domicilios, "crs", None) or "EPSG:4326")
        return coords, crs_str

    # -- attribute & group helpers -----------------------------------------

    def get_group(self, group_name: str) -> NDArray[np.int64]:
        """
        Return the integer-encoded group array for ``group_name``.

        Falls back to ``spatial.zone_ids`` when ``group_name == "zone"`` and
        no explicit ``"zone"`` entry is in :attr:`groups`.
        """
        if group_name in self.groups:
            return self.groups[group_name]
        if group_name == "zone" and self.spatial.zone_ids is not None:
            return self.spatial.zone_ids
        raise KeyError(
            f"Unknown group layer '{group_name}'. Available groups: {sorted(self.groups)}"
            + (" (plus 'zone')" if self.spatial.zone_ids is not None else "")
        )

    def susceptibility_array(self) -> NDArray[np.float64]:
        """Per-individual susceptibility multipliers (defaults to all ones)."""
        if "susceptibility" in self.attributes:
            return np.asarray(self.attributes["susceptibility"], dtype=np.float64)
        return np.ones(self.n_individuals, dtype=np.float64)

    def infectivity_array(self) -> NDArray[np.float64]:
        """Per-individual baseline infectivity multipliers (defaults to all ones)."""
        if "infectivity" in self.attributes:
            return np.asarray(self.attributes["infectivity"], dtype=np.float64)
        return np.ones(self.n_individuals, dtype=np.float64)

    def subset(
        self, selector: NDArray[np.bool_] | NDArray[np.integer] | Sequence[int]
    ) -> Population:
        """Return a new :class:`Population` containing only the selected individuals."""
        idx = np.asarray(selector)
        if idx.dtype == np.bool_:
            if idx.shape != (self.n_individuals,):
                raise ValueError(
                    f"Boolean mask must have shape ({self.n_individuals},), got {idx.shape}"
                )
            indices = np.flatnonzero(idx)
        else:
            indices = idx.astype(np.int64)

        if indices.size == 0:
            raise ValueError("Subset selection is empty")

        sub_attrs = {k: v[indices].copy() for k, v in self.attributes.items()}
        sub_groups: dict[str, NDArray[np.int64]] = {}
        sub_group_labels: dict[str, tuple[Any, ...]] = {}
        for gname, garr in self.groups.items():
            raw_labels = self.group_labels.get(gname)
            sliced = garr[indices]
            if raw_labels is not None:
                restored = [raw_labels[int(g)] if g >= 0 else None for g in sliced]
                enc, labs = _encode_group_array(restored)
                sub_groups[gname] = enc
                sub_group_labels[gname] = labs
            else:
                enc, labs = _encode_group_array(sliced)
                sub_groups[gname] = enc
                sub_group_labels[gname] = labs

        sub_coords = (
            self.spatial.coordinates[indices].copy()
            if self.spatial.coordinates is not None
            else None
        )
        sub_zones: Any | None = None
        if self.spatial.zone_ids is not None:
            z_sliced = self.spatial.zone_ids[indices]
            if self.spatial.zone_labels is not None:
                sub_zones = [
                    self.spatial.zone_labels[int(z)] if z >= 0 else None for z in z_sliced
                ]
            else:
                sub_zones = z_sliced.copy()

        spatial = SpatialInfo(
            coordinates=sub_coords,
            crs=self.spatial.crs,
            coordinate_system=self.spatial.coordinate_system,
            zone_ids=sub_zones,
        )
        return Population(
            int(indices.size),
            ids=self.ids[indices].copy(),
            attributes=sub_attrs,
            groups=sub_groups,
            group_labels=sub_group_labels,
            spatial=spatial,
            metadata=copy_module.deepcopy(self.metadata),
        )

    def copy(self) -> Population:
        """Return a deep copy of this population."""
        return copy_module.deepcopy(self)

    # -- export -------------------------------------------------------------

    def to_dataframe(
        self,
        states: NDArray[np.integer] | None = None,
        state_names: Sequence[str] | None = None,
    ) -> Any:
        """
        Export the population (optionally joined with simulated individual states)
        as a ``pandas.DataFrame``.

        Raises:
            ImportError: If ``pandas`` is not installed.
        """
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "pandas is required for Population.to_dataframe(). "
                "Install with: pip install epimodels[dataframe]"
            ) from exc

        data: dict[str, Any] = {"id": self.ids}
        for name, arr in self.attributes.items():
            data[name] = arr
        for gname, garr in self.groups.items():
            labels = self.group_labels.get(gname)
            if labels is not None:
                data[gname] = [labels[int(g)] if g >= 0 else None for g in garr]
            else:
                data[gname] = garr
        if self.spatial.zone_ids is not None:
            zlabels = self.spatial.zone_labels
            if zlabels is not None:
                data["zone"] = [
                    zlabels[int(z)] if z >= 0 else None for z in self.spatial.zone_ids
                ]
            else:
                data["zone"] = self.spatial.zone_ids
        if self.spatial.coordinates is not None:
            if self.spatial.coordinate_system == "geographic":
                data["lon"] = self.spatial.coordinates[:, 0]
                data["lat"] = self.spatial.coordinates[:, 1]
            else:
                data["x"] = self.spatial.coordinates[:, 0]
                data["y"] = self.spatial.coordinates[:, 1]
        if states is not None:
            st = np.asarray(states)
            if st.shape != (self.n_individuals,):
                raise ValueError(
                    f"states must have shape ({self.n_individuals},), got {st.shape}"
                )
            if state_names is not None:
                data["state"] = [state_names[int(s)] for s in st]
            else:
                data["state"] = st

        return pd.DataFrame(data)

    def to_geodataframe(
        self,
        states: NDArray[np.integer] | None = None,
        state_names: Sequence[str] | None = None,
    ) -> Any:
        """
        Export the population as a ``geopandas.GeoDataFrame`` with Point geometries.

        Raises:
            ImportError: If ``geopandas`` is not installed.
            ValueError: If this population has no coordinates.
        """
        if self.spatial.coordinates is None:
            raise ValueError("Population has no spatial coordinates to build a GeoDataFrame.")
        try:
            import geopandas as gpd  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "geopandas is required for Population.to_geodataframe(). "
                "Install with: pip install geopandas"
            ) from exc

        df = self.to_dataframe(states=states, state_names=state_names)
        geom = gpd.points_from_xy(
            self.spatial.coordinates[:, 0], self.spatial.coordinates[:, 1]
        )
        return gpd.GeoDataFrame(df, geometry=geom, crs=self.spatial.crs)
