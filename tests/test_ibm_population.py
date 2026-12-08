"""Tests for epimodels.ibm.population (Population, SpatialInfo, GeoDataFrame/protocol adapters)."""

from dataclasses import dataclass

import numpy as np
import pytest

from epimodels.ibm.population import (
    Population,
    SpatialInfo,
    SyntheticPopulationProtocol,
    haversine_distance_matrix,
    pairwise_distances,
)


@dataclass
class _MockPoint:
    x: float
    y: float


class _MockGeoSeries:
    """Minimal GeoSeries duck-type exposing .x, .y, and .crs without geopandas."""

    def __init__(self, xs: list[float], ys: list[float], crs: str | None = None) -> None:
        self.x = np.asarray(xs, dtype=float)
        self.y = np.asarray(ys, dtype=float)
        self.crs = crs

    def __len__(self) -> int:
        return len(self.x)


class _MockGeoDataFrame:
    """Minimal GeoDataFrame duck-type without requiring geopandas."""

    def __init__(self, data: dict, crs: str = "EPSG:4326") -> None:
        self._data = data
        self.columns = list(data.keys())
        self.crs = crs

    def __len__(self) -> int:
        first = next(iter(self._data.values()))
        return len(first)

    def __getitem__(self, key: str):
        return self._data[key]


class _MockSyntheticLibraryPop:
    """Simulates a future external synthetic-population library object."""

    group_columns = {"household": "hh_id", "school": "school_id"}
    zone_column = "tract_code"

    def __init__(self) -> None:
        self._gdf = _MockGeoDataFrame(
            {
                "person_id": [101, 102, 103, 104],
                "age": [8, 35, 10, 42],
                "hh_id": [1000, 1000, 2000, 2000],
                "school_id": ["S1", None, "S1", None],
                "tract_code": [
                    "330455705060001",
                    "330455705060001",
                    "330455705060002",
                    "330455705060002",
                ],
                "geometry": _MockGeoSeries(
                    [-43.1729, -43.1730, -43.2096, -43.2100],
                    [-22.9068, -22.9069, -22.9035, -22.9040],
                    crs="EPSG:4674",  # SIRGAS 2000 geographic
                ),
            },
            crs="EPSG:4674",
        )
        self.metadata = {"generator": "mock-synthpop", "city": "Rio de Janeiro"}

    @property
    def n_individuals(self) -> int:
        return len(self._gdf)

    def to_dataframe(self):
        return self._gdf


class TestPopulationFactories:
    def test_uniform_population(self):
        pop = Population.uniform(50, age=30, susceptibility=0.8)
        assert len(pop) == 50
        assert pop.n_individuals == 50
        np.testing.assert_array_equal(pop.ids, np.arange(50))
        np.testing.assert_allclose(pop.susceptibility_array(), 0.8)
        np.testing.assert_allclose(pop.infectivity_array(), 1.0)
        assert not pop.spatial.has_coordinates
        assert not pop.spatial.has_zones

    def test_invalid_n_raises(self):
        with pytest.raises(ValueError, match=">= 1"):
            Population(0)

    def test_from_arrays_with_sparse_group_ids_and_missing(self):
        pop = Population.from_arrays(
            attributes={"age": [5, 35, 7, 40]},
            groups={
                "household": [900001, 900001, 900002, 900002],
                "school": [10.0, np.nan, 10.0, np.nan],
            },
            zone_ids=["Z_A", "Z_A", "Z_B", "Z_B"],
            coordinates=np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0], [11.0, 0.0]]),
        )
        assert pop.n_individuals == 4
        # Sparse IDs compressed to contiguous 0..G-1 while retaining original labels
        np.testing.assert_array_equal(pop.groups["household"], [0, 0, 1, 1])
        assert pop.group_labels["household"] == (900001, 900002)
        np.testing.assert_array_equal(pop.groups["school"], [0, -1, 0, -1])
        assert pop.group_labels["school"] == (10,)
        assert pop.spatial.n_zones == 2
        assert pop.spatial.zone_labels == ("Z_A", "Z_B")
        # Zone centroids computed automatically from individual coordinates
        centroids = pop.spatial.get_zone_centroids()
        np.testing.assert_allclose(centroids, [[0.5, 0.0], [10.5, 0.0]])
        # get_group("zone") falls back to spatial.zone_ids
        np.testing.assert_array_equal(pop.get_group("zone"), [0, 0, 1, 1])

    def test_from_dataframe_pandas(self):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame(
            {
                "uid": [10, 20, 30, 40],
                "age": [12, 45, 14, 50],
                "hh": ["h1", "h1", "h2", "h2"],
                "work": [None, "w1", None, "w1"],
                "tract": ["t1", "t1", "t2", "t2"],
                "lon": [-43.17, -43.18, -43.20, -43.21],
                "lat": [-22.90, -22.91, -22.92, -22.93],
            }
        )
        pop = Population.from_dataframe(
            df,
            id_col="uid",
            zone_col="tract",
            group_cols={"household": "hh", "workplace": "work"},
        )
        assert pop.n_individuals == 4
        assert pop.spatial.coordinate_system == "geographic"
        assert pop.spatial.coordinates is not None
        assert pop.spatial.coordinates.shape == (4, 2)
        np.testing.assert_array_equal(pop.ids, [10, 20, 30, 40])
        np.testing.assert_array_equal(pop.groups["workplace"], [-1, 0, -1, 0])

        out_df = pop.to_dataframe(states=np.array([0, 1, 0, 2]), state_names=["S", "I", "R"])
        assert list(out_df["state"]) == ["S", "I", "S", "R"]
        assert "lon" in out_df.columns and "lat" in out_df.columns
        assert list(out_df["zone"]) == ["t1", "t1", "t2", "t2"]

    def test_from_duck_typed_geodataframe_and_protocol(self):
        synth = _MockSyntheticLibraryPop()
        assert isinstance(synth, SyntheticPopulationProtocol)

        pop = Population.from_synthetic(synth)
        assert pop.n_individuals == 4
        assert pop.spatial.crs == "EPSG:4674"
        assert pop.spatial.coordinate_system == "geographic"
        assert pop.spatial.n_zones == 2
        np.testing.assert_array_equal(pop.groups["household"], [0, 0, 1, 1])
        np.testing.assert_array_equal(pop.groups["school"], [0, -1, 0, -1])
        assert pop.metadata["city"] == "Rio de Janeiro"

    def test_from_point_object_geometry_column(self):
        gdf = _MockGeoDataFrame(
            {
                "age": [20, 30],
                "geometry": [_MockPoint(100.0, 200.0), _MockPoint(103.0, 204.0)],
            },
            crs="EPSG:31983",  # projected UTM
        )
        pop = Population.from_dataframe(gdf)
        assert pop.spatial.coordinate_system == "euclidean"
        assert pop.spatial.coordinates is not None
        d = pairwise_distances(pop.spatial.coordinates, coordinate_system="euclidean")
        assert d[0, 1] == pytest.approx(5.0)

    def test_subset_and_copy(self):
        pop = Population.from_arrays(
            attributes={"age": [10, 20, 30, 40]},
            groups={"household": [100, 100, 200, 200]},
            zone_ids=["A", "A", "B", "B"],
            coordinates=np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=float),
        )
        sub = pop.subset(pop.attributes["age"] >= 25)
        assert sub.n_individuals == 2
        np.testing.assert_array_equal(sub.attributes["age"], [30, 40])
        assert sub.group_labels["household"] == (200,)
        assert sub.spatial.zone_labels == ("B",)

        cloned = pop.copy()
        cloned.attributes["age"][0] = 99
        assert pop.attributes["age"][0] == 10


class TestGeographicDistances:
    def test_haversine_known_distance(self):
        # Rio de Janeiro (-43.1729, -22.9068) to Sao Paulo (-46.6333, -23.5505) ~ 357-361 km
        coords = np.array([[-43.1729, -22.9068], [-46.6333, -23.5505]])
        d = haversine_distance_matrix(coords)
        assert d[0, 0] == pytest.approx(0.0, abs=1e-9)
        assert 350.0 < d[0, 1] < 370.0
        assert d[0, 1] == pytest.approx(d[1, 0])

    def test_spatial_info_invalid_coord_system(self):
        with pytest.raises(ValueError, match="Unknown coordinate_system"):
            pairwise_distances(np.zeros((2, 2)), coordinate_system="spherical")  # type: ignore[arg-type]

    def test_spatial_info_zone_count_empty(self):
        sp = SpatialInfo()
        assert sp.n_zones == 0
