"""
Tests for age-structured IBM components:

- AgeContactMatrixMixing (epimodels.ibm.mixing)
- AgeStructuredSIR / AgeStructuredSEIR (epimodels.ibm.age_structured)
- Population.from_synthpop adapter (epimodels.ibm.population)
"""

from types import SimpleNamespace

import numpy as np
import pytest

from epimodels.ibm import (
    AgeContactMatrixMixing,
    AgeStructuredSEIR,
    AgeStructuredSIR,
    DiscreteTimeEngine,
    EventDrivenEngine,
    Population,
    WellMixed,
)
from epimodels.io import model_from_dict, model_to_dict
from epimodels.registry import get_model, list_models
from epimodels.tools.contact_matrix import check_reciprocity

# ---------------------------------------------------------------- mixing ---


class TestAgeContactMatrixMixing:
    def _build_mixing(self):
        """6 individuals in 3 age groups; one infectious person in group 0."""
        ages = np.array([10.0, 10.0, 10.0, 30.0, 70.0, 70.0])
        pop = Population.uniform(len(ages), age=ages)
        matrix = np.array([[2.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 1.0]])
        # enforce_reciprocity=False so the raw matrix is used verbatim and the
        # expected FOI values below are exact (see the reciprocity test below).
        mixing = AgeContactMatrixMixing(
            contact_matrix=matrix, age_bounds=(0, 20, 60), enforce_reciprocity=False
        )
        state = np.zeros(6, dtype=np.int8)
        state[0] = 1  # one infectious child
        inf_w = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        return mixing, pop, state, inf_w

    def test_exact_force_of_infection(self):
        mixing, pop, state, inf_w = self._build_mixing()
        foi = mixing.force_of_infection(pop, state, inf_w, beta=0.3, t=0.0)
        # Group sizes [3, 1, 2]; per-group pressure = C @ (w/N) = [2/3, 1/3, 0]
        np.testing.assert_allclose(foi, [0.2, 0.2, 0.2, 0.1, 0.0, 0.0])

    def test_sample_infector_attribution(self):
        mixing, pop, state, inf_w = self._build_mixing()
        rng = np.random.default_rng(0)
        parent, layer = mixing.sample_infector(3, pop, state, inf_w, 0.3, 0.0, rng)
        assert parent == 0
        assert layer == "age_contacts"

    def test_reciprocity_enforced_on_user_matrix(self):
        ages = np.array([5.0, 5.0, 25.0, 25.0, 25.0])
        pop = Population.uniform(5, age=ages)
        raw = np.array([[1.0, 2.0], [0.0, 1.0]])  # not reciprocal for sizes [2, 3]
        mixing = AgeContactMatrixMixing(raw, age_bounds=(0, 20))
        mixing.prepare(pop)
        sizes = np.array([2.0, 3.0])
        assert check_reciprocity(mixing._matrix, sizes)

    def test_empty_group_with_enforcement_raises(self):
        ages = np.array([5.0, 5.0, 5.0])  # group 1 (20+) empty
        pop = Population.uniform(3, age=ages)
        mixing = AgeContactMatrixMixing(np.eye(2), age_bounds=(0, 20))
        with pytest.raises(ValueError, match="empty"):
            mixing.prepare(pop)

    def test_default_matrix_resolved_with_empty_groups(self):
        ages = np.array([5.0, 5.0, 5.0])
        pop = Population.uniform(3, age=ages)
        mixing = AgeContactMatrixMixing(age_bounds=(0, 20))
        mixing.prepare(pop)  # default POLYMOD-like matrix tolerates empty groups
        assert mixing.is_prepared
        assert mixing.next_generation_matrix().shape == (2, 2)

    def test_nan_age_raises(self):
        pop = Population.uniform(3, age=[5.0, np.nan, 30.0])
        mixing = AgeContactMatrixMixing(age_bounds=(0, 20))
        with pytest.raises(ValueError, match="NaN"):
            mixing.prepare(pop)

    def test_missing_age_attribute_raises(self):
        pop = Population.uniform(3, altura=[1.0, 2.0, 3.0])
        mixing = AgeContactMatrixMixing(age_bounds=(0, 20))
        with pytest.raises(ValueError, match="'age'"):
            mixing.prepare(pop)

    def test_layer_multiplier(self):
        mixing, pop, state, inf_w = self._build_mixing()
        foi = mixing.force_of_infection(
            pop, state, inf_w, beta=0.3, t=0.0, layer_multipliers={"age_contacts": 0.0}
        )
        np.testing.assert_allclose(foi, 0.0)

    def test_next_generation_matrix_explicit_sizes(self):
        mixing = AgeContactMatrixMixing(
            np.array([[1.0, 2.0], [3.0, 4.0]]), age_bounds=(0, 20)
        )
        ngm = mixing.next_generation_matrix(np.array([10.0, 40.0]))
        np.testing.assert_allclose(ngm, [[1.0, 0.5], [12.0, 4.0]])
        # rho of [[1, 0.5], [12, 4]]: (5 + sqrt(25 + 8)) / 2
        spectral = float(np.max(np.abs(np.linalg.eigvals(ngm))))
        assert spectral == pytest.approx((5.0 + np.sqrt(33.0)) / 2.0)

    def test_next_generation_matrix_without_population_raises(self):
        mixing = AgeContactMatrixMixing(np.eye(2), age_bounds=(0, 20))
        with pytest.raises(ValueError, match="run the model|prepare"):
            mixing.next_generation_matrix()

    def test_prepare_is_cached(self):
        mixing, pop, _state, _inf_w = self._build_mixing()
        mixing.prepare(pop)
        assert mixing.is_prepared
        idx_before = mixing._group_idx
        mixing.prepare(pop)  # same population object -> cached, arrays untouched
        assert mixing._group_idx is idx_before


# ---------------------------------------------------------------- models ---


class _EngineFactory:
    pass


ENGINES = [
    lambda: DiscreteTimeEngine(dt=0.5),
    lambda: EventDrivenEngine(),
]


class TestAgeStructuredSIR:
    def _build_population(self):
        rng = np.random.default_rng(42)
        n = 300
        ages = np.concatenate(
            [rng.uniform(0, 19, n // 2), rng.uniform(20, 80, n - n // 2)]
        )
        return Population.uniform(n, age=ages)

    @pytest.mark.parametrize("engine_factory", ENGINES, ids=["discrete", "event"])
    def test_conservation(self, engine_factory):
        pop = self._build_population()
        model = AgeStructuredSIR(population=pop, engine=engine_factory())
        model([290, 10, 0], [0, 30], params={"beta": 0.3, "gamma": 0.1}, seed=1)
        total = model.traces["S"] + model.traces["I"] + model.traces["R"]
        np.testing.assert_allclose(total, 300.0)
        assert model.traces["R"][-1] > 10.0

    def test_r0_matches_spectral_radius(self):
        pop = self._build_population()
        model = AgeStructuredSIR(
            population=pop, engine=DiscreteTimeEngine(dt=0.5)
        )
        model([290, 10, 0], [0, 20], params={"beta": 0.3, "gamma": 0.1}, seed=1)
        ngm = model.mixing.next_generation_matrix()
        spectral = float(np.max(np.abs(np.linalg.eigvals(ngm))))
        assert pytest.approx(spectral * 0.3 / 0.1, rel=1e-6) == model.R0

    def test_scale_beta_round_trip(self):
        pop = self._build_population()
        model = AgeStructuredSIR(population=pop)
        beta = model.scale_beta_for_r0(2.0, gamma=0.1)
        model([290, 10, 0], [0, 20], params={"beta": beta, "gamma": 0.1}, seed=1)
        assert pytest.approx(2.0, rel=1e-6) == model.R0

    def test_r0_none_without_population_or_run(self):
        assert AgeStructuredSIR().R0 is None

    def test_assortative_mixing_blocks_cross_group(self):
        # Block-diagonal contact matrix: young never mix with old
        rng = np.random.default_rng(7)
        n = 200
        ages = np.concatenate([rng.uniform(1, 19, n // 2), rng.uniform(40, 70, n // 2)])
        pop = Population.uniform(n, age=ages)
        matrix = np.array([[5.0, 0.0], [0.0, 0.2]])
        model = AgeStructuredSIR(
            population=pop,
            contact_matrix=matrix,
            age_bounds=(0, 30),
            engine=DiscreteTimeEngine(dt=0.5),
        )
        young_infected = np.arange(n // 2)[:10]
        model(
            {"I": young_infected.tolist()},
            [0, 30],
            params={"beta": 0.3, "gamma": 0.1},
            seed=3,
        )
        final = model.get_trajectory().final_states
        assert np.all(final[n // 2 :] == 0)  # every older individual still susceptible
        assert np.all(final[:10] == 2)  # the young seeds have all been infected & removed

    def test_custom_mixing_rejects_r0(self):
        model = AgeStructuredSIR(mixing=WellMixed())
        model([290, 10, 0], [0, 10], 300, {"beta": 0.3, "gamma": 0.1}, seed=1)
        with pytest.raises(TypeError, match="AgeContactMatrixMixing"):
            _ = model.R0

    def test_registry_and_io_roundtrip(self):
        assert get_model("AgeStructuredSIR", family="ibm") is AgeStructuredSIR
        assert {"AgeStructuredSIR", "AgeStructuredSEIR"}.issubset(
            list_models(family="ibm")["ibm"]
        )
        pop = self._build_population()
        m = AgeStructuredSIR(population=pop)
        m([290, 10, 0], [0, 20], params={"beta": 0.3, "gamma": 0.1}, seed=1, reps=2)
        clone = model_from_dict(model_to_dict(m, include_traces=True))
        assert isinstance(clone, AgeStructuredSIR)
        np.testing.assert_allclose(clone.traces["I"], m.traces["I"])


class TestAgeStructuredSEIR:
    def test_run_and_conservation(self):
        rng = np.random.default_rng(11)
        n = 250
        ages = rng.uniform(0, 85, n)
        pop = Population.uniform(n, age=ages)
        model = AgeStructuredSEIR(population=pop, engine=EventDrivenEngine())
        model(
            [230, 10, 10, 0],
            [0, 40],
            params={"beta": 0.3, "epsilon": 0.25, "gamma": 0.1},
            seed=2,
        )
        total = (
            model.traces["S"] + model.traces["E"] + model.traces["I"] + model.traces["R"]
        )
        np.testing.assert_allclose(total, float(n))
        assert model.traces["R"][-1] > 10.0

    def test_r0_independent_of_epsilon(self):
        rng = np.random.default_rng(12)
        n = 200
        pop = Population.uniform(n, age=rng.uniform(0, 85, n))
        model = AgeStructuredSEIR(population=pop, engine=DiscreteTimeEngine(dt=0.5))
        beta = model.scale_beta_for_r0(2.5, gamma=0.15)
        model(
            [190, 0, 10, 0],
            [0, 30],
            params={"beta": beta, "epsilon": 0.5, "gamma": 0.15},
            seed=4,
        )
        assert pytest.approx(2.5, rel=1e-6) == model.R0

    def test_diagram_and_metadata(self):
        model = AgeStructuredSEIR()
        assert "flowchart" in model.diagram
        assert model.model_type == "AgeStructuredSEIR IBM"
        assert set(model.state_variables) == {"S", "E", "I", "R"}


# ------------------------------------------------------ from_synthpop ------


class _MockGeoSeries:
    def __init__(self, xs, ys, crs=None):
        self.x = np.asarray(xs, dtype=float)
        self.y = np.asarray(ys, dtype=float)
        self.crs = crs


class _MockGeoDataFrame:
    def __init__(self, data, crs="EPSG:4326"):
        self._data = data
        self.columns = list(data.keys())
        self.crs = crs

    def __len__(self):
        first = next(iter(self._data.values()))
        return len(first)

    def __getitem__(self, key):
        return self._data[key]


def _make_synthpop_tables():
    """Exact synthpop_br output schema for 6 people in 3 dwellings / 2 tracts."""
    individuos = _MockGeoDataFrame(
        {
            "individuo": [0, 1, 2, 3, 4, 5],
            "cod_setor": ["330010001000001"] * 3 + ["330010002000004"] * 3,
            "sexo": ["F", "M", "F", "M", "F", "M"],
            "idade": [7, 9, 38, 41, 13, 66],
            "cor": ["C", "B", "C", "B", "P", "B"],
            "alfabetizacao": ["I", "I", "S", "S", "S", "S"],
            "tipo_domicilio": ["permanente"] * 6,
            "id_domicilio": [100, 100, 200, 300, 300, 300],
            "faixa_etaria": ["0b", "1a", "3", "4", "2b", "7"],
        }
    )
    domicilios = _MockGeoDataFrame(
        {
            "domicilio": [100, 200, 300],
            "cod_setor": ["330010001000001", "330010001000001", "330010002000004"],
            "localizacao": _MockGeoSeries(
                [-51.9255, -51.9260, -51.9301],
                [-14.6815, -14.6820, -14.6850],
                crs="EPSG:4326",
            ),
        },
        crs="EPSG:4326",
    )
    return individuos, domicilios


class TestFromSynthpop:
    def test_from_explicit_tables(self):
        individuos, domicilios = _make_synthpop_tables()
        pop = Population.from_synthpop(individuos=individuos, domicilios=domicilios)

        assert pop.n_individuals == 6
        np.testing.assert_array_equal(pop.ids, [0, 1, 2, 3, 4, 5])
        np.testing.assert_array_equal(pop.attributes["age"], [7, 9, 38, 41, 13, 66])
        assert list(pop.attributes["sex"]) == ["F", "M", "F", "M", "F", "M"]
        assert "cor" in pop.attributes and "faixa_etaria" in pop.attributes
        np.testing.assert_array_equal(pop.groups["household"], [0, 0, 1, 2, 2, 2])
        assert pop.group_labels["household"] == (100, 200, 300)
        assert pop.spatial.zone_labels == ("330010001000001", "330010002000004")
        np.testing.assert_array_equal(pop.get_group("zone"), [0, 0, 0, 1, 1, 1])
        # Children of dwelling 100 sit at its point coordinates
        assert pop.spatial.coordinates is not None
        assert pop.spatial.crs == "EPSG:4326"
        assert pop.spatial.coordinate_system == "geographic"
        assert pop.spatial.coordinates[0, 0] == pytest.approx(-51.9255)
        assert pop.spatial.coordinates[0, 1] == pytest.approx(-14.6815)
        assert pop.spatial.coordinates[2, 0] == pytest.approx(-51.9260)

    def test_from_object_with_attributes(self):
        individuos, domicilios = _make_synthpop_tables()
        synth = SimpleNamespace(
            individuos=individuos, domicilios=domicilios, metadata={"municipio": "Teste"}
        )
        pop = Population.from_synthpop(synth, metadata={"run": "demo"})
        assert pop.n_individuals == 6
        assert pop.metadata["municipio"] == "Teste"
        assert pop.metadata["run"] == "demo"

    def test_without_domicilios_is_non_spatial(self):
        individuos, _ = _make_synthpop_tables()
        pop = Population.from_synthpop(individuos=individuos)
        assert pop.n_individuals == 6
        assert not pop.spatial.has_coordinates
        np.testing.assert_array_equal(pop.groups["household"], [0, 0, 1, 2, 2, 2])

    def test_missing_required_column_raises(self):
        individuos, _ = _make_synthpop_tables()
        del individuos._data["idade"]
        individuos.columns = list(individuos._data.keys())
        with pytest.raises(ValueError, match="idade"):
            Population.from_synthpop(individuos=individuos)

    def test_unmatched_dwelling_warns_and_drops_coordinates(self):
        individuos, domicilios = _make_synthpop_tables()
        individuos._data["id_domicilio"] = [100, 100, 200, 999, 300, 300]
        with pytest.warns(UserWarning, match="no matching dwelling"):
            pop = Population.from_synthpop(individuos=individuos, domicilios=domicilios)
        assert not pop.spatial.has_coordinates

    def test_no_source_raises(self):
        with pytest.raises(ValueError, match="source"):
            Population.from_synthpop()

    def test_unsupported_path_extension(self):
        with pytest.raises(ValueError, match="gpkg"):
            Population.from_synthpop("pop.csv")

    def test_gpkg_path_roundtrip(self, tmp_path):
        gpd = pytest.importorskip("geopandas")
        import pandas as pd
        from shapely.geometry import Point

        individuos, domicilios = _make_synthpop_tables()
        ind_df = pd.DataFrame(dict(individuos._data))
        dom_gdf = gpd.GeoDataFrame(
            {k: v for k, v in domicilios._data.items() if k != "localizacao"},
            geometry=[
                Point(x, y)
                for x, y in zip(
                    domicilios._data["localizacao"].x,
                    domicilios._data["localizacao"].y,
                    strict=True,
                )
            ],
            crs="EPSG:4326",
        )
        dom_gdf = dom_gdf.rename_geometry("localizacao")
        path = tmp_path / "municipality.gpkg"
        dom_gdf.to_file(path, layer="domicilios", driver="GPKG")
        ind_df.to_file(path, layer="individuos", driver="GPKG")

        pop = Population.from_synthpop(path)
        assert pop.n_individuals == 6
        assert pop.spatial.has_coordinates
        assert pop.spatial.crs == "EPSG:4326"

    def test_end_to_end_age_structured_run(self):
        """Adapter output feeds AgeStructuredSIR with the default age matrix."""
        individuos, domicilios = _make_synthpop_tables()
        pop = Population.from_synthpop(individuos=individuos, domicilios=domicilios)
        model = AgeStructuredSIR(population=pop, engine=EventDrivenEngine())
        beta = model.scale_beta_for_r0(2.0, gamma=0.2)
        model({"I": [0, 2]}, [0, 40], params={"beta": beta, "gamma": 0.2}, seed=5)
        total = model.traces["S"] + model.traces["I"] + model.traces["R"]
        np.testing.assert_allclose(total, 6.0)
        assert pytest.approx(2.0, rel=1e-6) == model.R0
