"""Tests for epimodels.ibm.mixing (contact, group, spatial, mobility, network, multi-layer)."""

import numpy as np
import pytest
from scipy import sparse

from epimodels.ibm.mixing import (
    GroupMixing,
    MobilityMatrixMixing,
    MultiLayerMixing,
    NetworkMixing,
    SpatialKernelMixing,
    WellMixed,
)
from epimodels.ibm.population import Population


class TestWellMixed:
    def test_frequency_and_density_dependent(self):
        pop = Population.uniform(100, susceptibility=np.linspace(0.5, 1.5, 100))
        state = np.zeros(100, dtype=np.int8)
        inf_w = np.zeros(100, dtype=np.float64)
        inf_w[:10] = 1.0

        wm_freq = WellMixed(frequency_dependent=True)
        foi_freq = wm_freq.force_of_infection(pop, state, inf_w, beta=0.4, t=0.0)
        np.testing.assert_allclose(foi_freq, 0.4 * pop.susceptibility_array() * (10.0 / 100.0))

        wm_dens = WellMixed(frequency_dependent=False)
        foi_dens = wm_dens.force_of_infection(pop, state, inf_w, beta=0.01, t=0.0)
        np.testing.assert_allclose(foi_dens, 0.01 * pop.susceptibility_array() * 10.0)

    def test_sample_infector(self):
        pop = Population.uniform(20)
        state = np.zeros(20, dtype=np.int8)
        inf_w = np.zeros(20, dtype=np.float64)
        inf_w[[3, 7]] = 1.0
        rng = np.random.default_rng(0)
        wm = WellMixed()
        parent, layer = wm.sample_infector(5, pop, state, inf_w, 0.3, 0.0, rng)
        assert parent in (3, 7)
        assert layer == "well_mixed"


class TestGroupMixing:
    def test_household_and_missing_members(self):
        pop = Population.from_arrays(
            groups={
                "household": [0, 0, 1, 1, 2],
                "school": [0, -1, 0, -1, -1],
            }
        )
        state = np.zeros(5, dtype=np.int8)
        inf_w = np.array([1.0, 0.0, 0.0, 0.0, 0.0])

        hh = GroupMixing("household", denominator="n")
        foi = hh.force_of_infection(pop, state, inf_w, beta=0.5, t=0.0)
        # Individual 1 shares household 0 (size 2) with infected individual 0 -> 0.5 * 1 / 2 = 0.25
        assert foi[1] == pytest.approx(0.25)
        assert foi[0] == pytest.approx(0.0)  # self excluded
        assert foi[2] == pytest.approx(0.0)
        assert foi[4] == pytest.approx(0.0)

        # School layer: individuals 0 and 2 share school 0; others are -1 (non-members)
        sch = GroupMixing("school", denominator="n_minus_1")
        foi_s = sch.force_of_infection(pop, state, inf_w, beta=0.6, t=0.0)
        assert foi_s[2] == pytest.approx(0.6)  # 1 infected / (2 - 1)
        assert foi_s[1] == pytest.approx(0.0)
        assert foi_s[3] == pytest.approx(0.0)

        rng = np.random.default_rng(42)
        parent, layer = sch.sample_infector(2, pop, state, inf_w, 0.6, 0.0, rng)
        assert parent == 0
        assert layer == "school"


class TestSpatialKernelMixing:
    def test_euclidean_cutoff_distance_decay(self):
        coords = np.array(
            [
                [0.0, 0.0],  # infected
                [1.0, 0.0],  # near
                [3.0, 0.0],  # farther, within cutoff
                [20.0, 0.0],  # outside cutoff
            ]
        )
        pop = Population.uniform(4, coordinates=coords)
        state = np.zeros(4, dtype=np.int8)
        inf_w = np.array([1.0, 0.0, 0.0, 0.0])

        mix = SpatialKernelMixing(kernel="exponential", scale=2.0, cutoff=5.0, normalize=False)
        foi = mix.force_of_infection(pop, state, inf_w, beta=1.0, t=0.0)
        assert foi[1] > foi[2] > 0.0
        assert foi[3] == pytest.approx(0.0)
        assert foi[0] == pytest.approx(0.0)

        rng = np.random.default_rng(1)
        parent, layer = mix.sample_infector(1, pop, state, inf_w, 1.0, 0.0, rng)
        assert parent == 0
        assert layer == "spatial"

    def test_geographic_haversine_kdtree(self):
        # Points in Rio de Janeiro (~0.5 km apart) and Sao Paulo (~360 km away)
        coords = np.array(
            [
                [-43.1729, -22.9068],  # Rio 1 (infected)
                [-43.1770, -22.9068],  # Rio 2 (~0.42 km from Rio 1)
                [-46.6333, -23.5505],  # Sao Paulo (~360 km away)
            ]
        )
        pop = Population.uniform(3, coordinates=coords, crs="EPSG:4326")
        assert pop.spatial.coordinate_system == "geographic"

        state = np.zeros(3, dtype=np.int8)
        inf_w = np.array([1.0, 0.0, 0.0])

        mix = SpatialKernelMixing(kernel="exponential", scale=5.0, cutoff=50.0, normalize=False)
        foi = mix.force_of_infection(pop, state, inf_w, beta=1.0, t=0.0)
        assert foi[1] > 0.8  # exp(-0.42 / 5) ~ 0.92
        assert foi[2] == pytest.approx(0.0)  # beyond 50 km cutoff

    def test_zone_level_kernel(self):
        coords = np.array(
            [
                [0.0, 0.0],
                [0.1, 0.0],
                [10.0, 0.0],
                [10.1, 0.0],
            ]
        )
        pop = Population.from_arrays(coordinates=coords, zone_ids=["Z0", "Z0", "Z1", "Z1"])
        state = np.zeros(4, dtype=np.int8)
        inf_w = np.array([1.0, 0.0, 0.0, 0.0])

        mix = SpatialKernelMixing(kernel="exponential", scale=5.0, use_zones=True, normalize=True)
        foi = mix.force_of_infection(pop, state, inf_w, beta=1.0, t=0.0)
        # Same-zone individual gets higher pressure than distant zone
        assert foi[1] > foi[2] > 0.0
        assert foi[2] == pytest.approx(foi[3])

        # If everyone is infectious, normalized zone FOI equals beta everywhere
        foi_all = mix.force_of_infection(pop, state, np.ones(4), beta=0.7, t=0.0)
        np.testing.assert_allclose(foi_all, 0.7)


class TestMobilityMatrixMixing:
    def test_commuting_flow_transfers_infection_pressure(self):
        # 2 zones: 10 residents each; 20% of zone 1 commutes to zone 0
        pop = Population.from_arrays(zone_ids=[0] * 10 + [1] * 10)
        M = sparse.csr_matrix([[1.0, 0.0], [0.2, 0.8]])
        mix = MobilityMatrixMixing(M)

        state = np.zeros(20, dtype=np.int8)
        inf_w = np.zeros(20, dtype=np.float64)
        inf_w[:5] = 1.0  # 5 infected in zone 0, 0 in zone 1

        foi = mix.force_of_infection(pop, state, inf_w, beta=1.0, t=0.0)
        # Destination 0 has 10 + 2 = 12 people, 5 infected -> prev_0 = 5/12
        # Zone 0 residents experience 1.0 * 5/12; Zone 1 residents experience 0.2 * 5/12
        assert foi[5] == pytest.approx(5.0 / 12.0)
        assert foi[10] == pytest.approx(0.2 * 5.0 / 12.0)

        rng = np.random.default_rng(7)
        parent, layer = mix.sample_infector(10, pop, state, inf_w, 1.0, 0.0, rng)
        assert 0 <= parent < 5
        assert layer == "mobility"


class TestNetworkMixing:
    def test_adjacency_dict_and_sparse_and_degree_norm(self):
        adj = {0: [1, 2], 1: [0], 2: [0, 3], 3: [2]}
        pop = Population.uniform(4)
        state = np.zeros(4, dtype=np.int8)
        inf_w = np.array([1.0, 0.0, 0.0, 0.0])

        mix = NetworkMixing(adj, normalize_by_degree=False)
        foi = mix.force_of_infection(pop, state, inf_w, beta=0.5, t=0.0)
        np.testing.assert_allclose(foi, [0.0, 0.5, 0.5, 0.0])

        mix_norm = NetworkMixing(adj, normalize_by_degree=True)
        foi_norm = mix_norm.force_of_infection(pop, state, inf_w, beta=0.5, t=0.0)
        # Node 1 has degree 1 -> 0.5 * 1/1; node 2 has degree 2 -> 0.5 * 1/2 = 0.25
        np.testing.assert_allclose(foi_norm, [0.0, 0.5, 0.25, 0.0])

        rng = np.random.default_rng(3)
        parent, layer = mix.sample_infector(2, pop, state, inf_w, 0.5, 0.0, rng)
        assert parent == 0
        assert layer == "network"

    def test_networkx_graph(self):
        nx = pytest.importorskip("networkx")
        G = nx.path_graph(5)
        pop = Population.uniform(5)
        mix = NetworkMixing(G)
        inf_w = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
        foi = mix.force_of_infection(pop, np.zeros(5, dtype=np.int8), inf_w, beta=0.3, t=0.0)
        np.testing.assert_allclose(foi, [0.0, 0.3, 0.0, 0.3, 0.0])


class TestMultiLayerMixing:
    def test_weighted_layers_schedule_and_intervention_multipliers(self):
        pop = Population.from_arrays(
            groups={"household": [0, 0, 1, 1], "school": [0, -1, 0, -1]}
        )
        # Weekend schedule turns school off on days % 7 >= 5
        mix = MultiLayerMixing(
            layers=[
                ("household", GroupMixing("household", denominator="n"), 0.7),
                ("school", GroupMixing("school", denominator="n"), 0.5),
            ],
            schedule=lambda t: {"school": 0.0 if (int(t) % 7) >= 5 else 1.0},
        )
        state = np.zeros(4, dtype=np.int8)
        inf_w = np.array([1.0, 0.0, 0.0, 0.0])

        # Weekday (t=1): ind 1 gets household (0.35), ind 2 gets school (0.25)
        foi_wd = mix.force_of_infection(pop, state, inf_w, beta=1.0, t=1.0)
        assert foi_wd[1] == pytest.approx(0.35)
        assert foi_wd[2] == pytest.approx(0.25)

        # Weekend (t=6): school schedule = 0 -> ind 2 gets 0
        foi_we = mix.force_of_infection(pop, state, inf_w, beta=1.0, t=6.0)
        assert foi_we[1] == pytest.approx(0.35)
        assert foi_we[2] == pytest.approx(0.0)

        # Layer intervention closing school on weekday
        foi_int = mix.force_of_infection(
            pop, state, inf_w, beta=1.0, t=1.0, layer_multipliers={"school": 0.0}
        )
        assert foi_int[2] == pytest.approx(0.0)

        rng = np.random.default_rng(0)
        parent, lname = mix.sample_infector(2, pop, state, inf_w, 1.0, 1.0, rng)
        assert parent == 0
        assert lname == "school"
