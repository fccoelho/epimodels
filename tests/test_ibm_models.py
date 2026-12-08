"""
Tests for built-in IBM models (SIR, SIS, SIRS, SEIR, SEQIAHR), custom IBMModel
subclassing, BaseModel API compatibility, and plotting.
"""

from collections import OrderedDict

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from epimodels.exceptions import ValidationError
from epimodels.ibm import (
    SEIR,
    SEQIAHR,
    SIR,
    SIRS,
    SIS,
    DiscreteTimeEngine,
    EventDrivenEngine,
    GroupMixing,
    IBMModel,
    MobilityMatrixMixing,
    MultiLayerMixing,
    Population,
    ProgressionRule,
    SpatialKernelMixing,
    TransmissionRule,
)


class TestBuiltInModels:
    def test_sir_api_and_base_methods(self):
        model = SIR()
        # Chainable simulate() from BaseModel
        returned = model.simulate(
            [490, 10, 0], [0, 40], 500, {"beta": 0.35, "gamma": 0.1}, reps=4, seed=42
        )
        assert returned is model
        assert pytest.approx(3.5) == model.R0
        assert "flowchart" in model.diagram
        assert "mermaid" in repr(model)

        s = model.summary()
        assert s["reps"] == 4
        assert s["n_individuals"] == 500
        assert "peak_I_mean" in s
        assert "extinction_probability" in s
        assert "peak_I_ci" in s

        q = model.get_quantiles([0.1, 0.5, 0.9])
        assert set(q.keys()) == {0.1, 0.5, 0.9}
        assert np.all(q[0.1]["I"] <= q[0.9]["I"] + 1e-9)

        var = model.get_variance()
        assert np.all(var["I"] >= 0.0)

        rep0 = model.get_replicate(0)
        assert rep0["S"].shape == model.traces["time"].shape

        clone = model.copy()
        assert clone.traces == {}
        model.reset()
        assert model.traces == {}

    def test_sis_reaches_endemic_state(self):
        # R0 = 0.4 / 0.1 = 4 -> endemic equilibrium I* = N * (1 - 1/R0) = 375
        model = SIS(engine=DiscreteTimeEngine(dt=0.5))
        model([450, 50], [0, 60], 500, {"beta": 0.4, "gamma": 0.1}, reps=10, seed=0)
        mean_I_end = model.get_mean()["I"][-1]
        assert 300 < mean_I_end < 430
        np.testing.assert_allclose(model.traces["S"] + model.traces["I"], 500.0)

    def test_sirs_waning_immunity(self):
        # Start with all 500 in R, beta=0, xi=0.2 -> individuals return to S
        model = SIRS(engine=EventDrivenEngine())
        model([0, 0, 500], [0, 30], 500, {"beta": 0.0, "gamma": 0.1, "xi": 0.2}, seed=3)
        assert model.traces["S"][-1] > 480
        np.testing.assert_allclose(
            model.traces["S"] + model.traces["I"] + model.traces["R"], 500.0
        )

    def test_seir_synthetic_spatial_population(self):
        rng = np.random.default_rng(99)
        n = 200
        pop = Population.from_arrays(
            attributes={"age": rng.integers(5, 80, size=n)},
            groups={
                "household": np.repeat(np.arange(50), 4),
                "workplace": np.where(rng.random(n) < 0.6, rng.integers(0, 10, size=n), -1),
            },
            coordinates=rng.uniform(0.0, 10.0, size=(n, 2)),
            zone_ids=np.repeat(["ZoneA", "ZoneB", "ZoneC", "ZoneD"], 50),
        )
        mixing = MultiLayerMixing(
            [
                ("household", GroupMixing("household"), 0.5),
                ("workplace", GroupMixing("workplace"), 0.3),
                ("spatial", SpatialKernelMixing(scale=2.0, use_zones=True), 0.2),
            ]
        )
        model = SEIR(population=pop, mixing=mixing, engine=DiscreteTimeEngine(dt=0.5))
        # Seed initial infections specifically in ZoneA (indices 0..4) using dict syntax
        model(
            {"I": [0, 1, 2, 3, 4]},
            [0, 60],
            params={"beta": 0.6, "epsilon": 0.25, "gamma": 0.1},
            seed=42,
            record_events=True,
            record_zones=True,
        )
        total = model.traces["S"] + model.traces["E"] + model.traces["I"] + model.traces["R"]
        np.testing.assert_allclose(total, n)
        assert model.traces["R"][-1] > 10
        assert set(model.get_zone_traces().keys()) == {"ZoneA", "ZoneB", "ZoneC", "ZoneD"}

        pd = pytest.importorskip("pandas")
        df_pop = model.get_final_population()
        assert isinstance(df_pop, pd.DataFrame)
        assert len(df_pop) == n
        assert set(df_pop["state"]).issubset({"S", "E", "I", "R"})

    @pytest.mark.parametrize(
        "engine_factory",
        [
            lambda: DiscreteTimeEngine(dt=0.5),
            lambda: EventDrivenEngine(max_step=0.5),
        ],
    )
    def test_seqiahr_conservation_counter_and_quarantine(self, engine_factory):
        N = 500
        # Order: S, E, I, A, H, R, C, D
        inits = [480, 10, 5, 5, 0, 0, 0, 0]
        base_params = {
            "chi": 0.0,
            "phi": 0.05,
            "beta": 0.45,
            "rho": 0.08,
            "delta": 0.1,
            "gamma": 0.12,
            "alpha": 0.2,
            "mu": 0.02,
            "p": 0.3,
            "q": 10.0,
            "r": 25.0,
        }
        quarantine_params = dict(base_params, chi=0.8)

        m_no_q = SEQIAHR(engine=engine_factory())
        m_no_q(inits, [0, 60], N, base_params, reps=5, seed=21)

        m_q = SEQIAHR(engine=engine_factory())
        m_q(inits, [0, 60], N, quarantine_params, reps=5, seed=21)

        # Mutually exclusive states S+E+I+A+H+R+D conserve N exactly (excluding counter C)
        for m in (m_no_q, m_q):
            total = (
                m.traces["S"]
                + m.traces["E"]
                + m.traces["I"]
                + m.traces["A"]
                + m.traces["H"]
                + m.traces["R"]
                + m.traces["D"]
            )
            np.testing.assert_allclose(total, float(N))
            # Cumulative hospitalizations C is non-decreasing and >= current H + D
            cum_h = m.traces["C"]
            assert np.all(np.diff(cum_h, axis=-1) >= 0)
            assert np.all(m.traces["H"] + m.traces["D"] - 1e-9 <= cum_h)

        # Quarantine (chi = 0.8 during [10, 35]) meaningfully reduces total infections
        assert m_q.get_mean()["S"][-1] > m_no_q.get_mean()["S"][-1]

    def test_mobility_matrix_end_to_end(self):
        pop = Population.from_arrays(zone_ids=[0] * 100 + [1] * 100)
        M = np.array([[0.9, 0.1], [0.1, 0.9]])
        model = SIR(population=pop, mixing=MobilityMatrixMixing(M))
        # Seed only in zone 0 -> should spread to zone 1 via commuting
        model(
            {"I": list(range(10))},
            [0, 50],
            params={"beta": 0.5, "gamma": 0.1},
            seed=7,
            record_zones=True,
        )
        z = model.get_zone_traces()
        assert z[1]["R"][-1] > 10


class TestCustomIBMSubclass:
    def test_custom_seirs_subclass(self):
        """Verify extending IBMModel for a new model requires minimal boilerplate."""

        class CustomSEIRS(IBMModel):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.state_variables = OrderedDict(
                    {"S": "Susceptible", "E": "Exposed", "I": "Infectious", "R": "Removed"}
                )
                self.parameters = OrderedDict(
                    {
                        "beta": r"$\beta$",
                        "epsilon": r"$\epsilon$",
                        "gamma": r"$\gamma$",
                        "xi": r"$\xi$",
                    }
                )
                self.model_type = "CustomSEIRS"

            def transmission_rules(self):
                return [TransmissionRule("S", "E", infectious_states={"I": 1.0}, rate_param="beta")]

            def progression_rules(self):
                return [
                    ProgressionRule("E", target="I", rate="epsilon"),
                    ProgressionRule("I", target="R", rate="gamma"),
                    ProgressionRule("R", target="S", rate="xi"),
                ]

        m = CustomSEIRS()
        m(
            [190, 0, 10, 0],
            [0, 60],
            200,
            {"beta": 0.4, "epsilon": 0.25, "gamma": 0.1, "xi": 0.05},
            seed=0,
        )
        total = m.traces["S"] + m.traces["E"] + m.traces["I"] + m.traces["R"]
        np.testing.assert_allclose(total, 200.0)


class TestValidationAndPlotting:
    def test_validation_errors(self):
        model = SIR()
        with pytest.raises(ValidationError, match="Missing required parameters"):
            model([90, 10, 0], [0, 10], 100, {"beta": 0.3})
        with pytest.raises(ValidationError, match="equal population size"):
            model([80, 10, 0], [0, 10], 100, {"beta": 0.3, "gamma": 0.1})
        with pytest.raises(ValidationError, match="does not match population size"):
            model(
                [90, 10, 0],
                [0, 10],
                100,
                {"beta": 0.3, "gamma": 0.1},
                population=Population.uniform(50),
            )
        with pytest.raises(ValidationError, match="integer"):
            model([89.5, 10.5, 0], [0, 10], 100, {"beta": 0.3, "gamma": 0.1})

    def test_inits_variants_array_and_callable(self):
        pop = Population.uniform(10)
        model = SIR(population=pop)

        # String array of per-individual states
        init_names = np.array(["I", "I"] + ["S"] * 8)
        model(init_names, [0, 10], params={"beta": 0.3, "gamma": 0.1}, seed=0)
        assert model.traces["I"][0] == 2.0

        # Callable initializer
        model(
            lambda p, rng: np.where(p.ids < 3, "I", "S"),
            [0, 10],
            params={"beta": 0.3, "gamma": 0.1},
            seed=0,
        )
        assert model.traces["I"][0] == 3.0

    def test_plot_traces_and_dataframe(self):
        plt = pytest.importorskip("matplotlib.pyplot")
        pd = pytest.importorskip("pandas")

        model = SIR()
        model([190, 10, 0], [0, 20], 200, {"beta": 0.4, "gamma": 0.1}, reps=3, seed=1)

        df = model.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert {"time", "S", "I", "R"}.issubset(df.columns)

        ax = model.plot_traces(vars=["S", "I", "R"], show_ci=True, show_reps=True)
        assert ax is not None
        plt.close("all")
