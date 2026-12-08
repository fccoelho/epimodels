"""
Tests for epimodels.ibm.engines (DiscreteTimeEngine, EventDrivenEngine, EventLog),
dwell-time distributions, interventions, and statistical consistency with ODE/CTMC models.
"""

import numpy as np
import pytest

from epimodels.continuous import SEIR as ContinuousSEIR
from epimodels.continuous import SIR as ContinuousSIR
from epimodels.ibm import (
    SEIR,
    SIR,
    CallableDwell,
    DiscreteTimeEngine,
    EventDrivenEngine,
    FixedDwell,
    GammaDwell,
    GroupMixing,
    IsolationIntervention,
    LayerIntervention,
    MultiLayerMixing,
    ParameterIntervention,
    Population,
    VaccinationIntervention,
    WeibullDwell,
    WellMixed,
)


class TestEngineConsistencyAndConvergence:
    @pytest.mark.parametrize(
        "engine_factory",
        [
            lambda: DiscreteTimeEngine(dt=0.5),
            lambda: EventDrivenEngine(),
        ],
    )
    def test_conservation_and_reproducibility(self, engine_factory):
        m1 = SIR(engine=engine_factory())
        m2 = SIR(engine=engine_factory())
        params = {"beta": 0.4, "gamma": 0.1}
        m1([490, 10, 0], [0, 40], 500, params, reps=3, seed=42)
        m2([490, 10, 0], [0, 40], 500, params, reps=3, seed=42)

        for var in ("S", "I", "R"):
            np.testing.assert_array_equal(m1.traces[var], m2.traces[var])
        total = m1.traces["S"] + m1.traces["I"] + m1.traces["R"]
        np.testing.assert_allclose(total, 500.0)

    def test_sir_matches_continuous_ode_in_mean_both_engines(self):
        N = 1000
        inits = [950, 50, 0]
        trange = [0, 40]
        params = {"beta": 0.35, "gamma": 0.1}
        t_eval = np.linspace(0, 40, 41)

        ode = ContinuousSIR()
        ode(inits, trange, N, params, t_eval=t_eval)

        ibm_dt = SIR(engine=DiscreteTimeEngine(dt=0.25))
        ibm_dt(inits, trange, N, params, reps=25, seed=101, n_points=41)

        ibm_ev = SIR(engine=EventDrivenEngine())
        ibm_ev(inits, trange, N, params, reps=25, seed=102, n_points=41)

        # Mean final R and peak I should agree closely with ODE
        assert ibm_dt.get_mean()["R"][-1] == pytest.approx(ode.traces["R"][-1], rel=0.06)
        assert ibm_ev.get_mean()["R"][-1] == pytest.approx(ode.traces["R"][-1], rel=0.06)
        assert ibm_dt.get_mean()["I"].max() == pytest.approx(ode.traces["I"].max(), rel=0.10)
        assert ibm_ev.get_mean()["I"].max() == pytest.approx(ode.traces["I"].max(), rel=0.10)

    def test_seir_matches_continuous_ode_both_engines(self):
        N = 800
        inits = [760, 20, 20, 0]
        trange = [0, 50]
        params = {"beta": 0.4, "epsilon": 0.25, "gamma": 0.1}
        t_eval = np.linspace(0, 50, 51)

        ode = ContinuousSEIR()
        ode(inits, trange, N, params, t_eval=t_eval)

        ibm_dt = SEIR(engine=DiscreteTimeEngine(dt=0.5))
        ibm_dt(inits, trange, N, params, reps=20, seed=7, n_points=51)

        ibm_ev = SEIR(engine=EventDrivenEngine())
        ibm_ev(inits, trange, N, params, reps=20, seed=8, n_points=51)

        assert ibm_dt.get_mean()["R"][-1] == pytest.approx(ode.traces["R"][-1], rel=0.08)
        assert ibm_ev.get_mean()["R"][-1] == pytest.approx(ode.traces["R"][-1], rel=0.08)

    def test_parallel_replicates_execution(self):
        model = SIR(engine=DiscreteTimeEngine(dt=1.0))
        model([190, 10, 0], [0, 25], 200, {"beta": 0.4, "gamma": 0.1}, reps=4, n_jobs=2, seed=123)
        assert model.traces["I"].shape[0] == 4
        total = model.traces["S"] + model.traces["I"] + model.traces["R"]
        np.testing.assert_allclose(total, 200.0)


class TestNonExponentialDwellTimes:
    @pytest.mark.parametrize(
        "engine_factory",
        [
            lambda: DiscreteTimeEngine(dt=0.5),
            lambda: EventDrivenEngine(),
        ],
    )
    def test_fixed_dwell_exact_timing(self, engine_factory):
        # Beta = 0 -> no new infections; 20 initial I individuals all recover at exact t = 5.0
        model = SIR(engine=engine_factory(), recovery_dwell=FixedDwell(5.0))
        model([80, 20, 0], [0, 10], 100, {"beta": 0.0, "gamma": 0.2}, seed=1, n_points=21)
        t = model.traces["time"]
        inf = model.traces["I"]
        rem = model.traces["R"]

        assert inf[t < 5.0].min() == 20.0
        assert inf[t >= 5.0].max() == 0.0
        assert rem[t >= 5.0].min() == 20.0

    @pytest.mark.parametrize(
        "engine_factory",
        [
            lambda: DiscreteTimeEngine(dt=0.5),
            lambda: EventDrivenEngine(),
        ],
    )
    def test_gamma_weibull_and_callable_dwell(self, engine_factory):
        m_gamma = SEIR(
            engine=engine_factory(),
            latent_dwell=GammaDwell(mean=3.0, shape=4.0),
            recovery_dwell=WeibullDwell(scale=6.0, shape=2.5),
        )
        m_gamma(
            [180, 10, 10, 0],
            [0, 40],
            200,
            {"beta": 0.4, "epsilon": 0.3, "gamma": 0.15},
            seed=2,
        )
        total = (
            m_gamma.traces["S"]
            + m_gamma.traces["E"]
            + m_gamma.traces["I"]
            + m_gamma.traces["R"]
        )
        np.testing.assert_allclose(total, 200.0)
        assert m_gamma.traces["R"][-1] > 20.0

        # Age-dependent recovery time via CallableDwell
        ages = np.linspace(10.0, 80.0, 100)
        pop = Population.uniform(100, age=ages)
        dwell = CallableDwell(
            lambda idx, t, params, p, rng: 2.0 + 0.05 * p.attributes["age"][idx]
        )
        m_age = SIR(population=pop, engine=engine_factory(), recovery_dwell=dwell)
        m_age([90, 10, 0], [0, 30], params={"beta": 0.35, "gamma": 0.1}, seed=5)
        assert m_age.traces["R"][-1] >= 10.0


class TestEventLogZonesAndSnapshots:
    @pytest.mark.parametrize(
        "engine_factory",
        [
            lambda: DiscreteTimeEngine(dt=0.5),
            lambda: EventDrivenEngine(),
        ],
    )
    def test_transmission_tree_event_log_and_empirical_rt(self, engine_factory):
        pop = Population.from_arrays(zone_ids=["North"] * 100 + ["South"] * 100)
        model = SIR(population=pop, mixing=WellMixed(), engine=engine_factory())
        model(
            {"I": [0, 1, 2, 3, 4]},
            [0, 35],
            params={"beta": 0.4, "gamma": 0.1},
            seed=11,
            record_events=True,
            record_zones=True,
            snapshot_times=[0.0, 10.0, 35.0],
        )

        ev = model.get_event_log()
        assert ev.n_events > 20
        assert len(ev.layers) == ev.n_events
        assert len(ev.zones) == ev.n_events
        assert all(z in ("North", "South") for z in ev.zones)
        assert np.all(ev.infectors >= 0)
        assert np.all(ev.infectors != ev.infectees)

        gi = ev.generation_intervals()
        assert gi.size > 0
        assert np.all(gi >= 0.0)

        centers, rt = model.empirical_rt(window=5.0)
        assert centers.size == rt.size
        valid_rt = rt[~np.isnan(rt)]
        assert valid_rt.size > 0
        # Early Rt should exceed 1.0 when R0 = 4
        assert valid_rt[0] > 1.0

        z_traces = model.get_zone_traces()
        assert set(z_traces.keys()) == {"North", "South"}
        for z_label in ("North", "South"):
            zt = z_traces[z_label]
            np.testing.assert_allclose(zt["S"] + zt["I"] + zt["R"], 100.0)

        traj = model.get_trajectory()
        assert traj.snapshots is not None
        assert set(traj.snapshots.keys()) == {0.0, 10.0, 35.0}
        assert traj.snapshots[0.0].shape == (200,)
        assert int((traj.snapshots[0.0] == 1).sum()) == 5

        pd = pytest.importorskip("pandas")
        ev_df = ev.to_dataframe()
        assert isinstance(ev_df, pd.DataFrame)
        assert len(ev_df) == ev.n_events


class TestIBMInterventions:
    @pytest.mark.parametrize(
        "engine_factory",
        [
            lambda: DiscreteTimeEngine(dt=0.5),
            lambda: EventDrivenEngine(),
        ],
    )
    def test_parameter_and_isolation_interventions_reduce_attack_rate(self, engine_factory):
        params = {"beta": 0.5, "gamma": 0.1}
        base = SIR(engine=engine_factory())
        base([280, 20, 0], [0, 40], 300, params, reps=8, seed=10)

        lockdown = SIR(
            engine=engine_factory(),
            interventions=[ParameterIntervention("beta", start=2.0, end=40.0, factor=0.1)],
        )
        lockdown([280, 20, 0], [0, 40], 300, params, reps=8, seed=10)
        assert lockdown.summary()["attack_rate_mean"] < base.summary()["attack_rate_mean"] * 0.5

        isolated = SIR(
            engine=engine_factory(),
            interventions=[
                IsolationIntervention(
                    infectious_states=("I",), start=0.0, effectiveness=0.95, compliance=1.0
                )
            ],
        )
        isolated([280, 20, 0], [0, 40], 300, params, reps=8, seed=10)
        assert isolated.summary()["attack_rate_mean"] < base.summary()["attack_rate_mean"] * 0.4

    def test_layer_closure_intervention(self):
        # 2 households connected ONLY via a shared school layer
        pop = Population.from_arrays(
            groups={
                "household": [0] * 25 + [1] * 25,
                "school": [0] * 50,
            }
        )
        mix = MultiLayerMixing(
            [
                ("household", GroupMixing("household"), 0.5),
                ("school", GroupMixing("school"), 0.8),
            ]
        )
        # Close school from t=0: household 1 should remain completely uninfected!
        model = SIR(
            population=pop,
            mixing=mix,
            engine=DiscreteTimeEngine(dt=0.5),
            interventions=[LayerIntervention("school", start=0.0, factor=0.0)],
        )
        model({"I": [0, 1, 2]}, [0, 40], params={"beta": 0.6, "gamma": 0.1}, seed=4)
        final_states = model.get_trajectory().final_states
        # Household 1 (indices 25..49) must all still be S (code 0)
        assert np.all(final_states[25:] == 0)

    @pytest.mark.parametrize(
        "engine_factory",
        [
            lambda: DiscreteTimeEngine(dt=0.5),
            lambda: EventDrivenEngine(),
        ],
    )
    def test_pulse_and_continuous_targeted_vaccination(self, engine_factory):
        ages = np.array([70] * 100 + [25] * 100)
        pop = Population.uniform(200, age=ages)

        # Pulse vaccinate 100% of age >= 65 at t = 2.0 (beta = 0 so only vaccination moves S -> R)
        m_pulse = SIR(
            population=pop,
            engine=engine_factory(),
            interventions=[
                VaccinationIntervention(
                    start=2.0,
                    fraction=1.0,
                    efficacy=1.0,
                    filter_fn=lambda p: p.attributes["age"] >= 65,
                )
            ],
        )
        m_pulse([200, 0, 0], [0, 10], params={"beta": 0.0, "gamma": 0.1}, seed=1, n_points=21)
        final = m_pulse.get_trajectory().final_states
        assert np.all(final[:100] == 2)  # age >= 65 moved to R
        assert np.all(final[100:] == 0)  # age 25 untouched

        # Continuous vaccination at high rate over [0, 10)
        m_cont = SIR(
            population=pop,
            engine=engine_factory(),
            interventions=[VaccinationIntervention(start=0.0, end=10.0, rate=0.5, efficacy=1.0)],
        )
        m_cont([200, 0, 0], [0, 10], params={"beta": 0.0, "gamma": 0.1}, seed=2)
        assert m_cont.traces["R"][-1] > 180
