"""
Generate the figures used by the Sphinx documentation.

Run from the repository root:

    python docs/generate_plots.py

Every figure is produced by executing (essentially verbatim) the example
code shown in the corresponding documentation page, so the images always
match what readers will reproduce.
"""

import pathlib
import sys

# Make the repository root importable regardless of invocation directory.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STATIC_DIR = pathlib.Path(__file__).parent / "_static"
STATIC_DIR.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 130,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def save(fig_or_ax, name: str) -> None:
    if isinstance(fig_or_ax, np.ndarray):  # array of axes from plt.subplots
        fig_or_ax = fig_or_ax.ravel()[0].figure
    fig = getattr(fig_or_ax, "figure", fig_or_ax)
    path = STATIC_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path.name}")


def scenarios_interventions() -> None:
    """docs/scenarios.rst — intervention comparison."""
    from epimodels.continuous import SIR
    from epimodels.interventions import Intervention, Scenario, ScenarioComparison

    model = SIR()
    params = {"beta": 0.4, "gamma": 0.2}  # R0 = 2
    common = dict(params=params, initial_conditions=[995, 5, 0],
                  trange=[0, 120], totpop=1000)

    baseline = Scenario("baseline", model, **common)
    lockdown = Scenario(
        "lockdown", model,
        interventions=[
            # 60% contact reduction between days 20 and 60
            Intervention("beta", start=20, end=60, factor=0.4),
        ],
        **common,
    )
    vaccination = Scenario(
        "vaccination", model,
        interventions=[
            # permanent 50% transmission reduction from day 20,
            # plus a temporary recovery boost
            Intervention("beta", start=20, factor=0.5),
            Intervention("gamma", start=20, end=90, new_value=0.4),
        ],
        **common,
    )

    cmp = ScenarioComparison(baseline, [lockdown, vaccination]).run()
    ax = cmp.plot("I", linewidth=2)
    ax.set_ylabel("Infectious individuals")
    ax.set_title("Scenario comparison")
    save(ax, "scenarios_interventions.png")


def scenarios_ensemble() -> None:
    """docs/scenarios.rst — uncertainty ensemble."""
    from epimodels.continuous import SIR
    from epimodels.ensembles import simulate_ensemble

    model = SIR()
    rng = np.random.default_rng(0)

    ensemble = simulate_ensemble(
        model,
        n_sims=200,
        param_sampler=lambda: {
            "beta": rng.uniform(0.3, 0.6),
            "gamma": 0.2,
        },
        initial_conditions=[995, 5, 0],
        trange=[0, 120],
        totpop=1000,
    )
    ax = ensemble.plot_band("I", color="tab:red")
    ax.set_ylabel("Infectious individuals")
    save(ax, "scenarios_ensemble.png")


def rt_validation() -> None:
    """docs/rt.rst — Rt estimated from a simulated SIR epidemic."""
    from epimodels.continuous import SIR
    from epimodels.rt import estimate_rt

    model = SIR()
    t_eval = np.arange(0, 80)
    model([995, 5, 0], [0, 80], 1000, {"beta": 0.4, "gamma": 0.2}, t_eval=t_eval)

    incidence = np.maximum(-np.diff(model.traces["S"]), 0)  # daily new cases
    result = estimate_rt(incidence, window=14, si_mean=5.0, si_sd=2.0)

    ax = result.plot()
    ax.set_ylim(bottom=0)
    save(ax, "rt_sir_validation.png")


def sde_traces() -> None:
    """docs/sde.rst — stochastic trajectories."""
    from epimodels.continuous import SIR
    from epimodels.sde import SDEModel

    sde = SDEModel(SIR())
    sde(
        [990, 10, 0], [0, 100], 1000,
        {"beta": 0.5, "gamma": 0.25},
        n_sims=50,
        seed=42,
    )
    ax = sde.plot_traces("I")
    ax.set_ylabel("Infectious individuals")
    save(ax, "sde_traces.png")


def network_sir() -> None:
    """docs/network.rst — SIR on a scale-free network."""
    import networkx as nx

    from epimodels.network import NetworkSIR

    G = nx.barabasi_albert_graph(1000, 3, seed=0)
    model = NetworkSIR(G)
    model(5, [0, 50], {"beta": 0.3, "gamma": 0.1}, n_sims=20, seed=0)

    ax = model.plot_traces("I")
    ax.set_ylabel("Infectious nodes")
    save(ax, "network_sir.png")


def bayes_posterior() -> None:
    """docs/bayes.rst — posterior trace and density."""
    from epimodels.continuous import SIR
    from epimodels.fitting import Dataset, ParameterSpec
    from epimodels.fitting.bayes import fit_model_bayesian

    # Synthetic "observed" data with known parameters (beta=2, gamma=0.5)
    truth = SIR()
    t_eval = np.linspace(0, 20, 21)
    truth([999, 1, 0], [0, 20], 1000, {"beta": 2.0, "gamma": 0.5}, t_eval=t_eval)

    model = SIR()
    dataset = Dataset(model).register(
        name="cases",
        values=truth.traces["I"],
        times=t_eval,
        state_variable="I",
    )

    result = fit_model_bayesian(
        model,
        dataset,
        parameters_to_fit=[
            ParameterSpec("beta", bounds=(0.1, 5.0)),
            ParameterSpec("gamma", bounds=(0.01, 1.0)),
        ],
        total_population=1000,
        likelihood="normal",
        sigma=10.0,
        num_samples=500,
        num_warmup=300,
        seed=0,
    )
    save(result.trace_plot(), "bayes_posterior.png")


def continuous_sir() -> None:
    """docs/geting_started.rst & README.md — continuous SIR simulation."""
    from epimodels.continuous.models import SIR

    fig, ax = plt.subplots(figsize=(7, 4.2))
    model = SIR()
    t_eval = np.linspace(0, 50, 501)
    model([1000, 1, 0], [0, 50], 1001, {"beta": 2, "gamma": 0.1}, t_eval=t_eval)
    model.plot_traces()
    ax.set_xlabel("Time")
    ax.set_ylabel("Individuals")
    ax.set_title(f"Continuous SIR simulation ($R_0 = {model.R0:.1f}$)")
    save(fig, "cSIR.png")


def discrete_sir() -> None:
    """docs/geting_started.rst — discrete SIR simulation."""
    from epimodels.discrete.models import SIR

    fig, ax = plt.subplots(figsize=(7, 4.2))
    model = SIR()
    model([1000, 1, 0], [0, 50], 1001, {"beta": 2, "gamma": 1})
    model.plot_traces()
    ax.set_xlabel("Time step")
    ax.set_ylabel("Individuals")
    ax.set_title("Discrete SIR simulation")
    save(fig, "dSIR.png")


def fitting_sir() -> None:
    """README.md — parameter fitting to noisy incidence data."""
    from epimodels.continuous.models import SIR
    from epimodels.fitting import fit_model

    # Synthetic noisy observations generated from SIR(beta=0.6, gamma=0.15)
    truth = SIR()
    t_obs = np.linspace(0, 30, 16)
    truth([995, 5, 0], [0, 30], 1000, {"beta": 0.6, "gamma": 0.15}, t_eval=t_obs)
    rng = np.random.default_rng(42)
    obs_I = np.maximum(0.0, truth.traces["I"] + rng.normal(0, 8.0, size=len(t_obs)))
    obs_I[0] = 5.0

    model = SIR()
    result = fit_model(
        model,
        data={"I": obs_I},
        times=t_obs,
        params_to_fit={"beta": (0.1, 3.0), "gamma": (0.01, 1.0)},
        total_population=1000,
    )

    fitted = result.fitted_model
    beta_hat = result.best_params["beta"]
    gamma_hat = result.best_params["gamma"]
    t_dense = np.linspace(0, 30, 301)
    fitted([995, 5, 0], [0, 30], 1000, result.best_params, t_eval=t_dense)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.scatter(t_obs, obs_I, color="tab:red", zorder=3, label="Observed I")
    ax.plot(
        fitted.traces["time"],
        fitted.traces["I"],
        color="tab:blue",
        linewidth=2.2,
        label=rf"Fitted I ($\hat{{\beta}}={beta_hat:.2f}$, $\hat{{\gamma}}={gamma_hat:.2f}$)",
    )
    ax.set_xlabel("Time")
    ax.set_ylabel("Infectious individuals")
    ax.set_title("SIR parameter fitting (MLE)")
    ax.legend()
    save(fig, "fitting_sir.png")


def ibm_multilayer() -> None:
    """README.md — individual-based SIR with multi-layer mixing & zone traces."""
    from epimodels.ibm import (
        SIR,
        DiscreteTimeEngine,
        GroupMixing,
        LayerIntervention,
        MultiLayerMixing,
        Population,
        SpatialKernelMixing,
    )

    rng = np.random.default_rng(0)
    pop = Population.from_arrays(
        attributes={"age": rng.integers(0, 90, size=2000)},
        groups={"household": np.repeat(np.arange(500), 4)},
        coordinates=rng.uniform(0, 10, size=(2000, 2)),
        zone_ids=np.repeat(["A", "B", "C", "D"], 500),
    )
    mixing = MultiLayerMixing([
        ("household", GroupMixing("household"), 0.6),
        ("spatial", SpatialKernelMixing(scale=2.0, use_zones=True), 0.4),
    ])

    model = SIR(
        population=pop,
        mixing=mixing,
        engine=DiscreteTimeEngine(dt=0.5),
        interventions=[LayerIntervention("household", start=10, end=30, factor=0.5)],
    )
    model(
        {"I": [0, 1, 2]},
        [0, 60],
        params={"beta": 0.6, "gamma": 0.1},
        reps=10,
        seed=42,
        record_events=True,
        record_zones=True,
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    model.plot_traces(["I"], show_reps=True, alpha=0.25, ax=ax1)
    ax1.axvspan(10, 30, color="tab:orange", alpha=0.12, label="Household intervention")
    ax1.set_ylabel("Infectious individuals")
    ax1.set_title("IBM ensemble (10 replicates, 95% CI)")
    ax1.legend(loc="upper right")

    zone_traces = model.get_zone_traces()
    t = model.traces["time"]
    for zone in ["A", "B", "C", "D"]:
        series = zone_traces[zone]["I"]
        mean_series = series.mean(axis=0) if series.ndim > 1 else series
        ax2.plot(t, mean_series, linewidth=2, label=f"Zone {zone}")
    ax2.axvspan(10, 30, color="tab:orange", alpha=0.12)
    ax2.set_xlabel("Time")
    ax2.set_ylabel("Mean infectious individuals")
    ax2.set_title("Per-zone epidemic waves")
    ax2.legend()

    save(fig, "ibm_multilayer.png")


if __name__ == "__main__":
    print("Generating documentation figures...")
    generators = {
        "continuous_sir": continuous_sir,
        "discrete_sir": discrete_sir,
        "fitting_sir": fitting_sir,
        "scenarios_interventions": scenarios_interventions,
        "scenarios_ensemble": scenarios_ensemble,
        "rt_validation": rt_validation,
        "sde_traces": sde_traces,
        "network_sir": network_sir,
        "bayes_posterior": bayes_posterior,
        "ibm_multilayer": ibm_multilayer,
    }
    selected = sys.argv[1:] if len(sys.argv) > 1 else list(generators.keys())
    for name in selected:
        if name not in generators:
            raise SystemExit(f"Unknown figure {name!r}. Options: {', '.join(generators)}")
        try:
            generators[name]()
        except ImportError as exc:
            print(f"  skipped {name} (missing optional dependency: {exc})")
    print("Done.")
