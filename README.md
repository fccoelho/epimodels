
# Epimodels

[![PyPI version](https://badge.fury.io/py/epimodels.svg)](https://badge.fury.io/py/epimodels)
[![Python](https://img.shields.io/pypi/pyversions/epimodels.svg)](https://pypi.org/project/epimodels/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Documentation Status](https://readthedocs.org/projects/epimodels/badge/?version=latest)](https://epimodels.readthedocs.io/en/latest/?badge=latest)
[![GitHub Actions Workflow Status](https://github.com/fccoelho/epimodels/actions/workflows/python-package.yml/badge.svg)](https://github.com/fccoelho/epimodels/actions/workflows/python-package.yml)
[![GitHub stars](https://img.shields.io/github/stars/fccoelho/epimodels.svg?style=social)](https://github.com/fccoelho/epimodels/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/fccoelho/epimodels.svg?style=social)](https://github.com/fccoelho/epimodels/network/members)
[![GitHub issues](https://img.shields.io/github/issues/fccoelho/epimodels.svg)](https://github.com/fccoelho/epimodels/issues)
[![GitHub last commit](https://img.shields.io/github/last-commit/fccoelho/epimodels.svg)](https://github.com/fccoelho/epimodels/commits/master)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-orange.svg)](https://docs.astral.sh/ruff/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://github.com/pre-commit/pre-commit)
[![EpidBot Ready](https://img.shields.io/badge/EpidBot-Ready-brightgreen?style=flat-square&logo=robot&logoColor=white)](https://epidbot.kwar-ai.com.br)

<p align="center">
  <strong>Sponsored by</strong><br>
  <a href="https://kwar-ai.com.br" target="_blank">
    <img src="docs/images/kwar-ai-logo.jpg" alt="Kwar-AI" width="200">
  </a><br>
  <em>AI-powered epidemiological intelligence</em>
</p>

---

**Epimodels** is a Python library for simulating and fitting mathematical epidemic models. It provides deterministic models in both continuous (ODE-based) and discrete (difference equation) time, along with a comprehensive parameter inference framework, symbolic analysis tools, and multiple ODE solver backends.

## Features

- **40 model classes** across continuous, discrete, stochastic (CTMC), network and individual-based families (SIR, SIS, SIRS, SEIR, SEQIAHR, multi-strain, vector-borne, age-structured, and more)
- **Model registry** -- `get_model("SIR", family="continuous")`, string-based lookup across all families
- **Model fitting** -- parameter estimation from observed data with 7 loss functions and 4 optimizers, plus a one-call `model.fit(...)` sugar API
- **Bayesian inference** -- DE-MCMC posterior sampling with normal/Poisson/negative-binomial observation models
- **Uncertainty ensembles** -- run many simulations with sampled parameters and get quantile bands
- **Intervention scenarios** -- time-bounded parameter changes (lockdowns, vaccination) with scenario comparison
- **Rt estimation** -- Cori/EpiEstim-style time-varying reproduction number from incidence data
- **SDE models** -- stochastic differential equation versions of any continuous model (JAX backend)
- **Network models** -- event-driven SIR/SIS on networkx graphs, adjacency dicts or matrices
- **Individual-based models** -- explicit-individual SIR/SIS/SIRS/SEIR/SEQIAHR on synthetic populations, with age contact matrices, dual engines (vectorized discrete-time & exact event-driven), spatial mixing, transmission trees and targeted interventions
- **Model serialization** -- save/load model specs (and traces) to JSON/YAML
- **Symbolic analysis** -- R0 computation, equilibrium finding, stability analysis, sensitivity analysis
- **Multiple solvers** -- scipy (CPU) and diffrax/JAX (GPU) backends with a unified interface
- **Phase space tools** -- time delay embedding, mutual information, phase portraits
- **Mermaid diagrams** -- auto-generated compartment flow diagrams for every model

## Installation

```bash
pip install epimodels
```

Optional extras:

```bash
pip install epimodels[plot]       # matplotlib plotting
pip install epimodels[dataframe]  # pandas DataFrame support
pip install epimodels[jax]        # diffrax/JAX GPU solvers and SDEs
pip install epimodels[network]    # network models (networkx)
pip install epimodels[yaml]       # YAML model files
```

## Getting Started

### Simulation

```python
from epimodels.continuous.models import SIR

model = SIR()
model([1000, 1, 0], [0, 50], 1001, {'beta': 2, 'gamma': .1})
model.plot_traces()
print(f"R0 = {model.R0}")
print(model.summary())
```

<p align="center">
  <img src="docs/_static/cSIR.png" alt="Continuous SIR simulation" width="580"><br>
  <em>Continuous SIR compartment trajectories (S, I, R) from <code>model.plot_traces()</code>.</em>
</p>

### Parameter Fitting

```python
from epimodels.continuous.models import SIR
from epimodels.fitting import fit_model, Dataset

model = SIR()
dataset = Dataset()
dataset.add_series("I", times=[0, 1, 2, 3, 5, 7, 10], values=[1, 3, 8, 20, 50, 80, 60])

result = fit_model(
    model,
    dataset,
    params={"beta": (0.1, 5.0), "gamma": (0.01, 1.0)},
    initial_conditions=[1000, 1, 0],
    time_range=[0, 10],
)
print(result.best_params)
print(result.fitted_model.summary())
```

<p align="center">
  <img src="docs/_static/fitting_sir.png" alt="SIR parameter fitting (MLE)" width="580"><br>
  <em>Maximum-likelihood fit of an SIR model to noisy observed incidence data.</em>
</p>

### Symbolic Analysis

```python
from epimodels.validation import SymbolicModel

sym = SymbolicModel()
sym.add_parameter("beta", positive=True, real=True)
sym.add_parameter("gamma", positive=True, real=True)
sym.add_variable("S", positive=True)
sym.add_variable("I", positive=True)
sym.add_variable("R", positive=True)
sym.set_total_population("N")

sym.define_ode("S", "-beta*S*I/N")
sym.define_ode("I", "beta*S*I/N - gamma*I")
sym.define_ode("R", "gamma*I")

R0 = sym.compute_R0_next_generation()
print(f"R0 = {R0}")
```

## Available Models

### Continuous (ODE)

| Model | Compartments | Key Features |
|-------|-------------|--------------|
| `SIR` | S, I, R | Classic susceptible-infectious-removed |
| `SIS` | S, I | No immunity, reinfection |
| `SIRS` | S, I, R | Waning immunity |
| `SEIR` | S, E, I, R | Latent period |
| `SEQIAHR` | S, E, I, A, H, R, C, D | COVID-like with quarantine, hospitalization |
| `Dengue4Strain` | 49 compartments | 4-strain dengue with cross-immunity |
| `SIRSEI` | 7 compartments | Malaria vector-host with climate forcing |
| `SIRSEIData` | 7 compartments | Malaria with real climate data |
| `SEIRS_SEI` | 7 compartments | Vector-borne with deforestation/fire effects |
| `SIR2Strain` | 10 compartments | Two-strain SIR with cross-immunity |
| `SIR1D` | S, I | 1D reduced SIR (beta/gamma tracking) |
| `SISLogistic` | S, I | SIS with logistic population growth |
| `SIRSNonAutonomous` | S, I, R | Time-dependent parameters (callables) |
| `NeipelHeterogeneousSIR` | I, tau | Heterogeneous susceptibility |
| `EbolaSEIHFRV` | S, E, I, H, F, R, V | Ebola with hospital/funeral transmission and ring vaccination |
| `AgeStructuredSEIR` | M, S, E, I, R per age group | Age-structured SEIR with ageing, vaccination and contact matrices |

### Discrete (Difference Equations)

| Model | Compartments | Key Features |
|-------|-------------|--------------|
| `SIR` | S, I, R | Classic discrete SIR |
| `SIS` | S, I | No immunity |
| `SIRS` | S, I, R | Waning immunity |
| `SEIR` | S, E, I, R | Latent period |
| `SEIS` | S, E, I | Exposed, no immunity |
| `SIpRpS` | S, I, R | Partial immunity |
| `SIpR` | S, I, R | Secondary infections from recovered |
| `SEIpRpS` | S, E, I, R | Exposed + partial immunity |
| `SEIpR` | S, E, I, R | Exposed + secondary infections from R |
| `Influenza` | 20 compartments | Age-structured (4 groups) |
| `SEQIAHR` | S, E, I, A, H, R, C, D | COVID-like discrete version |

### Individual-Based (explicit individuals)

Simulate every person explicitly, coupled to synthetic populations over real
geographic spaces. Any `Population` × `MixingModel` × engine combination
works with all built-in models:

| Model | Compartments | Key Features |
|-------|-------------|--------------|
| `SIR` | S, I, R | Individual-based SIR |
| `SIS` | S, I | Infection can become endemic |
| `SIRS` | S, I, R | Waning immunity |
| `SEIR` | S, E, I, R | Latent period |
| `SEQIAHR` | S, E, I, A, H, R, C, D | Quarantine, hospitalization, cumulative counters |

## Solvers

Epimodels supports multiple ODE solvers through a unified interface. You can choose between **scipy** (CPU-only) and **diffrax** (JAX-accelerated with GPU support) backends.

### Available Solvers

| Backend | Class | Methods | Best For |
|---------|-------|---------|----------|
| scipy | `ScipySolver` | RK45, RK23, DOP853, Radau, BDF, LSODA | General use, CPU-bound |
| diffrax | `DiffraxSolver` | Tsit5, Dopri5, Dopri8, Euler, Heun, Midpoint, Ralston | GPU acceleration, batch simulations |

### Usage Examples

```python
from epimodels.continuous import SIR
from epimodels.solvers import ScipySolver, DiffraxSolver

# Default scipy solver (RK45)
model = SIR()
model([999, 1, 0], [0, 100], 1000, {'beta': 0.3, 'gamma': 0.1})

# Explicit scipy solver with specific method
solver = ScipySolver(method='LSODA')
model = SIR()
model([999, 1, 0], [0, 100], 1000, {'beta': 0.3, 'gamma': 0.1}, solver=solver)

# JAX-accelerated solver (requires: pip install diffrax jax)
solver = DiffraxSolver(solver='Tsit5', rtol=1e-6, atol=1e-9)
model = SIR()
model([999, 1, 0], [0, 100], 1000, {'beta': 0.3, 'gamma': 0.1}, solver=solver)
```

### When to Use Each Solver

| Scenario | Recommended Solver | Reason |
|----------|-------------------|--------|
| General use | `ScipySolver('LSODA')` | Fast, handles stiffness automatically |
| High accuracy needed | `ScipySolver('DOP853')` | 8th order method |
| Stiff systems | `ScipySolver('BDF')` or `ScipySolver('Radau')` | Implicit methods |
| Batch simulations | `DiffraxSolver('Tsit5')` | GPU parallelization |
| Parameter sweeps | `DiffraxSolver` | JAX JIT compilation |
| Quick prototyping | Default (RK45) | Robust and reliable |

### Installing Diffrax

For GPU acceleration, install the JAX backend:

```bash
# CPU only
pip install diffrax jax

# GPU (CUDA 12)
pip install diffrax "jax[cuda12]"
```

## Model Fitting

The `epimodels.fitting` module provides parameter estimation from observed epidemiological data.

### Loss Functions

| Loss Function | Best For |
|---------------|----------|
| `SumOfSquaredErrors` | General purpose |
| `WeightedSSE` | Variable importance weighting |
| `PoissonLikelihood` | Count data |
| `NegativeBinomialLikelihood` | Overdispersed count data |
| `NormalLikelihood` | Continuous data with noise |
| `HuberLoss` | Robust to outliers |
| `CustomLoss` | User-defined objectives |

### Optimizers

| Optimizer | Methods | Notes |
|-----------|---------|-------|
| `ScipyOptimizer` | L-BFGS-B, BFGS, Nelder-Mead, Powell, CG, differential_evolution | CPU, most methods |
| `JAXOptimizer` | Adam, SGD, RMSprop | GPU-accelerated |
| `NevergradOptimizer` | Derivative-free | No gradients needed |
| `MultiStartOptimizer` | Multi-start wrapper | Avoids local minima |

## Related Libraries

- For stochastic epidemic models check [EpiStochModels](https://github.com/fccoelho/EpiStochModels).
- For geo-referenced metapopulation and network epidemic simulations check [Epigrass](https://github.com/fccoelho/epigrass).

### Model Registry

Look up models by name across the continuous, discrete and stochastic families:

```python
from epimodels import get_model, list_models

SIR = get_model("SIR", family="continuous")
model = SIR()
print(list_models())
```

Custom models can be registered with the `@register_model` decorator from `epimodels.registry`.

### Intervention Scenarios

```python
from epimodels.continuous import SIR
from epimodels.interventions import Intervention, Scenario, ScenarioComparison

model = SIR()
base = Scenario("baseline", model, params={"beta": 2.0, "gamma": 0.5},
                initial_conditions=[999, 1, 0], trange=[0, 100], totpop=1000)
lockdown = Scenario("lockdown", model, params={"beta": 2.0, "gamma": 0.5},
                    initial_conditions=[999, 1, 0], trange=[0, 100], totpop=1000,
                    interventions=[Intervention("beta", start=10, end=40, factor=0.4)])

cmp = ScenarioComparison(base, [lockdown]).run()
print(cmp.peak("I"))
cmp.plot("I")
```

<p align="center">
  <img src="docs/_static/scenarios_interventions.png" alt="Intervention scenario comparison" width="580"><br>
  <em>Scenario comparison showing peak flattening under lockdown and vaccination interventions.</em>
</p>

### Uncertainty Ensembles

```python
from epimodels.continuous import SIR
from epimodels.ensembles import simulate_ensemble

model = SIR()
rng = np.random.default_rng(0)
ensemble = simulate_ensemble(
    model, n_sims=200,
    param_sampler=lambda: {"beta": rng.uniform(1.5, 2.5), "gamma": 0.5},
    initial_conditions=[999, 1, 0], trange=[0, 100], totpop=1000,
)
ensemble.quantiles([0.025, 0.5, 0.975])
ensemble.plot_band("I")
```

<p align="center">
  <img src="docs/_static/scenarios_ensemble.png" alt="Uncertainty ensemble band" width="580"><br>
  <em>Ensemble median trajectory with 95% quantile band across 200 parameter draws.</em>
</p>

### Bayesian Inference

```python
# ... or simply, using the sugar API:
result = model.fit(
    {"I": observed_I}, times=times,
    params_to_fit={"beta": (0.1, 5.0), "gamma": (0.01, 1.0)},
    total_population=10000,
    method="bayes", likelihood="poisson",
)
print(result.summary())
```

<p align="center">
  <img src="docs/_static/bayes_posterior.png" alt="Bayesian DE-MCMC posterior trace and density" width="720"><br>
  <em>DE-MCMC posterior trace plots and marginal densities from <code>result.trace_plot()</code>.</em>
</p>

### Rt Estimation

Model-free, real-time reproduction number estimation from incidence data
(Cori et al. 2013, the EpiEstim method):

```python
from epimodels.rt import estimate_rt

result = estimate_rt(incidence, window=7, si_mean=4.0, si_sd=2.0)
print(result.rt_mean)   # posterior mean Rt per window
result.plot()           # Rt with 95% credible band
```

<p align="center">
  <img src="docs/_static/rt_sir_validation.png" alt="Time-varying reproduction number Rt" width="580"><br>
  <em>Estimated time-varying reproduction number R<sub>t</sub> with 95% credible interval.</em>
</p>

### Stochastic Differential Equations

Add demographic (square-root) noise to any continuous model via diffrax/JAX
(`pip install epimodels[jax]`):

```python
from epimodels.sde import SDEModel

sde = SDEModel(SIR())
sde([999, 1, 0], [0, 100], 1000, {"beta": 2.0, "gamma": 0.5},
    n_sims=50, seed=42)
sde.get_quantiles(0.95)
sde.plot_traces("I")
```

<p align="center">
  <img src="docs/_static/sde_traces.png" alt="SDE stochastic trajectories" width="580"><br>
  <em>Stochastic differential equation (SDE) replicate trajectories and ensemble mean.</em>
</p>

### Network Models

Event-driven SIR/SIS on contact networks (`pip install epimodels[network]`).
Accepts networkx graphs, adjacency dicts or adjacency matrices:

```python
import networkx as nx
from epimodels.network import NetworkSIR

G = nx.barabasi_albert_graph(1000, 3, seed=0)
model = NetworkSIR(G)
model(5, [0, 50], {"beta": 0.3, "gamma": 0.1}, n_sims=20, seed=0)
print(model.final_size().mean())   # mean attack rate
model.plot_traces("I")
```

<p align="center">
  <img src="docs/_static/network_sir.png" alt="Network SIR simulation" width="580"><br>
  <em>Event-driven SIR trajectories on a Barabási–Albert contact network.</em>
</p>

### Individual-Based Models

Explicit-individual epidemic simulation with synthetic populations, spatial
mixing and transmission trees. Two engines are interchangeable: a vectorized
discrete-time stepper and an exact event-driven (Gillespie) simulator:

```python
import numpy as np
from epimodels.ibm import (
    SIR, Population, MultiLayerMixing, GroupMixing, SpatialKernelMixing,
    DiscreteTimeEngine, LayerIntervention,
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

model = SIR(population=pop, mixing=mixing,
            engine=DiscreteTimeEngine(dt=0.5),
            interventions=[LayerIntervention("household", start=10, end=30, factor=0.5)])
model({"I": [0, 1, 2]}, [0, 60], params={"beta": 0.6, "gamma": 0.1},
      reps=10, seed=42, record_events=True, record_zones=True)

model.summary()["attack_rate_mean"]
model.get_zone_traces()["A"]["I"]        # per-zone prevalence
times, rt = model.empirical_rt(window=5) # Rt from the transmission tree
model.plot_traces("I")
```

<p align="center">
  <img src="docs/_static/ibm_multilayer.png" alt="Individual-based SIR with multi-layer mixing and per-zone waves" width="760"><br>
  <em>Multi-layer IBM simulation: ensemble 95% credible band with household intervention window (left) and per-zone epidemic waves (right).</em>
</p>

#### Age-structured transmission on synthpop_br populations

Person-level simulation on synthetic populations parameterized by
[synthpop_br](https://github.com/Mosqlimate-project/synthetic-pop): every
individual carries an age, a household, a census tract and coordinates, and
contact rates follow an age-group contact matrix built from the actual
demography:

```python
from epimodels.ibm import AgeStructuredSIR, EventDrivenEngine, Population

population = Population.from_synthpop("oiapoque.gpkg")
model = AgeStructuredSIR(population=population, engine=EventDrivenEngine())
beta = model.scale_beta_for_r0(1.8, gamma=0.2)
model({"I": [0, 1, 2]}, [0, 120], params={"beta": beta, "gamma": 0.2},
      record_events=True, seed=42)
model.summary()
```

See the [IBM age-structured example notebook](docs/Examples/IBM_Age_Structured_SynthPop.ipynb)
for the full walkthrough — from generating the synthetic population to
age-targeted vaccination and per-zone outputs.

### Saving and Loading Models

```python
from epimodels.io import save_model, load_model

model.simulate([1000, 1, 0], [0, 50], 1001, {"beta": 2, "gamma": 0.1})
save_model(model, "sir_run.json", include_traces=True)
clone = load_model("sir_run.json")   # registry-based reconstruction
```

## Documentation

Full documentation is available at [epimodels.readthedocs.io](https://epimodels.readthedocs.io).

## Key Methodological References

The models and algorithms implemented in this library are described in the
following works (full bibliography in the [docs/references.rst](docs/references.rst)
documentation page):

- **SIR / SIS / SEIR / SIRS models** — Kermack & McKendrick (1927), [doi:10.1098/rspa.1927.0118](https://doi.org/10.1098/rspa.1927.0118); Anderson & May (1991), *Infectious Diseases of Humans* (Oxford University Press); [Compartmental models in epidemiology (Wikipedia)](https://en.wikipedia.org/wiki/Compartmental_models_in_epidemiology)
- **Discrete-time models** — Finkenstädt & Grenfell (2000), [doi:10.1111/1467-9876.00187](https://doi.org/10.1111/1467-9876.00187)
- **Multi-strain dengue models** (`Dengue4Strain`, `SIR2Strain`) — Bartley, Donnelly & Garnett (2002), [doi:10.1016/S0035-9203(02)90371-8](https://doi.org/10.1016/S0035-9203(02)90371-8); Aguiar et al. (2011), [doi:10.1016/j.jtbi.2011.08.043](https://doi.org/10.1016/j.jtbi.2011.08.043)
- **Climate-forced vector-borne models** (`SIRSEI`, `SEIRS_SEI`) — Parham & Michael (2010), [doi:10.1289/ehp.0901256](https://doi.org/10.1289/ehp.0901256)
- **SEQIAHR COVID-19 model** — Nana-Kyere et al. (2022), [doi:10.1155/2022/9491847](https://doi.org/10.1155/2022/9491847)
- **Heterogeneous susceptibility SIR** (`NeipelHeterogeneousSIR`) — Neipel et al. (2020), [doi:10.1371/journal.pone.0239678](https://doi.org/10.1371/journal.pone.0239678)
- **Ebola model with ring vaccination** (`EbolaSEIHFRV`) — Legrand et al. (2007), [doi:10.1017/S0950268806007217](https://doi.org/10.1017/S0950268806007217); Henao-Restrepo et al. (2017), [doi:10.1016/S0140-6736(16)32621-6](https://doi.org/10.1016/S0140-6736(16)32621-6)
- **Stochastic CTMC models / Gillespie SSA** — Gillespie (1976), [doi:10.1016/0021-9991(76)90041-3](https://doi.org/10.1016/0021-9991(76)90041-3); Gillespie (1977), [doi:10.1021/j100540a008](https://doi.org/10.1021/j100540a008); Allen (2017), [doi:10.1016/j.idm.2017.03.001](https://doi.org/10.1016/j.idm.2017.03.001)
- **R0 (next-generation matrix) and sensitivity analysis** — Diekmann, Heesterbeek & Metz (1990), [doi:10.1007/BF00178324](https://doi.org/10.1007/BF00178324); van den Driessche & Watmough (2002), [doi:10.1016/S0025-5564(02)00108-6](https://doi.org/10.1016/S0025-5564(02)00108-6); Chitnis et al. (2008), [doi:10.1007/s11538-008-9299-0](https://doi.org/10.1007/s11538-008-9299-0)
- **Parameter fitting** — King et al. (2015), [doi:10.1098/rspb.2015.0347](https://doi.org/10.1098/rspb.2015.0347); Huber (1964), [doi:10.1214/aoms/1177703732](https://doi.org/10.1214/aoms/1177703732); Byrd et al. (1995) (L-BFGS-B), [doi:10.1137/0916069](https://doi.org/10.1137/0916069); Kingma & Ba (2015) (Adam); Raue et al. (2009) (profile likelihood), [doi:10.1093/bioinformatics/btp358](https://doi.org/10.1093/bioinformatics/btp358)
- **Phase space analysis** — Takens (1981), [doi:10.1007/BFb0091924](https://doi.org/10.1007/BFb0091924); Fraser & Swinney (1986), [doi:10.1103/PhysRevA.33.1134](https://doi.org/10.1103/PhysRevA.33.1134); Cao (1997), [doi:10.1016/S0167-2789(97)00118-8](https://doi.org/10.1016/S0167-2789(97)00118-8)
- **ODE solvers** — Dormand & Prince (1980) (RK45), [doi:10.1016/0771-050X(80)90013-3](https://doi.org/10.1016/0771-050X(80)90013-3); Tsitouras (2011) (Tsit5), [doi:10.1016/j.apnum.2010.09.005](https://doi.org/10.1016/j.apnum.2010.09.005); Hairer, Nørsett & Wanner (1993, 1996); Petzold (1983) (LSODA), [doi:10.1137/0904010](https://doi.org/10.1137/0904010)

## License

MIT License - see [LICENSE.txt](LICENSE.txt) for details.
