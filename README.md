# EffectivePopulationSize.jl

Lightweight, MIT-licensed Julia package for pluggable Effective Population Size ($N_e$), multivariate adaptive potential, and coupled eco-evolutionary resilience modelling in the `ecorecipes` ecosystem.

## Overview

Effective population size is not a single number: variance ($N_{e,V}$), inbreeding ($N_{e,I}$), coalescent ($N_{e,C}$), mutation ($N_{e,\mu}$), eigenvalue ($N_{e,\lambda}$), and additive-variance ($N_{e,AV}$) effective sizes coincide only in an idealised Wright–Fisher population. `EffectivePopulationSize.jl` extends the pluggable `EcologicalInterfaces.jl` (`v0.1.1`) vocabulary so demographic, population-genetic, quantitative-genetic, and eco-evolutionary models can dispatch explicitly on the operational definition appropriate to the mechanism and timescale of interest.

### Key Capabilities

- **Population-genetic estimators (`src/popgen.jl`)**:
  - Temporal allele-frequency variance $N_{e,V}$ (`TemporalAlleleSample`, `temporal_ne`, `ne_ci`): Waples (1989) Plan I and Plan II sampling-corrected Nei & Tajima (1981) $F_c$, Pollak (1983) $F_k$, and Jorde & Ryman (2007) unbiased $F_s$ with chi-squared confidence intervals.
  - Single-sample linkage disequilibrium $N_e$ (`GenotypeMatrix`, `ld_ne`, `LinkageDisequilibriumEffectiveSize`): Hill (1981) / Waples (2006) / Waples & Do (2008) finite-sample bias-corrected Burrows' composite $\hat{r}^2$ for random mating and monogamy, with locus-level jackknife and parametric confidence intervals.
  - Inbreeding and genomic relatedness $N_{e,I}$ (`PedigreeData`, `pedigree_kinship`, `pedigree_inbreeding`, `inbreeding_rate`, `vanraden_grm`, `genomic_inbreeding`, `rohs_inbreeding`), plus classical demographic/breeding corrections (`wright_fisher_ne`, `sex_ratio_ne`, `family_size_variance_ne`, `crow_denniston_ne`).
  - Coalescent and site-frequency-spectrum diversity (`SiteFrequencySpectrum`, `watterson_theta`, `nucleotide_diversity`, `tajima_d`, `fu_li_diagnostics`, `sfs_summary`) wired to `CoalescentEffectiveSize` and `MutationEffectiveSize`.
- **Temporal bottlenecks and spatial structure (`src/structured.jl`)**:
  - Exact multi-generation neutral variance retention $Q_T = \prod_t (1 - 1/(2 N_e(t)))$ versus harmonic-mean approximation, calendar-time conversion via generation length (`bottleneck_ne`, `bottleneck_calendar_retention`).
  - Geographically subdivided populations (`StructuredPopulationSpec`): exact Hössjer–Laikre–Ryman (2016) transition-matrix `eigenvalue_ne` (`:global` vs `:local` scope), quasi-stationary $F_{ST}$, and Wright–Maruyama / Whitlock–Barton (1997) `metapopulation_ne`.
- **Quantitative genetics and adaptive potential (`src/adaptive_potential.jl`)**:
  - Positive-semidefinite additive genetic covariance validation (`GeneticCovarianceSpec`), multivariate `lande_response`, and Hansen & Houle (2008) `evolvability`, `conditional_evolvability`, `autonomy`, `integration`, `respondability`, `mean_evolvability`, and `g_matrix_orientation`.
  - Environment-specific directional adaptive variance $A(E) = \boldsymbol{\beta}(E)^\top \mathbf{G}(E) \boldsymbol{\beta}(E)$, additive-variance retention $N_{e,AV}$, and the exploratory proposed directional effective size $N_{e,\mathrm{adapt}}(E)$ with explicit edge-case handling and bootstrap uncertainty (`adaptive_potential_summary`).
- **Coupled eco-evolutionary moving-optimum model and resilience (`src/eco_evo_model.jl`)**:
  - Continuous-time RK4 solver (`simulate_eco_evo`), analytical steady-state benchmarks (`steady_state_lag`, `long_term_growth_rate`, `critical_speed`), and finite-$N$ stochastic individual-level birth–death / Wright–Fisher simulator (`simulate_stochastic_rescue`) paired via Common Random Numbers with a matched non-evolving counterfactual.
  - Pluggable `EcologicalInterfaces.evaluate_resilience` endpoints (`CriticalSpeedResilience`, `PersistenceResilience`, `EvolutionaryRescueResilience`, `RecoveryDebtResilience`) and decision-adapter verbs (`with_parameters`, `apply_action`, `simulate`, `outcome`).
- **Weak-dependency ecosystem bridges (`ext/`)**:
  - `MatrixProjectionModels.jl`: Hill (1972) / Caswell (2011) / Waples, Do & Chopelet (2011) overlapping-generation cohort LRS variance and demographic $N_e$.
  - `IntegralProjectionModels.jl`: continuous-stage cohort demographic $N_e$.
  - `PopulationViability.jl`: direct calibration of `ParametricInbreedingCoupling`, `ExtinctionVortexSpec`, and `GeneticRescueSpec`.
  - `EcologicalMonitoring.jl`: temporal/LD $N_e$ estimator precision from monitoring sample sizes and uncertainty propagation from fitted CMR/abundance models.
  - `ResilienceCore.jl`: recovery debt, transient reactivity, Jacobian linearisation, and provenance ledgers.
  - `DecisionAnalysis.jl`: typed eco-evolutionary conservation utilities, decision problems, and expected value of perfect information (EVPI).

## Installation

Requires Julia `1.13` or later.

```julia
using Pkg
Pkg.add(url="https://github.com/ecorecipes/EffectivePopulationSize.jl")
```

## Quick Start

```julia
using EffectivePopulationSize

# 1. Temporal allele-frequency variance N_{e,V} (Jorde & Ryman 2007)
sample = TemporalAlleleSample([0.45, 0.52, 0.30], [0.40, 0.60, 0.24], 80, 80, 5)
res = temporal_ne(sample; method=:jorde_ryman)
est = effective_size(VarianceEffectiveSize(), sample)

# 2. Multivariate adaptive potential and directional retention
G = [1.8 0.2; 0.2 0.4]
beta = [1.0, 0.0]
spec = GeneticCovarianceSpec(G, beta; environment=:warming)
A_E = adaptive_variance(spec)
dz = lande_response(spec)

# 3. Coupled eco-evolutionary rescue under a moving environmental optimum
model = EcoEvoMovingOptimumModel(; r_max=0.45, omega2=4.0, V_E=0.4, V_M=0.01,
                                 carrying_capacity=250.0, optimum_speed=0.18,
                                 N0=120.0, V_A0=0.6)
rescue = evaluate_resilience(EvolutionaryRescueResilience(; horizon=60.0), model)
```

## Vignettes and Documentation

Three executed Quarto vignettes live in `vignettes/` and are synced into `docs/src/tutorials/`:

1. `01_pluggable_ne_estimators`: Neutral Wright–Fisher calibration, temporal Plan I/II $N_{e,V}$, single-sample LD $N_e$, pedigree & GRM $N_{e,I}$, SFS $N_{e,C}$/$N_{e,\mu}$, and provenance metadata.
2. `02_bottlenecks_and_metapopulation_ne`: Idealised variance-retention decay table, exact $Q_T$ bottleneck recurrence vs. harmonic mean, calendar-time generation scaling, Hössjer–Laikre–Ryman & Whitlock–Barton metapopulation $N_e$, and overlapping-generation demographic $N_e$ via `MatrixProjectionModels.jl`.
3. `03_adaptive_potential_and_evolutionary_rescue`: Multivariate Lande response, Hansen–Houle evolvability and orientation, exploratory directional $N_{e,\mathrm{adapt}}(E)$ with edge cases and bootstrap intervals, coupled moving-optimum dynamics, and CRN stochastic evolutionary rescue.

Render all vignettes once to Markdown, HTML, and PDF, sync into `docs/src/tutorials/`, and build the Documenter manual:

```sh
julia +1.13 scripts/render_vignettes.jl
julia +1.13 scripts/sync_vignettes.jl
julia +1.13 --project=docs docs/make.jl --no-deploy
```

## Cross-Language Validation

`validation/` cross-checks overlapping-generation demography against CRAN R `popbio`, coupled moving-optimum ODE trajectories against CRAN R `deSolve::ode`, and all core population-genetic, bottleneck, metapopulation, and quantitative-genetic estimators against independent R implementations (see `validation/README.md` for the recorded numerical agreement table):

```sh
Rscript validation/validate_ne.R
julia +1.13 --project=validation -e 'using Pkg; Pkg.instantiate()'
julia +1.13 --project=validation validation/run_validation.jl
```

## Licence

MIT Licence. Copyright (c) 2026 Simon Frost.
