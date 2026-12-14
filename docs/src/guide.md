```@meta
CurrentModule = EffectivePopulationSize
```

# User Guide

## 1. Population-Genetic Estimators

### Temporal Allele-Frequency Variance (``N_{e,V}``)

Construct a [`TemporalAlleleSample`](@ref) from paired biallelic or multiallelic allele frequencies separated by `generations` generations, specifying Waples (1989) Plan I (`sampling_plan = 1`, requiring `census_size`) or Plan II (`sampling_plan = 2`, default):

```julia
using EffectivePopulationSize

sample = TemporalAlleleSample([0.50, 0.35, 0.62, 0.28],
                              [0.42, 0.41, 0.55, 0.36],
                              80, 80, 5; sampling_plan=2)
res = temporal_ne(sample; method=:jorde_ryman)
est = effective_size(VarianceEffectiveSize(), sample; method=:jorde_ryman)
```

Supported methods are `:jorde_ryman` (Jorde & Ryman 2007 unbiased ``F_s``), `:nei_tajima` (Nei & Tajima 1981 ``F_c``), and `:pollak` (Pollak 1983 ``F_k``). Chi-squared confidence intervals are returned via [`ne_ci`](@ref).

### Single-Sample Linkage Disequilibrium (``N_e``)

Wrap diploid `0/1/2` (and optional `missing`) genotype dosages in a [`GenotypeMatrix`](@ref) and call [`ld_ne`](@ref) or `effective_size(LinkageDisequilibriumEffectiveSize(), gm)`:

```julia
gm = GenotypeMatrix(genotypes)
res = ld_ne(gm; p_crit=0.02, mating_system=:random, ci_method=:jackknife)
```

Finite-sample bias corrections follow Waples (2006) and Waples & Do (2008) for both `:random` mating and lifetime `:monogamy`.

### Pedigree and Genomic-Relatedness Inbreeding (``N_{e,I}``)

[`PedigreeData`](@ref) validates acyclicity, topologically sorts arbitrary row orders, and computes exact Wright–Malécot kinship ([`pedigree_kinship`](@ref)), individual inbreeding ([`pedigree_inbreeding`](@ref)), and [`inbreeding_rate`](@ref):

```julia
ped = PedigreeData(1:6, [0, 0, 0, 1, 1, 4], [0, 0, 0, 2, 3, 5])
F = pedigree_inbreeding(ped)
est = effective_size(InbreedingEffectiveSize(), ped)
```

Genomic relatedness and runs of homozygosity are supported via [`vanraden_grm`](@ref), [`genomic_inbreeding`](@ref), and [`rohs_inbreeding`](@ref). Classical analytical breeding corrections are available through [`wright_fisher_ne`](@ref), [`sex_ratio_ne`](@ref), [`family_size_variance_ne`](@ref), and [`crow_denniston_ne`](@ref).

### Coalescent and Site-Frequency-Spectrum Diversity

Construct an unfolded or folded [`SiteFrequencySpectrum`](@ref) to compute Watterson's [`watterson_theta`](@ref), Tajima's [`nucleotide_diversity`](@ref) and [`tajima_d`](@ref), [`fu_li_diagnostics`](@ref), and historical equilibrium effective sizes via `CoalescentEffectiveSize(; mutation_rate)` and `MutationEffectiveSize(; mutation_rate)`.

## 2. Temporal Bottlenecks and Spatial Structure

[`bottleneck_ne`](@ref) computes exact cumulative variance retention ``Q_T = \prod_t (1 - 1 / (\text{ploidy} \cdot N_e(t)))``, contrasts exact equivalent constant ``N_e^{(T)}`` against the harmonic-mean approximation, and maps generational dynamics onto calendar years via `generation_length`.

For subdivided populations, [`StructuredPopulationSpec`](@ref) takes deme census sizes, a row-stochastic backward migration matrix, and optional local ``N_{e,i}``. [`eigenvalue_ne`](@ref) extracts the exact Hössjer–Laikre–Ryman (2016) transition-matrix eigenvalue effective size distinguishing `:global` from `:local` scope, while [`metapopulation_ne`](@ref) pairs this with quasi-stationary ``F_{ST}`` and Whitlock & Barton (1997) reproductive-value weighting.

## 3. Multivariate Adaptive Potential and Directional ``N_{e,\mathrm{adapt}}(E)``

[`GeneticCovarianceSpec`](@ref) enforces symmetry and positive semidefiniteness of the additive genetic covariance matrix ``\mathbf{G}(E)``. Standard quantitative-genetic metrics include [`lande_response`](@ref), Hansen & Houle (2008) [`evolvability`](@ref), [`conditional_evolvability`](@ref), [`autonomy`](@ref), [`integration`](@ref), [`respondability`](@ref), [`mean_evolvability`](@ref), [`g_matrix_orientation`](@ref), and environment-specific [`adaptive_variance`](@ref) ``A(E) = \boldsymbol{\beta}(E)^\top \mathbf{G}(E) \boldsymbol{\beta}(E)``.

When neutral post-drift replicates `drift_replicates` are provided, `effective_size(DirectionalAdaptiveEffectiveSize(beta), spec)` computes the exploratory proposed directional effective size ``N_{e,\mathrm{adapt}}(E)`` alongside total ``N_{e,AV}`` and bootstrap uncertainty intervals via [`adaptive_potential_summary`](@ref). Note that ``N_{e,\mathrm{adapt}}(E)`` is an exploratory proposed extension rather than an established population-genetics standard; whenever ``A(E) = 0`` or expected variance increases, `value` is returned as `NaN` while `retention_rate` preserves the signed ratio.

## 4. Coupled Eco-Evolutionary Moving-Optimum Model and Resilience

[`EcoEvoMovingOptimumModel`](@ref) couples census abundance ``N(t)``, mean phenotype ``\bar{z}(t)``, additive genetic variance ``V_A(t)``, and inbreeding ``F(t)`` with any pluggable `AbstractEffectiveSizeDefinition` closure. Both deterministic continuous-time RK4 trajectories ([`simulate_eco_evo`](@ref)) and finite-population stochastic birth–death / Wright–Fisher simulations paired with a Common Random Numbers non-evolving counterfactual ([`simulate_stochastic_rescue`](@ref)) are supported, together with `evaluate_resilience` for `CriticalSpeedResilience`, `PersistenceResilience`, `EvolutionaryRescueResilience`, and `RecoveryDebtResilience`.

## 5. Weak-Dependency Ecosystem Bridges

- **`MatrixProjectionModels.jl`**: [`demographic_ne_from_mpm`](@ref) and `effective_size(DemographicEffectiveSize(), mpm; N)` compute exact Markov-chain cohort lifetime reproductive success moments, cohort generation time, and Hill (1972) / Waples, Do & Chopelet (2011) demographic ``N_e``.
- **`IntegralProjectionModels.jl`**: [`demographic_ne_from_ipm`](@ref) and `effective_size(DemographicEffectiveSize(), ipm)` extend the same continuous-stage cohort calculation to discretized survival and fecundity kernels.
- **`PopulationViability.jl`**: [`pva_inbreeding_coupling`](@ref), [`pva_extinction_vortex_spec`](@ref), and [`pva_genetic_rescue_spec`](@ref) convert any `EffectiveSizeEstimate`, estimator result, or `AbstractEffectiveSizeDefinition` directly into PVA workflows.
- **`EcologicalMonitoring.jl`**: [`monitoring_ne_precision`](@ref) and [`effective_size_from_monitoring`](@ref) link monitoring sample sizes and fitted abundance/CMR parameter uncertainty to ``N_e`` precision and confidence intervals.
- **`ResilienceCore.jl`**: [`eco_evo_recovery_profile`](@ref) and [`eco_evo_jacobian_profile`](@ref) compute recovery debt, resistance, recovery rate/time, linearised Jacobian resilience/reactivity, and provenance ledgers.
- **`DecisionAnalysis.jl`**: [`eco_evo_utility`](@ref), [`eco_evo_decision_problem`](@ref), and [`eco_evo_evpi`](@ref) evaluate typed management actions ([`HabitatEnhancement`](@ref), [`AssistedGeneFlowAction`](@ref), [`CorridorConnectivityAction`](@ref), [`EcoEvoManagementAction`](@ref)) under parameter uncertainty.
