"""
    EffectivePopulationSize

Pluggable effective population size (``N_e``), adaptive-potential, and coupled
eco-evolutionary resilience modelling for the `ecorecipes` Julia ecosystem.

Provides:
- **Pluggable ``N_e`` vocabulary** extending `EcologicalInterfaces.jl`: re-exports
  [`effective_size`](@ref), [`evaluate_resilience`](@ref), [`adaptive_variance`](@ref),
  [`cumulative_effective_size`](@ref), [`EffectiveSizeEstimate`](@ref),
  [`ResilienceEstimate`](@ref), and standard definitions, adding
  [`LinkageDisequilibriumEffectiveSize`](@ref), [`DemographicEffectiveSize`](@ref),
  [`FixedEffectiveSize`](@ref), [`RymanLaikreEffectiveSize`](@ref), and
  [`HaplodiploidEffectiveSize`](@ref).
- **Population-genetic estimators**: temporal allele-frequency variance ``N_{e,V}``
  (Nei & Tajima 1981; Pollak 1983; Waples 1989 Plan I/II; Jorde & Ryman 2007 ``F_s``),
  single-sample linkage disequilibrium ``N_e`` (Hill 1981; Waples 2006; Waples & Do 2008),
  exact Wright–Malécot pedigree kinship and inbreeding ``N_{e,I}``, VanRaden (2008) GRM and
  ROH genomic inbreeding, classical demographic/breeding corrections (Wright, Crow &
  Denniston), and site-frequency-spectrum coalescent/mutation ``N_{e,C}`` & ``N_{e,\\mu}``
  with Watterson's ``\\theta_W``, Tajima's ``\\pi`` and ``D``, and Fu–Li diagnostics.
- **Temporal bottlenecks & spatial structure**: exact multi-generation retention ``Q_T``
  versus harmonic mean with calendar-time generation-length conversion
  ([`bottleneck_ne`](@ref)), exact Hössjer–Laikre–Ryman (2016) transition-matrix
  [`eigenvalue_ne`](@ref), and Wright–Maruyama / Whitlock–Barton (1997)
  [`metapopulation_ne`](@ref).
- **Quantitative genetics & adaptive potential**: positive-semidefinite ``\\mathbf{G}``
  validation ([`GeneticCovarianceSpec`](@ref)), multivariate [`lande_response`](@ref),
  Hansen & Houle (2008) [`evolvability`](@ref), [`conditional_evolvability`](@ref),
  [`autonomy`](@ref), [`integration`](@ref), and [`respondability`](@ref), environment-specific
  [`adaptive_variance`](@ref) ``A(E) = \\boldsymbol{\\beta}(E)^\\top \\mathbf{G}(E) \\boldsymbol{\\beta}(E)``,
  ``N_{e,AV}``, and the exploratory proposed directional ``N_{e,\\mathrm{adapt}}(E)`` with
  bootstrap uncertainty ([`adaptive_potential_summary`](@ref)).
- **Coupled eco-evolutionary moving-optimum model & resilience**: continuous-time RK4
  ([`simulate_eco_evo`](@ref)) and finite-``N`` stochastic individual-level birth–death /
  Wright–Fisher ([`simulate_stochastic_rescue`](@ref)) simulators paired with matched
  Common Random Numbers non-evolving counterfactuals, multi-species shared-pool
  co-evolution ([`SpeciesEvoSpec`](@ref), [`ResourcePoolSpec`](@ref),
  [`CommunityEcoEvoModel`](@ref), [`simulate_community_eco_evo`](@ref),
  [`isolated_critical_speed`](@ref), [`community_critical_speed`](@ref)), and pluggable
  [`evaluate_resilience`](@ref) endpoints (`CriticalSpeedResilience`,
  `PersistenceResilience`, `EvolutionaryRescueResilience`, `RecoveryDebtResilience`).
- **Weak-dependency ecosystem bridges**: optional extensions for
  `MatrixProjectionModels.jl`, `IntegralProjectionModels.jl`, `PopulationViability.jl`,
  `EcologicalMonitoring.jl`, `ResilienceCore.jl`, and `DecisionAnalysis.jl`.
"""
module EffectivePopulationSize

using Distributions: Chisq, Gamma, Poisson, TDist
using EcologicalInterfaces: EcologicalInterfaces, AbstractEcologicalAction,
    AbstractEffectiveSizeDefinition, AbstractResilienceDefinition,
    AbstractUtility, AdditiveVarianceEffectiveSize,
    CoalescentEffectiveSize, CriticalSpeedResilience,
    DirectionalAdaptiveEffectiveSize, EffectiveSizeEstimate,
    EigenvalueEffectiveSize, EvolutionaryRescueResilience,
    InbreedingEffectiveSize, MutationEffectiveSize, NoIntervention,
    PersistenceResilience, ProportionalEffectiveSize,
    RecoveryDebtResilience, ResilienceEstimate,
    TemporalHarmonicEffectiveSize, VarianceEffectiveSize,
    adaptive_variance, apply_action, cumulative_effective_size,
    effective_size, evaluate_resilience, no_intervention, outcome,
    simulate, with_parameters
using LinearAlgebra: Symmetric, dot, eigen, eigmin, eigvals, norm, tr
using Random: AbstractRNG, Xoshiro
using Statistics: mean, quantile, std
using Tables: Tables

# Re-export EcologicalInterfaces effective-size, resilience, and action vocabulary
export AbstractEffectiveSizeDefinition, EffectiveSizeEstimate
export VarianceEffectiveSize, InbreedingEffectiveSize, AdditiveVarianceEffectiveSize
export DirectionalAdaptiveEffectiveSize, CoalescentEffectiveSize, EigenvalueEffectiveSize
export MutationEffectiveSize, ProportionalEffectiveSize, TemporalHarmonicEffectiveSize
export effective_size, adaptive_variance, cumulative_effective_size
export AbstractResilienceDefinition, ResilienceEstimate
export PersistenceResilience, EvolutionaryRescueResilience, CriticalSpeedResilience,
    RecoveryDebtResilience
export evaluate_resilience
export AbstractEcologicalAction, NoIntervention, no_intervention
export with_parameters, apply_action, simulate, outcome

# Typed errors
export EffectiveSizeError, EffectiveSizeDomainError, MissingEffectiveSizeExtensionError

# Additional pluggable definitions
export LinkageDisequilibriumEffectiveSize, DemographicEffectiveSize, FixedEffectiveSize,
    RymanLaikreEffectiveSize, HaplodiploidEffectiveSize, effective_size_from_estimate

# Population-genetic estimators
export NeConfidenceInterval, ne_ci
export TemporalAlleleSample, TemporalNeResult, temporal_ne
export GenotypeMatrix, LDNeResult, ld_ne
export PedigreeData, PedigreeInbreedingResult, InbreedingSeries, GenomicRelationshipMatrix,
    pedigree_kinship, pedigree_inbreeding, inbreeding_rate, vanraden_grm,
    genomic_inbreeding, rohs_inbreeding
export wright_fisher_ne, sex_ratio_ne, family_size_variance_ne, crow_denniston_ne,
    ryman_laikre_ne, ryman_laikre_neutral_fraction, haplodiploid_ne
export SiteFrequencySpectrum, SFSResult, watterson_theta, nucleotide_diversity, tajima_d,
    fu_li_diagnostics, sfs_summary, required_genetic_sample_size

# Temporal bottlenecks & spatial / metapopulation structure
export BottleneckAnalysisResult, bottleneck_ne, bottleneck_calendar_retention
export StructuredPopulationSpec, StructuredPopulationNeResult, ibd_transition_matrix,
    eigenvalue_ne, metapopulation_ne, gp_transfer_accuracy

# Quantitative genetics & adaptive potential
export GeneticCovarianceSpec, AdaptivePotentialSummary, lande_response, evolvability,
    conditional_evolvability, autonomy, integration, respondability, mean_evolvability,
    g_matrix_orientation, additive_variance_ne, directional_adaptive_ne,
    adaptive_potential_summary

# Coupled eco-evolutionary moving-optimum model (single- and multi-species shared-pool)
export LinearOptimum, ZeroSelectionVariance, BulmerSelectionVariance
export EcoEvoMovingOptimumModel, EcoEvoTrajectory, StochasticRescueResult
export steady_state_lag, long_term_growth_rate, critical_speed, simulate_eco_evo,
    simulate_stochastic_rescue
export SpeciesEvoSpec, ResourcePoolSpec, CommunityEcoEvoModel, CommunityEcoEvoTrajectory
export simulate_community_eco_evo, isolated_critical_speed, community_critical_speed

# Conservation actions & weak-dependency extension entry points
export HabitatEnhancement, AssistedGeneFlowAction, CorridorConnectivityAction,
    EcoEvoManagementAction
export demographic_ne_from_mpm, demographic_ne_from_ipm
export pva_inbreeding_coupling, pva_extinction_vortex_spec, pva_genetic_rescue_spec
export monitoring_ne_precision, effective_size_from_monitoring
export eco_evo_recovery_profile, eco_evo_jacobian_profile
export eco_evo_utility, eco_evo_decision_problem, eco_evo_evpi

include("errors.jl")
include("definitions.jl")
include("popgen.jl")
include("structured.jl")
include("adaptive_potential.jl")
include("eco_evo_model.jl")
include("community_eco_evo.jl")
include("interfaces.jl")

end # module EffectivePopulationSize
