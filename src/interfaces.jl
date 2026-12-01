# EcologicalInterfaces decision-adapter verbs, typed conservation actions,
# Tables.jl row access, plain-text Base.show methods, and weak-dependency extension stubs.

# ==============================================================================
# 1. Typed Conservation Actions (<: EcologicalInterfaces.AbstractEcologicalAction)
# ==============================================================================

"""
    HabitatEnhancement(; r_max_delta=0.0, K_multiplier=1.0, omega2_multiplier=1.0,
                       cost=0.0) <: AbstractEcologicalAction

Management intervention improving habitat quality in an [`EcoEvoMovingOptimumModel`](@ref)
by increasing maximum growth rate `r_max` by `r_max_delta`, scaling `carrying_capacity` by
`K_multiplier`, and/or relaxing stabilising selection width `omega2` by `omega2_multiplier`.
"""
struct HabitatEnhancement <: AbstractEcologicalAction
    r_max_delta::Float64
    K_multiplier::Float64
    omega2_multiplier::Float64
    cost::Float64
    function HabitatEnhancement(; r_max_delta::Real=0.0, K_multiplier::Real=1.0,
                                omega2_multiplier::Real=1.0, cost::Real=0.0)
        dr = Float64(r_max_delta)
        isfinite(dr) ||
            throw(EffectiveSizeDomainError(:r_max_delta, r_max_delta, "must be finite"))
        km = _check_positive(K_multiplier, :K_multiplier)
        wm = _check_positive(omega2_multiplier, :omega2_multiplier)
        c = _check_nonnegative(cost, :cost)
        return new(dr, km, wm, c)
    end
end

"""
    AssistedGeneFlowAction(; V_A_boost=0.0, lag_reduction=0.0, F_reduction=0.0,
                           N0_boost=0.0, cost=0.0) <: AbstractEcologicalAction

Assisted gene flow / genetic rescue intervention increasing standing additive genetic
variance `V_A0` by `V_A_boost`, reducing initial phenotypic lag towards `theta0` by
fraction `lag_reduction in [0, 1]`, reducing initial inbreeding `F0` by fraction
`F_reduction in [0, 1]`, and optionally adding `N0_boost` donor individuals.
"""
struct AssistedGeneFlowAction <: AbstractEcologicalAction
    V_A_boost::Float64
    lag_reduction::Float64
    F_reduction::Float64
    N0_boost::Float64
    cost::Float64
    function AssistedGeneFlowAction(; V_A_boost::Real=0.0, lag_reduction::Real=0.0,
                                    F_reduction::Real=0.0, N0_boost::Real=0.0,
                                    cost::Real=0.0)
        va = _check_nonnegative(V_A_boost, :V_A_boost)
        lr = _check_probability(lag_reduction, :lag_reduction)
        fr = _check_probability(F_reduction, :F_reduction)
        nb = _check_nonnegative(N0_boost, :N0_boost)
        c = _check_nonnegative(cost, :cost)
        return new(va, lr, fr, nb, c)
    end
end

"""
    CorridorConnectivityAction(; rho_multiplier=1.0, V_M_boost=0.0, K_multiplier=1.0,
                               cost=0.0) <: AbstractEcologicalAction

Landscape corridor / connectivity restoration increasing the effective-to-census ratio
`rho` (when `model.ne_definition` is `ProportionalEffectiveSize`) by `rho_multiplier`,
augmenting effective genetic variance supply `V_M` by `V_M_boost`, and optionally scaling
`carrying_capacity` by `K_multiplier`.
"""
struct CorridorConnectivityAction <: AbstractEcologicalAction
    rho_multiplier::Float64
    V_M_boost::Float64
    K_multiplier::Float64
    cost::Float64
    function CorridorConnectivityAction(; rho_multiplier::Real=1.0, V_M_boost::Real=0.0,
                                        K_multiplier::Real=1.0, cost::Real=0.0)
        rm = _check_positive(rho_multiplier, :rho_multiplier)
        vm = _check_nonnegative(V_M_boost, :V_M_boost)
        km = _check_positive(K_multiplier, :K_multiplier)
        c = _check_nonnegative(cost, :cost)
        return new(rm, vm, km, c)
    end
end

"""
    EcoEvoManagementAction(; name=:custom, r_max_delta=0.0, K_multiplier=1.0,
                           omega2_multiplier=1.0, V_A_boost=0.0, lag_reduction=0.0,
                           F_reduction=0.0, N0_boost=0.0, rho_multiplier=1.0,
                           V_M_boost=0.0, cost=0.0) <: AbstractEcologicalAction

Combined eco-evolutionary conservation action supporting simultaneous demographic, habitat,
connectivity, and genetic-variance interventions.
"""
struct EcoEvoManagementAction <: AbstractEcologicalAction
    name::Symbol
    r_max_delta::Float64
    K_multiplier::Float64
    omega2_multiplier::Float64
    V_A_boost::Float64
    lag_reduction::Float64
    F_reduction::Float64
    N0_boost::Float64
    rho_multiplier::Float64
    V_M_boost::Float64
    cost::Float64
    function EcoEvoManagementAction(; name::Symbol=:custom, r_max_delta::Real=0.0,
                                    K_multiplier::Real=1.0, omega2_multiplier::Real=1.0,
                                    V_A_boost::Real=0.0, lag_reduction::Real=0.0,
                                    F_reduction::Real=0.0, N0_boost::Real=0.0,
                                    rho_multiplier::Real=1.0, V_M_boost::Real=0.0,
                                    cost::Real=0.0)
        dr = Float64(r_max_delta)
        isfinite(dr) ||
            throw(EffectiveSizeDomainError(:r_max_delta, r_max_delta, "must be finite"))
        return new(name, dr, _check_positive(K_multiplier, :K_multiplier),
                   _check_positive(omega2_multiplier, :omega2_multiplier),
                   _check_nonnegative(V_A_boost, :V_A_boost),
                   _check_probability(lag_reduction, :lag_reduction),
                   _check_probability(F_reduction, :F_reduction),
                   _check_nonnegative(N0_boost, :N0_boost),
                   _check_positive(rho_multiplier, :rho_multiplier),
                   _check_nonnegative(V_M_boost, :V_M_boost),
                   _check_nonnegative(cost, :cost))
    end
end

# ==============================================================================
# 2. EcologicalInterfaces Adapter Verbs on EcoEvoMovingOptimumModel
# ==============================================================================

function _rebuild_eco_evo(m::EcoEvoMovingOptimumModel; r_max=m.r_max, omega2=m.omega2,
                          V_E=m.V_E, V_M=m.V_M, carrying_capacity=m.carrying_capacity,
                          optimum_speed=m.optimum_speed, theta0=m.theta0,
                          optimum_fn=nothing, N0=m.N0, z0=m.z0, V_A0=m.V_A0, F0=m.F0,
                          ne_definition=m.ne_definition,
                          selection_variance_fn=m.selection_variance_fn,
                          lethal_equivalents=m.lethal_equivalents, env_sd=m.env_sd,
                          ploidy=m.ploidy, tspan=m.tspan, action_cost=m.action_cost)
    opt = if optimum_fn !== nothing
        optimum_fn
    elseif m.optimum_fn isa LinearOptimum
        LinearOptimum(theta0, optimum_speed)
    else
        m.optimum_fn
    end
    return EcoEvoMovingOptimumModel(; r_max, omega2, V_E, V_M, carrying_capacity,
                                    optimum_speed, theta0, optimum_fn=opt, N0, z0, V_A0,
                                    F0, ne_definition, selection_variance_fn,
                                    lethal_equivalents, env_sd, ploidy, tspan, action_cost)
end

EcologicalInterfaces.with_parameters(m::EcoEvoMovingOptimumModel, ::Nothing) = m

function EcologicalInterfaces.with_parameters(m::EcoEvoMovingOptimumModel, θ::NamedTuple)
    isempty(θ) && return m
    ne_def = if haskey(θ, :ne_definition)
        θ.ne_definition
    elseif haskey(θ, :rho)
        ProportionalEffectiveSize(Float64(θ.rho))
    else
        m.ne_definition
    end
    return _rebuild_eco_evo(m;
                            r_max=get(θ, :r_max, m.r_max),
                            omega2=get(θ, :omega2, m.omega2),
                            V_E=get(θ, :V_E, m.V_E),
                            V_M=get(θ, :V_M, m.V_M),
                            carrying_capacity=get(θ, :carrying_capacity,
                                                  m.carrying_capacity),
                            optimum_speed=get(θ, :optimum_speed, m.optimum_speed),
                            theta0=get(θ, :theta0, m.theta0),
                            N0=get(θ, :N0, m.N0),
                            z0=get(θ, :z0, m.z0),
                            V_A0=get(θ, :V_A0, m.V_A0),
                            F0=get(θ, :F0, m.F0),
                            ne_definition=ne_def,
                            lethal_equivalents=get(θ, :lethal_equivalents,
                                                   m.lethal_equivalents),
                            env_sd=get(θ, :env_sd, m.env_sd),
                            tspan=get(θ, :tspan, m.tspan))
end

EcologicalInterfaces.apply_action(m::EcoEvoMovingOptimumModel, ::Nothing) = m
EcologicalInterfaces.apply_action(m::EcoEvoMovingOptimumModel, ::NoIntervention) = m

function EcologicalInterfaces.apply_action(m::EcoEvoMovingOptimumModel,
                                           a::HabitatEnhancement)
    new_K = isinf(m.carrying_capacity) ? Inf : m.carrying_capacity * a.K_multiplier
    return _rebuild_eco_evo(m; r_max=m.r_max + a.r_max_delta, carrying_capacity=new_K,
                            omega2=m.omega2 * a.omega2_multiplier,
                            action_cost=m.action_cost + a.cost)
end

function EcologicalInterfaces.apply_action(m::EcoEvoMovingOptimumModel,
                                           a::AssistedGeneFlowAction)
    new_z0 = m.z0 + a.lag_reduction * (m.theta0 - m.z0)
    new_F0 = m.F0 * (1.0 - a.F_reduction)
    return _rebuild_eco_evo(m; V_A0=m.V_A0 + a.V_A_boost, z0=new_z0, F0=new_F0,
                            N0=m.N0 + a.N0_boost, action_cost=m.action_cost + a.cost)
end

function EcologicalInterfaces.apply_action(m::EcoEvoMovingOptimumModel,
                                           a::CorridorConnectivityAction)
    new_K = isinf(m.carrying_capacity) ? Inf : m.carrying_capacity * a.K_multiplier
    new_def = if m.ne_definition isa ProportionalEffectiveSize
        ProportionalEffectiveSize(m.ne_definition.rho * a.rho_multiplier)
    elseif m.ne_definition isa FixedEffectiveSize
        FixedEffectiveSize(m.ne_definition.ne * a.rho_multiplier)
    else
        m.ne_definition
    end
    return _rebuild_eco_evo(m; carrying_capacity=new_K, V_M=m.V_M + a.V_M_boost,
                            ne_definition=new_def, action_cost=m.action_cost + a.cost)
end

function EcologicalInterfaces.apply_action(m::EcoEvoMovingOptimumModel,
                                           a::EcoEvoManagementAction)
    m1 = apply_action(m,
                      HabitatEnhancement(; r_max_delta=a.r_max_delta,
                                         K_multiplier=a.K_multiplier,
                                         omega2_multiplier=a.omega2_multiplier, cost=0.0))
    m2 = apply_action(m1,
                      AssistedGeneFlowAction(; V_A_boost=a.V_A_boost,
                                             lag_reduction=a.lag_reduction,
                                             F_reduction=a.F_reduction,
                                             N0_boost=a.N0_boost, cost=0.0))
    return apply_action(m2,
                        CorridorConnectivityAction(; rho_multiplier=a.rho_multiplier,
                                                   V_M_boost=a.V_M_boost,
                                                   K_multiplier=1.0, cost=a.cost))
end

function EcologicalInterfaces.apply_action(m::EcoEvoMovingOptimumModel, action::NamedTuple)
    isempty(action) && return m
    return apply_action(m,
                        EcoEvoManagementAction(;
                                               r_max_delta=get(action, :r_max_delta, 0.0),
                                               K_multiplier=get(action, :K_multiplier, 1.0),
                                               omega2_multiplier=get(action,
                                                                     :omega2_multiplier,
                                                                     1.0),
                                               V_A_boost=get(action, :V_A_boost, 0.0),
                                               lag_reduction=get(action, :lag_reduction,
                                                                 0.0),
                                               F_reduction=get(action, :F_reduction, 0.0),
                                               N0_boost=get(action, :N0_boost, 0.0),
                                               rho_multiplier=get(action, :rho_multiplier,
                                                                  1.0),
                                               V_M_boost=get(action, :V_M_boost, 0.0),
                                               cost=get(action, :cost, 0.0)))
end

function EcologicalInterfaces.apply_action(m::EcoEvoMovingOptimumModel, f::Function)
    res = f(m)
    res isa EcoEvoMovingOptimumModel ||
        throw(ArgumentError("action callable must return an EcoEvoMovingOptimumModel, got $(typeof(res))"))
    return res
end

function EcologicalInterfaces.simulate(model::EcoEvoMovingOptimumModel;
                                       rng::AbstractRNG=Xoshiro(1),
                                       stochastic::Bool=true, n_reps::Integer=1,
                                       extinction_threshold::Real=1.0, dt::Real=0.1)
    if !stochastic
        return simulate_eco_evo(model; dt)
    end
    return simulate_stochastic_rescue(model; n_reps, extinction_threshold, rng)
end

function EcologicalInterfaces.outcome(traj::EcoEvoTrajectory)
    return (; final_abundance=traj.final_abundance, min_abundance=traj.min_abundance,
            persisted=traj.min_abundance > 1.0 ? 1.0 : 0.0,
            final_V_A=traj.V_A[end], final_lag=abs(traj.lag[end]),
            recovery_debt=traj.recovery_debt, critical_speed=critical_speed(traj.model),
            cost=traj.model.action_cost)
end

function EcologicalInterfaces.outcome(res::StochasticRescueResult)
    final_va = isfinite(res.mean_V_A[end]) ? res.mean_V_A[end] : 0.0
    final_lag = isfinite(res.mean_lag[end]) ? res.mean_lag[end] : 0.0
    return (; final_abundance=res.mean_abundance[end],
            min_abundance=res.mean_min_abundance, persisted=res.persistence_prob,
            counterfactual_persisted=res.counterfactual_persistence_prob,
            rescue_benefit=res.net_rescue_benefit, final_V_A=final_va, final_lag=final_lag,
            recovery_debt=res.mean_recovery_debt, critical_speed=critical_speed(res.model),
            cost=res.model.action_cost)
end

function EcologicalInterfaces.outcome(::EcoEvoMovingOptimumModel, sol::EcoEvoTrajectory)
    return outcome(sol)
end

function EcologicalInterfaces.outcome(::EcoEvoMovingOptimumModel,
                                      sol::StochasticRescueResult)
    return outcome(sol)
end

# ==============================================================================
# 3. Weak-Dependency Extension Stubs
# ==============================================================================

"""
    demographic_ne_from_mpm(mpm_or_prob; N=nothing, sex_ratio=0.5,
                            offspring_variance_ratio=1.0, ploidy=2,
                            scope=:local) -> NamedTuple

Compute overlapping-generation demographic effective population size (Hill 1972; Caswell
2011; Waples, Antao & Luikart 2011) directly from a `MatrixProjectionModel` or
`MPMProblem`, returning cohort generation time `T_cohort`, lifetime reproductive success
mean `R0` and variance `V_k`, `ne_nc_ratio`, and an [`EffectiveSizeEstimate`](@ref).

Requires loading `MatrixProjectionModels.jl` (`EffectivePopulationSizeMPMExt`).
"""
function demographic_ne_from_mpm(mpm_or_prob; kwargs...)
    ext = Base.get_extension(EffectivePopulationSize, :EffectivePopulationSizeMPMExt)
    ext === nothing &&
        throw(MissingEffectiveSizeExtensionError(:demographic_ne_from_mpm,
                                                 :MatrixProjectionModels))
    return ext._demographic_ne_from_mpm(mpm_or_prob; kwargs...)
end

"""
    demographic_ne_from_ipm(ipm_or_kernel; N=nothing, sex_ratio=0.5,
                            offspring_variance_ratio=1.0, ploidy=2,
                            scope=:local) -> NamedTuple

Compute continuous-stage overlapping-generation demographic effective population size
directly from an `IntegralProjectionModels` `ComposedKernel`, `(P, F)` kernel pair, or
`IPMProblem`.

Requires loading `IntegralProjectionModels.jl` (`EffectivePopulationSizeIPMExt`).
"""
function demographic_ne_from_ipm(args...; kwargs...)
    ext = Base.get_extension(EffectivePopulationSize, :EffectivePopulationSizeIPMExt)
    ext === nothing &&
        throw(MissingEffectiveSizeExtensionError(:demographic_ne_from_ipm,
                                                 :IntegralProjectionModels))
    return ext._demographic_ne_from_ipm(args...; kwargs...)
end

"""
    pva_inbreeding_coupling(est_or_def; census_size=nothing,
                            lethal_equivalents_survival=6.29,
                            lethal_equivalents_fecundity=0.0, generation_length=1.0,
                            initial_inbreeding=0.0, purging_rate=0.0,
                            affected_survival_stages=nothing) -> ParametricInbreedingCoupling

Convert any [`EffectiveSizeEstimate`](@ref) or `AbstractEffectiveSizeDefinition` into a
`PopulationViability.ParametricInbreedingCoupling` ready for extinction-vortex and
genetic-rescue viability simulations.

# Diploid vs. Haploid Lethal-Equivalents Convention
For backward compatibility with `PopulationViability.ParametricInbreedingCoupling`,
`lethal_equivalents_survival` defaults to `PopulationViability.LETHAL_EQUIVALENTS_JUVENILE`
(`6.29`, the O'Grady et al. 2006 median *diploid* lethal equivalents ``2B`` per diploid
genome) and enters `exp(-lethal_equivalents_survival * F)` directly. Under the strict
Morton–Crow–Muller haploid-gamete convention ``w(F) = \\exp(-B F)`` with ``B = (2B)/2``,
pass `lethal_equivalents_survival = 3.145` (or
`PopulationViability.haploid_lethal_equivalents(6.29)`) and set
`affected_survival_stages = [1]` when targeting juvenile survival only.

Requires loading `PopulationViability.jl` (`EffectivePopulationSizePVAExt`).
"""
function pva_inbreeding_coupling(est_or_def; kwargs...)
    ext = Base.get_extension(EffectivePopulationSize, :EffectivePopulationSizePVAExt)
    ext === nothing &&
        throw(MissingEffectiveSizeExtensionError(:pva_inbreeding_coupling,
                                                 :PopulationViability))
    return ext._pva_inbreeding_coupling(est_or_def; kwargs...)
end

"""
    pva_extinction_vortex_spec(demography, est_or_def; n0, census_size=nothing,
                               lethal_equivalents_survival=6.29,
                               kwargs...) -> ExtinctionVortexSpec

Construct a `PopulationViability.ExtinctionVortexSpec` directly calibrated from an
[`EffectiveSizeEstimate`](@ref) or `AbstractEffectiveSizeDefinition`. Defaults
`lethal_equivalents_survival` to `PopulationViability.LETHAL_EQUIVALENTS_JUVENILE`
(`6.29`, see [`pva_inbreeding_coupling`](@ref) for the diploid ``2B`` vs. haploid ``B``
convention).

Requires loading `PopulationViability.jl` (`EffectivePopulationSizePVAExt`).
"""
function pva_extinction_vortex_spec(demography, est_or_def; kwargs...)
    ext = Base.get_extension(EffectivePopulationSize, :EffectivePopulationSizePVAExt)
    ext === nothing &&
        throw(MissingEffectiveSizeExtensionError(:pva_extinction_vortex_spec,
                                                 :PopulationViability))
    return ext._pva_extinction_vortex_spec(demography, est_or_def; kwargs...)
end

"""
    pva_genetic_rescue_spec(demography, est_or_def; n0, census_size=nothing,
                            lethal_equivalents_survival=6.29,
                            kwargs...) -> GeneticRescueSpec

Construct a `PopulationViability.GeneticRescueSpec` directly calibrated from an
[`EffectiveSizeEstimate`](@ref) or `AbstractEffectiveSizeDefinition`. Defaults
`lethal_equivalents_survival` to `PopulationViability.LETHAL_EQUIVALENTS_JUVENILE`
(`6.29`, see [`pva_inbreeding_coupling`](@ref) for the diploid ``2B`` vs. haploid ``B``
convention).

Requires loading `PopulationViability.jl` (`EffectivePopulationSizePVAExt`).
"""
function pva_genetic_rescue_spec(demography, est_or_def; kwargs...)
    ext = Base.get_extension(EffectivePopulationSize, :EffectivePopulationSizePVAExt)
    ext === nothing &&
        throw(MissingEffectiveSizeExtensionError(:pva_genetic_rescue_spec,
                                                 :PopulationViability))
    return ext._pva_genetic_rescue_spec(demography, est_or_def; kwargs...)
end

"""
    monitoring_ne_precision(fit_or_design; ne_nc_ratio=0.2, ne_true=nothing,
                            method=:temporal, n_loci=50, alleles_per_locus=2,
                            generations=5.0, sampling_plan=2, mating_system=:random,
                            level=0.95, ploidy=2) -> NamedTuple

Link `EcologicalMonitoring` sample sizes, fitted abundance/CMR models, or survey designs to
temporal or linkage-disequilibrium ``N_e`` estimator variance, asymptotic coefficient of
variation, expected confidence interval width, and sample-size diagnostics.

Requires loading `EcologicalMonitoring.jl` (`EffectivePopulationSizeMonitoringExt`).
"""
function monitoring_ne_precision(fit_or_design; kwargs...)
    ext = Base.get_extension(EffectivePopulationSize, :EffectivePopulationSizeMonitoringExt)
    ext === nothing &&
        throw(MissingEffectiveSizeExtensionError(:monitoring_ne_precision,
                                                 :EcologicalMonitoring))
    return ext._monitoring_ne_precision(fit_or_design; kwargs...)
end

"""
    effective_size_from_monitoring(fit; ne_nc_ratio=0.2,
                                   definition=ProportionalEffectiveSize(ne_nc_ratio),
                                   n_draws=500, level=0.95, ploidy=2,
                                   rng=Xoshiro(1)) -> NamedTuple

Propagate abundance parameter uncertainty from a fitted `EcologicalMonitoring` model
(`ClosedCMRModel`, `POPANModel`, `RemovalModel`, `NMixtureModel`, `DistanceModel`,
`IntegratedPopulationModel`) via `EcologicalInterfaces.parameter_draws` through
`effective_size`, returning `(; estimate, ci, draws, census_draws)`.

Requires loading `EcologicalMonitoring.jl` (`EffectivePopulationSizeMonitoringExt`).
"""
function effective_size_from_monitoring(fit; kwargs...)
    ext = Base.get_extension(EffectivePopulationSize, :EffectivePopulationSizeMonitoringExt)
    ext === nothing &&
        throw(MissingEffectiveSizeExtensionError(:effective_size_from_monitoring,
                                                 :EcologicalMonitoring))
    return ext._effective_size_from_monitoring(fit; kwargs...)
end

"""
    eco_evo_recovery_profile(sim_or_result; baseline=nothing, method=:trapezoidal,
                             tol=0.05, sustained=false) -> NamedTuple

Compute `ResilienceCore` recovery debt, resistance index, recovery rate, and recovery time
on an [`EcoEvoTrajectory`](@ref) or [`StochasticRescueResult`](@ref).

Requires loading `ResilienceCore.jl` (`EffectivePopulationSizeResilienceCoreExt`).
"""
function eco_evo_recovery_profile(sim_or_result; kwargs...)
    ext = Base.get_extension(EffectivePopulationSize,
                             :EffectivePopulationSizeResilienceCoreExt)
    ext === nothing &&
        throw(MissingEffectiveSizeExtensionError(:eco_evo_recovery_profile,
                                                 :ResilienceCore))
    return ext._eco_evo_recovery_profile(sim_or_result; kwargs...)
end

"""
    eco_evo_jacobian_profile(model::EcoEvoMovingOptimumModel; dt=0.1) -> NamedTuple

Linearise the coupled eco-evolutionary moving-optimum dynamics around the quasi-stationary
tracking equilibrium (or initial state) into a `ResilienceCore.ContinuousJacobian` and
compute asymptotic resilience, reactivity, maximum transient amplification, and
stochastic invariability.

Requires loading `ResilienceCore.jl` (`EffectivePopulationSizeResilienceCoreExt`).
"""
function eco_evo_jacobian_profile(model::EcoEvoMovingOptimumModel; kwargs...)
    ext = Base.get_extension(EffectivePopulationSize,
                             :EffectivePopulationSizeResilienceCoreExt)
    ext === nothing &&
        throw(MissingEffectiveSizeExtensionError(:eco_evo_jacobian_profile,
                                                 :ResilienceCore))
    return ext._eco_evo_jacobian_profile(model; kwargs...)
end

"""
    eco_evo_utility(metric=:persisted; weights=nothing, fn=nothing, scale=1.0,
                    benefit_key=:persisted, benefit_weight=1.0,
                    cost_weight=0.0) -> AbstractUtility

Construct a typed `EcologicalInterfaces.AbstractUtility` mapping simulation outcomes from
[`EcoEvoMovingOptimumModel`](@ref) into scalar payoffs for `DecisionAnalysis.jl`.

Requires loading `DecisionAnalysis.jl` (`EffectivePopulationSizeDecisionAnalysisExt`).
"""
function eco_evo_utility(metric::Symbol=:persisted; kwargs...)
    ext = Base.get_extension(EffectivePopulationSize,
                             :EffectivePopulationSizeDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingEffectiveSizeExtensionError(:eco_evo_utility, :DecisionAnalysis))
    return ext._eco_evo_utility(metric; kwargs...)
end

"""
    eco_evo_decision_problem(model::EcoEvoMovingOptimumModel, actions; draws=nothing,
                             utility=eco_evo_utility(:persisted), replicates=1, seed=1,
                             baseline=nothing, feasible=nothing) -> DecisionProblem

Evaluate candidate conservation actions (such as [`no_intervention`](@ref),
[`HabitatEnhancement`](@ref), [`AssistedGeneFlowAction`](@ref), or
[`CorridorConnectivityAction`](@ref)) on `model` across parameter `draws` and return a
`DecisionAnalysis.DecisionProblem`.

Requires loading `DecisionAnalysis.jl` (`EffectivePopulationSizeDecisionAnalysisExt`).
"""
function eco_evo_decision_problem(model::EcoEvoMovingOptimumModel, actions; kwargs...)
    ext = Base.get_extension(EffectivePopulationSize,
                             :EffectivePopulationSizeDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingEffectiveSizeExtensionError(:eco_evo_decision_problem,
                                                 :DecisionAnalysis))
    return ext._eco_evo_decision_problem(model, actions; kwargs...)
end

"""
    eco_evo_evpi(model::EcoEvoMovingOptimumModel, actions; draws,
                 utility=eco_evo_utility(:persisted), replicates=1, seed=1,
                 baseline=nothing) -> NamedTuple

Build an eco-evolutionary conservation [`eco_evo_decision_problem`](@ref) and compute the
optimal decision under `MaxExpectedUtility()`, expected value of perfect information
(`evpi`), and action expected utilities.

Requires loading `DecisionAnalysis.jl` (`EffectivePopulationSizeDecisionAnalysisExt`).
"""
function eco_evo_evpi(model::EcoEvoMovingOptimumModel, actions; kwargs...)
    ext = Base.get_extension(EffectivePopulationSize,
                             :EffectivePopulationSizeDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingEffectiveSizeExtensionError(:eco_evo_evpi, :DecisionAnalysis))
    return ext._eco_evo_evpi(model, actions; kwargs...)
end

# ==============================================================================
# 4. Tables.jl Row Access
# ==============================================================================

Tables.istable(::Type{<:EcoEvoTrajectory}) = true
Tables.rowaccess(::Type{<:EcoEvoTrajectory}) = true
function Tables.rows(tr::EcoEvoTrajectory)
    return [(; t=tr.t[i], N=tr.N[i], z_bar=tr.z_bar[i], theta=tr.theta[i], lag=tr.lag[i],
             V_A=tr.V_A[i], V_P=tr.V_P[i], F=tr.F[i], N_e=tr.N_e[i],
             growth_rate=tr.growth_rate[i]) for i in eachindex(tr.t)]
end

Tables.istable(::Type{<:StochasticRescueResult}) = true
Tables.rowaccess(::Type{<:StochasticRescueResult}) = true
function Tables.rows(r::StochasticRescueResult)
    return [(; time=r.times[i], mean_abundance=r.mean_abundance[i],
             counterfactual_mean_abundance=r.counterfactual_mean_abundance[i],
             mean_lag=r.mean_lag[i], mean_V_A=r.mean_V_A[i], mean_N_e=r.mean_N_e[i],
             mean_F=r.mean_F[i]) for i in eachindex(r.times)]
end

Tables.istable(::Type{BottleneckAnalysisResult}) = true
Tables.rowaccess(::Type{BottleneckAnalysisResult}) = true
function Tables.rows(b::BottleneckAnalysisResult)
    return [(; generation=i - 1, calendar_time=b.calendar_times[i],
             cumulative_retention=b.retention_trajectory[i])
            for i in eachindex(b.calendar_times)]
end

Tables.istable(::Type{StructuredPopulationNeResult}) = true
Tables.rowaccess(::Type{StructuredPopulationNeResult}) = true
function Tables.rows(s::StructuredPopulationNeResult)
    return [(; deme=i, local_ne=s.local_ne[i],
             reproductive_value=s.reproductive_values[i])
            for i in eachindex(s.local_ne)]
end

# ==============================================================================
# 5. Plain-Text Base.show Formatting (ASCII-clean, zero emojis)
# ==============================================================================

function _fmt_val(x::Real; digits::Int=4)
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Inf" : "-Inf"
    return string(round(Float64(x); digits))
end

function Base.show(io::IO, ::MIME"text/plain", r::TemporalNeResult)
    println(io, "TemporalNeResult (method=:", r.method, ", Plan ", r.sampling_plan, ", t=",
            _fmt_val(r.generations; digits=2), ", loci=", r.n_loci, "):")
    println(io, "  N_{e,V} = ", _fmt_val(r.estimate.value; digits=2), " (",
            round(Int, 100 * r.ci.level), "% CI: [", _fmt_val(r.ci.lower; digits=2), ", ",
            _fmt_val(r.ci.upper; digits=2), "])")
    println(io, "  F_hat = ", _fmt_val(r.F_hat; digits=5), ", F_prime = ",
            _fmt_val(r.F_prime; digits=5), ", df = ", _fmt_val(r.df; digits=1))
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::LDNeResult)
    println(io, "LDNeResult (mating=:", r.mating_system, ", loci=", r.n_loci_used,
            ", pairs=", r.n_pairs, ", S_harm=", _fmt_val(r.mean_sample_size; digits=1),
            "):")
    println(io, "  N_e(LD) = ", _fmt_val(r.estimate.value; digits=2), " (",
            round(Int, 100 * r.ci.level), "% ", r.ci.method, " CI: [",
            _fmt_val(r.ci.lower; digits=2), ", ", _fmt_val(r.ci.upper; digits=2), "])")
    println(io, "  r2_hat = ", _fmt_val(r.r2_hat; digits=5), ", E[r2_sample] = ",
            _fmt_val(r.r2_expected_sample; digits=5), ", r2_drift = ",
            _fmt_val(r.r2_drift; digits=5))
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", b::BottleneckAnalysisResult)
    println(io, "BottleneckAnalysisResult (T=", b.total_generations, " gen, G=",
            _fmt_val(b.generation_length; digits=2), " yr, duration=",
            _fmt_val(b.calendar_duration; digits=1), " yr):")
    println(io, "  N_e(exact) = ", _fmt_val(b.exact_estimate.value; digits=2),
            ", N_e(harmonic) = ", _fmt_val(b.harmonic_estimate.value; digits=2),
            ", arithmetic mean = ", _fmt_val(b.arithmetic_mean; digits=2))
    println(io, "  Q_T = ", _fmt_val(b.cumulative_retention; digits=5), ", min N_e = ",
            _fmt_val(b.bottleneck_min_ne; digits=2), " (gen ", b.bottleneck_index, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", s::StructuredPopulationNeResult)
    println(io, "StructuredPopulationNeResult (", length(s.local_ne), " demes, N_total=",
            _fmt_val(s.total_census_size; digits=1), "):")
    println(io, "  N_{e,lambda}(global) = ",
            _fmt_val(s.global_eigenvalue_ne.value; digits=2),
            ", N_{e,lambda}(local) = ", _fmt_val(s.local_eigenvalue_ne.value; digits=2))
    println(io, "  N_{e,WB} = ", _fmt_val(s.whitlock_barton_ne; digits=2),
            ", N_{e,Wright} = ", _fmt_val(s.wright_island_ne; digits=2), ", F_ST = ",
            _fmt_val(s.fst; digits=4))
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", s::AdaptivePotentialSummary)
    println(io, "AdaptivePotentialSummary (environment=:", s.environment, "):")
    println(io, "  A(E) = ", _fmt_val(s.adaptive_variance), ", tr(G) = ",
            _fmt_val(s.trace_G), ", e(beta) = ", _fmt_val(s.evolvability), ", c(beta) = ",
            _fmt_val(s.conditional_evolvability))
    println(io, "  autonomy = ", _fmt_val(s.autonomy), ", integration = ",
            _fmt_val(s.integration), ", respondability = ", _fmt_val(s.respondability),
            ", |cos(g_max, beta)| = ", _fmt_val(s.gmax_alignment))
    if s.ne_adapt !== nothing
        println(io, "  retention_rate = ", _fmt_val(s.retention_rate),
                ", N_{e,adapt}(E) [proposed] = ", _fmt_val(s.ne_adapt.value; digits=2),
                ", N_{e,AV} = ", _fmt_val(s.ne_av.value; digits=2))
    end
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::StochasticRescueResult)
    println(io, "StochasticRescueResult (horizon=", r.horizon, ", n_reps=", r.n_reps,
            ", c_crit=", _fmt_val(critical_speed(r.model)), "):")
    println(io, "  P_persist(evo) = ", _fmt_val(r.persistence_prob),
            ", P_persist(no-evo) = ", _fmt_val(r.counterfactual_persistence_prob),
            ", rescue_prob = ", _fmt_val(r.evolutionary_rescue_prob))
    println(io, "  mean min N = ", _fmt_val(r.mean_min_abundance; digits=2),
            ", mean recovery debt = ", _fmt_val(r.mean_recovery_debt; digits=2),
            ", mean recovery time = ", _fmt_val(r.mean_time_to_recovery; digits=2))
    return nothing
end
