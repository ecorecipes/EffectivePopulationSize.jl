"""
    EffectivePopulationSizePVAExt

Weak-dependency extension bridging `EffectivePopulationSize.jl` and
`PopulationViability.jl`: converts any `EffectiveSizeEstimate`, estimator result
(`TemporalNeResult`, `LDNeResult`, `BottleneckAnalysisResult`,
`StructuredPopulationNeResult`), or `AbstractEffectiveSizeDefinition` directly into
`PopulationViability.ParametricInbreedingCoupling`, `ExtinctionVortexSpec`, and
`GeneticRescueSpec` workflows.
"""
module EffectivePopulationSizePVAExt

using EcologicalInterfaces: AbstractEffectiveSizeDefinition, EffectiveSizeEstimate,
                            ProportionalEffectiveSize
using EffectivePopulationSize: BottleneckAnalysisResult, EffectiveSizeDomainError,
                               LDNeResult, StructuredPopulationNeResult, TemporalNeResult,
                               effective_size_from_estimate
using PopulationViability: ExtinctionVortexSpec, GeneticRescueSpec,
                           LETHAL_EQUIVALENTS_JUVENILE, ParametricInbreedingCoupling,
                           StochasticPVAModel

_unwrap_ne_source(x::AbstractEffectiveSizeDefinition) = x
_unwrap_ne_source(x::EffectiveSizeEstimate) = x
_unwrap_ne_source(x::TemporalNeResult) = x.estimate
_unwrap_ne_source(x::LDNeResult) = x.estimate
_unwrap_ne_source(x::BottleneckAnalysisResult) = x.exact_estimate
_unwrap_ne_source(x::StructuredPopulationNeResult) = x.global_eigenvalue_ne

function _resolve_ne_def_and_ratio(source, census_size::Union{Nothing,Real},
                                   default_ratio::Float64)
    unwrapped = _unwrap_ne_source(source)
    if unwrapped isa AbstractEffectiveSizeDefinition
        ratio = unwrapped isa ProportionalEffectiveSize ?
                clamp(unwrapped.rho, 1e-6, 1.0) : default_ratio
        return unwrapped, ratio
    elseif unwrapped isa EffectiveSizeEstimate
        def = effective_size_from_estimate(unwrapped; census_size)
        ratio = if def isa ProportionalEffectiveSize
            clamp(def.rho, 1e-6, 1.0)
        elseif census_size !== nothing && isfinite(unwrapped.value)
            clamp(unwrapped.value / Float64(census_size), 1e-6, 1.0)
        else
            default_ratio
        end
        return def, ratio
    else
        throw(EffectiveSizeDomainError(:est_or_def, typeof(source),
                                       "expected an EffectiveSizeEstimate, AbstractEffectiveSizeDefinition, or EffectivePopulationSize result"))
    end
end

# Default matches PopulationViability.ParametricInbreedingCoupling (LETHAL_EQUIVALENTS_JUVENILE = 6.29,
# O'Grady et al. 2006 diploid 2B). Callers wanting the haploid gamete exponent B = (2B)/2 (= 3.145)
# in exp(-B * F) should pass lethal_equivalents_survival = PopulationViability.haploid_lethal_equivalents(6.29).
function _pva_inbreeding_coupling(est_or_def; census_size::Union{Nothing,Real}=nothing,
                                  lethal_equivalents_survival::Real=LETHAL_EQUIVALENTS_JUVENILE,
                                  lethal_equivalents_fecundity::Real=0.0,
                                  generation_length::Real=1.0,
                                  initial_inbreeding::Real=0.0, purging_rate::Real=0.0,
                                  affected_survival_stages=nothing,
                                  fallback_ne_nc_ratio::Real=0.2)
    def, ratio = _resolve_ne_def_and_ratio(est_or_def, census_size,
                                           Float64(fallback_ne_nc_ratio))
    return ParametricInbreedingCoupling(; lethal_equivalents_survival,
                                        lethal_equivalents_fecundity, ne_nc_ratio=ratio,
                                        ne_definition=def, generation_length,
                                        initial_inbreeding, purging_rate,
                                        affected_survival_stages)
end

function _pva_extinction_vortex_spec(demography::StochasticPVAModel, est_or_def; n0,
                                     census_size::Union{Nothing,Real}=nothing,
                                     lethal_equivalents_survival::Real=LETHAL_EQUIVALENTS_JUVENILE,
                                     lethal_equivalents_fecundity::Real=0.0,
                                     generation_length::Real=1.0,
                                     initial_inbreeding::Real=0.0, purging_rate::Real=0.0,
                                     horizon::Integer=50, n_reps::Integer=500,
                                     quasi_extinction_threshold::Real=1,
                                     affected_survival_stages=nothing, conf::Real=0.95,
                                     store_trajectories::Bool=false)
    nc = census_size === nothing ?
         (n0 isa AbstractVector ? Float64(sum(n0)) : Float64(n0)) :
         Float64(census_size)
    coupling = _pva_inbreeding_coupling(est_or_def; census_size=nc,
                                        lethal_equivalents_survival,
                                        lethal_equivalents_fecundity, generation_length,
                                        initial_inbreeding, purging_rate,
                                        affected_survival_stages)
    return ExtinctionVortexSpec(demography; genetics=coupling, n0, horizon, n_reps,
                                quasi_extinction_threshold, affected_survival_stages, conf,
                                store_trajectories)
end

function _pva_genetic_rescue_spec(demography::StochasticPVAModel, est_or_def; n0,
                                  census_size::Union{Nothing,Real}=nothing,
                                  lethal_equivalents_survival::Real=LETHAL_EQUIVALENTS_JUVENILE,
                                  lethal_equivalents_fecundity::Real=0.0,
                                  generation_length::Real=1.0,
                                  initial_inbreeding::Real=0.0, purging_rate::Real=0.0,
                                  horizon::Integer=50, n_reps::Integer=500,
                                  quasi_extinction_threshold::Real=1,
                                  recovery_threshold::Union{Nothing,Real}=nothing,
                                  pulse_size::Real=5,
                                  migrant_times::AbstractVector{<:Integer}=Int[],
                                  frequency::Integer=0, start_time::Integer=1,
                                  trigger_n::Real=0.0, trigger_f::Real=1.0,
                                  cooldown::Integer=1, max_events::Integer=horizon,
                                  migrant_stage::Integer=size(demography.U, 1),
                                  outbreeding_penalty::Real=0.0,
                                  affected_survival_stages=nothing, conf::Real=0.95)
    nc = census_size === nothing ?
         (n0 isa AbstractVector ? Float64(sum(n0)) : Float64(n0)) :
         Float64(census_size)
    coupling = _pva_inbreeding_coupling(est_or_def; census_size=nc,
                                        lethal_equivalents_survival,
                                        lethal_equivalents_fecundity, generation_length,
                                        initial_inbreeding, purging_rate,
                                        affected_survival_stages)
    return GeneticRescueSpec(demography; genetics=coupling, n0, horizon, n_reps,
                             quasi_extinction_threshold, recovery_threshold, pulse_size,
                             migrant_times, frequency, start_time, trigger_n, trigger_f,
                             cooldown, max_events, migrant_stage, outbreeding_penalty,
                             affected_survival_stages, conf)
end

end # module EffectivePopulationSizePVAExt
