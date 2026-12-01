"""
    EffectivePopulationSizeMonitoringExt

Weak-dependency extension bridging `EffectivePopulationSize.jl` and
`EcologicalMonitoring.jl`: connects fitted capture–mark–recapture, abundance, integrated
population models, and monitoring survey designs to temporal and linkage-disequilibrium
`N_e` estimator variance, precision planning, and abundance-uncertainty propagation.
"""
module EffectivePopulationSizeMonitoringExt

using EcologicalInterfaces: AbstractEffectiveSizeDefinition, EffectiveSizeEstimate,
                            ProportionalEffectiveSize, effective_size, parameter_draws
using EcologicalMonitoring: AbstractMonitoringFit, ClosedCMRModel, DistanceModel,
                            IntegratedPopulationModel, NMixtureModel, POPANModel,
                            RemovalModel
using EffectivePopulationSize: EffectiveSizeDomainError, NeConfidenceInterval, ne_ci,
                               required_genetic_sample_size
using Random: AbstractRNG, Xoshiro
using Statistics: mean, quantile

function _extract_census_and_sample(fit::ClosedCMRModel)
    return (N_hat=fit.N, sample_size=Float64(fit.n_captured), source_kind=:closed_cmr)
end

function _extract_census_and_sample(fit::POPANModel)
    return (N_hat=fit.N, sample_size=Float64(fit.n_captured), source_kind=:popan)
end

function _extract_census_and_sample(fit::RemovalModel)
    return (N_hat=fit.N, sample_size=Float64(fit.total_removed), source_kind=:removal)
end

function _extract_census_and_sample(fit::NMixtureModel)
    S_max = 0.0
    for i in axes(fit.data.counts, 1)
        row_max = 0
        for j in axes(fit.data.counts, 2)
            v = fit.data.counts[i, j]
            if !ismissing(v) && v > row_max
                row_max = v
            end
        end
        S_max += row_max
    end
    return (N_hat=fit.total_abundance, sample_size=max(4.0, S_max), source_kind=:nmixture)
end

function _extract_census_and_sample(fit::DistanceModel)
    return (N_hat=fit.abundance, sample_size=Float64(fit.n_obs), source_kind=:distance)
end

function _extract_census_and_sample(fit::IntegratedPopulationModel)
    return (N_hat=fit.N_init, sample_size=max(4.0, 0.25 * fit.N_init), source_kind=:ipm)
end

function _extract_census_and_sample(design::NamedTuple)
    S_val = if haskey(design, :sample_size)
        Float64(design.sample_size)
    elseif haskey(design, :S)
        Float64(design.S)
    else
        throw(EffectiveSizeDomainError(:design, keys(design),
                                       "survey design NamedTuple must contain :S or :sample_size"))
    end
    N_val = haskey(design, :N_hat) ? Float64(design.N_hat) :
            (haskey(design, :N) ? Float64(design.N) : nothing)
    return (N_hat=N_val, sample_size=S_val, source_kind=:survey_design)
end

function _expected_ld_noise(S::Float64)
    return S >= 30.0 ? (1.0 / S + 3.19 / (S * S)) : (0.0018 + 0.907 / S + 4.44 / (S * S))
end

function _monitoring_ne_precision(fit_or_design; ne_nc_ratio::Real=0.2,
                                  ne_true::Union{Nothing,Real}=nothing,
                                  sample_size::Union{Nothing,Real}=nothing,
                                  method::Symbol=:temporal, n_loci::Integer=50,
                                  alleles_per_locus::Integer=2, generations::Real=5.0,
                                  sampling_plan::Integer=2, mating_system::Symbol=:random,
                                  target_cv::Real=0.2, level::Real=0.95, ploidy::Int=2)
    info = _extract_census_and_sample(fit_or_design)
    S = sample_size === nothing ? info.sample_size : Float64(sample_size)
    S >= 4.0 ||
        throw(EffectiveSizeDomainError(:sample_size, S,
                                       "genetic sample size S must be at least 4"))
    ne = if ne_true !== nothing
        Float64(ne_true)
    elseif info.N_hat !== nothing
        Float64(ne_nc_ratio) * info.N_hat
    else
        throw(EffectiveSizeDomainError(:ne_true, nothing,
                                       "supply `ne_true` when evaluating a survey design without an abundance estimate"))
    end
    (isfinite(ne) && ne > 0.0) ||
        throw(EffectiveSizeDomainError(:ne_true, ne, "effective size must be positive"))
    L = Int(n_loci)
    K = Int(alleles_per_locus)
    method in (:temporal, :ld) ||
        throw(EffectiveSizeDomainError(:method, method, "must be :temporal or :ld"))

    req = required_genetic_sample_size(ne; method, target_cv, n_loci=L, alleles_per_locus=K,
                                       generations, sampling_plan, census_size=info.N_hat,
                                       mating_system, ploidy)

    if method === :temporal
        t = Float64(generations)
        df = Float64(L * (K - 1))
        F_drift = t / (ploidy * ne)
        plan_corr = (sampling_plan == 1 && info.N_hat !== nothing && info.N_hat > 0.0) ?
                    (2.0 / (ploidy * info.N_hat)) : 0.0
        noise = max(0.0, 2.0 / (ploidy * S) - plan_corr)
        F_expected = F_drift + noise
        cv_inv_ne = sqrt(2.0 / df) * (F_expected / F_drift)
        var_F = 2.0 * (F_expected^2) / df
        expected_ci = ne_ci(F_expected, noise, df, t; level, ploidy)
        return (; source_kind=info.source_kind, method, census_estimate=info.N_hat,
                ne_assumed=ne, sample_size=S, df_or_pairs=df, expected_signal=F_drift,
                sampling_noise=noise, signal_to_noise=noise > 0 ? F_drift / noise : Inf,
                estimator_variance=var_F, asymptotic_cv=cv_inv_ne,
                expected_ci, recommended_sample_size=req.sample_size,
                meets_target_cv=cv_inv_ne <= Float64(target_cv))
    else
        n_pairs = Float64(div(L * (L - 1), 2))
        mult = mating_system === :monogamy ? 2.0 : 1.0
        r2_drift = mult / (3.0 * ne)
        noise = _expected_ld_noise(S)
        r2_expected = r2_drift + noise
        cv_inv_ne = sqrt(2.0 / n_pairs) * (r2_expected / r2_drift)
        var_r2 = 2.0 * (r2_expected^2) / n_pairs
        # Parametric CI mapped via 1/(3*r2_drift)
        ci_raw = ne_ci(r2_expected, noise, n_pairs, mult / 3.0; level, ploidy=1)
        expected_ci = NeConfidenceInterval(ci_raw.lower, ci_raw.upper, Float64(level),
                                           :parametric)
        return (; source_kind=info.source_kind, method, census_estimate=info.N_hat,
                ne_assumed=ne, sample_size=S, df_or_pairs=n_pairs,
                expected_signal=r2_drift, sampling_noise=noise,
                signal_to_noise=r2_drift / noise, estimator_variance=var_r2,
                asymptotic_cv=cv_inv_ne, expected_ci,
                recommended_sample_size=req.sample_size,
                meets_target_cv=cv_inv_ne <= Float64(target_cv))
    end
end

function _census_draws_from_fit(fit::AbstractMonitoringFit, n_draws::Int, rng::AbstractRNG)
    d = parameter_draws(fit; n_draws, rng)
    if haskey(d, :N)
        return Float64.(d.N)
    elseif haskey(d, :N_init)
        return Float64.(d.N_init)
    elseif fit isa NMixtureModel && haskey(d, :lambda)
        n_sites = size(fit.data.counts, 1)
        return Float64.(d.lambda) .* n_sites
    elseif fit isa DistanceModel && haskey(d, :density)
        area = fit.density > 0.0 ? (fit.abundance / fit.density) : 1.0
        return Float64.(d.density) .* area
    else
        throw(EffectiveSizeDomainError(:fit, typeof(fit),
                                       "monitoring fit does not expose abundance draws (available keys: $(keys(d)))"))
    end
end

function _effective_size_from_monitoring(fit::AbstractMonitoringFit; ne_nc_ratio::Real=0.2,
                                         definition::AbstractEffectiveSizeDefinition=ProportionalEffectiveSize(ne_nc_ratio),
                                         n_draws::Integer=500, level::Real=0.95,
                                         ploidy::Int=2, scope::Symbol=:local,
                                         rng::AbstractRNG=Xoshiro(1))
    nd = Int(n_draws)
    nd >= 10 || throw(EffectiveSizeDomainError(:n_draws, n_draws, "must be >= 10"))
    c_draws = _census_draws_from_fit(fit, nd, rng)
    ne_draws = Float64[effective_size(definition, max(1e-9, nc); scope, ploidy).value
                       for nc in c_draws]
    point_ne = mean(ne_draws)
    ret = (isfinite(point_ne) && point_ne > 0.0) ?
          max(0.0, 1.0 - 1.0 / (ploidy * point_ne)) : NaN
    alpha = 1.0 - Float64(level)
    ci = NeConfidenceInterval(quantile(ne_draws, alpha / 2.0),
                              quantile(ne_draws, 1.0 - alpha / 2.0), level,
                              :parametric_draws)
    est = EffectiveSizeEstimate(point_ne, ret, definition; scope, timescale=:contemporary,
                                source=:estimated, ploidy,
                                notes="propagated abundance uncertainty from $(nameof(typeof(fit))) ($nd draws)")
    return (; estimate=est, ci, draws=ne_draws, census_draws=c_draws)
end

end # module EffectivePopulationSizeMonitoringExt
