"""
    EffectivePopulationSizeIPMExt

Weak-dependency extension bridging `EffectivePopulationSize.jl` and
`IntegralProjectionModels.jl`: computes continuous-stage overlapping-generation
demographic effective population size (Hill 1972; Caswell 2011; Waples, Antao & Luikart
2011) from `IntegralProjectionModels` survival (`PKernel`) and fecundity (`FKernel`)
subkernels, `ComposedKernel`, and `IPMProblem`, and extends
`EcologicalInterfaces.effective_size(::DemographicEffectiveSize, ...)`.
"""
module EffectivePopulationSizeIPMExt

using EcologicalInterfaces: EcologicalInterfaces, EffectiveSizeEstimate, effective_size
using EffectivePopulationSize: DemographicEffectiveSize, EffectiveSizeDomainError
using IntegralProjectionModels: AbstractIPMKernel, ComposedKernel, FKernel, IPMProblem,
                                PKernel, eigenanalysis_full, materialize
using LinearAlgebra: I, dot, eigvals

function _extract_ipm_pf(k::ComposedKernel)
    P_mat = nothing
    F_mat = nothing
    for sub in k.subkernels
        M = Matrix{Float64}(materialize(sub))
        if sub isa PKernel
            P_mat = P_mat === nothing ? M : (P_mat .+ M)
        elseif sub isa FKernel
            F_mat = F_mat === nothing ? M : (F_mat .+ M)
        else
            throw(EffectiveSizeDomainError(:kernel, typeof(sub),
                                           "ComposedKernel contains subkernel $(typeof(sub)) that is neither PKernel nor FKernel; pass (P, F) explicitly"))
        end
    end
    (P_mat !== nothing && F_mat !== nothing) ||
        throw(EffectiveSizeDomainError(:kernel, k,
                                       "ComposedKernel must contain at least one PKernel and one FKernel"))
    return P_mat, F_mat
end

function _ipm_hill_ne(P::AbstractMatrix{<:Real}, F::AbstractMatrix{<:Real}, N::Real;
                      sex_ratio::Real=0.5, offspring_variance_ratio::Real=1.0,
                      ploidy::Int=2, scope::Symbol=:local)
    Nf = Float64(N)
    (isfinite(Nf) && Nf > 0.0) ||
        throw(EffectiveSizeDomainError(:N, N, "census size N must be finite and positive"))
    def = DemographicEffectiveSize(; method=:hill, sex_ratio, offspring_variance_ratio)

    Pf = Matrix{Float64}(P)
    Ff = Matrix{Float64}(F)
    K = Pf .+ Ff
    n = size(K, 1)

    ea = eigenanalysis_full(K)
    lam = Float64(ea.lambda)
    w = abs.(Float64.(ea.stable_dist))
    ws = sum(w)
    ws > 0.0 && (w ./= ws)
    v = abs.(Float64.(ea.repro_value))
    vw = dot(v, w)
    abs(vw) > eps(Float64) && (v ./= vw)

    fw = Ff * w
    b = sum(fw)
    if b <= eps(Float64)
        est = EffectiveSizeEstimate(NaN, NaN, def; scope, timescale=:contemporary,
                                    source=:analytical, ploidy,
                                    notes="reproductive flux is zero; continuous-stage IPM demographic Ne undefined")
        return (; estimate=est, ne=NaN, ne_nc_ratio=NaN, lambda=lam, T_cohort=NaN,
                T_bienvenu_legendre=NaN, R0=0.0, V_k=NaN, cohort_size=0.0, n_mesh=n)
    end
    c0 = fw ./ b
    N1 = Nf * b

    rho_P = maximum(abs.(eigvals(Pf)))
    rho_P < 1.0 - 1e-12 ||
        throw(EffectiveSizeDomainError(:P, rho_P,
                                       "survival kernel P must have spectral radius < 1 for finite lifespan"))
    N_fund = inv(Matrix{Float64}(I, n, n) .- Pf)

    f_vec = vec(sum(Ff; dims=1))
    M1 = transpose(N_fund) * f_vec
    R0 = dot(c0, M1)
    if R0 <= eps(Float64)
        est = EffectiveSizeEstimate(NaN, NaN, def; scope, timescale=:contemporary,
                                    source=:analytical, ploidy,
                                    notes="net reproductive rate R0 <= 0; IPM demographic Ne undefined")
        return (; estimate=est, ne=NaN, ne_nc_ratio=NaN, lambda=lam, T_cohort=NaN,
                T_bienvenu_legendre=NaN, R0, V_k=NaN, cohort_size=N1, n_mesh=n)
    end

    T_cohort = dot(f_vec, N_fund * (N_fund * c0)) / R0
    repro_flux_v = dot(v, fw)
    T_bl = repro_flux_v > eps(Float64) ? lam / repro_flux_v : NaN

    rhs2 = (f_vec .^ 2) .+ 2.0 .* (f_vec .* (transpose(Pf) * M1))
    M2_traj = transpose(N_fund) * rhs2
    var_mu_traj = max(0.0, dot(c0, M2_traj) - R0 * R0)

    phi = def.offspring_variance_ratio
    V_k = 2.0 * phi + 4.0 * (var_mu_traj / (R0 * R0))

    sex_factor = 4.0 * def.sex_ratio * (1.0 - def.sex_ratio)
    ne = sex_factor * (4.0 * N1 * T_cohort) / (V_k + 2.0)
    ret = max(0.0, 1.0 - 1.0 / (ploidy * ne))
    notes = "continuous-stage Hill-Waples IPM demographic Ne (n_mesh=$n, lambda=$(round(lam; digits=4)), T_c=$(round(T_cohort; digits=3)), R0=$(round(R0; digits=3)), V_k=$(round(V_k; digits=3)))"
    est = EffectiveSizeEstimate(ne, ret, def; scope, timescale=:contemporary,
                                source=:analytical, ploidy, notes)
    return (; estimate=est, ne, ne_nc_ratio=ne / Nf, lambda=lam, T_cohort,
            T_bienvenu_legendre=T_bl, R0, V_k, cohort_size=N1, n_mesh=n)
end

function _demographic_ne_from_ipm(k::ComposedKernel; N::Real, sex_ratio::Real=0.5,
                                  offspring_variance_ratio::Real=1.0, ploidy::Int=2,
                                  scope::Symbol=:local)
    P, F = _extract_ipm_pf(k)
    return _ipm_hill_ne(P, F, N; sex_ratio, offspring_variance_ratio, ploidy, scope)
end

function _demographic_ne_from_ipm(P::AbstractIPMKernel, F::AbstractIPMKernel; N::Real,
                                  sex_ratio::Real=0.5, offspring_variance_ratio::Real=1.0,
                                  ploidy::Int=2, scope::Symbol=:local)
    return _ipm_hill_ne(materialize(P), materialize(F), N; sex_ratio,
                        offspring_variance_ratio, ploidy, scope)
end

function _demographic_ne_from_ipm(prob::IPMProblem; N::Union{Nothing,Real}=nothing,
                                  sex_ratio::Real=0.5, offspring_variance_ratio::Real=1.0,
                                  ploidy::Int=2, scope::Symbol=:local)
    prob.kernel isa ComposedKernel ||
        throw(EffectiveSizeDomainError(:kernel, typeof(prob.kernel),
                                       "IPMProblem.kernel must be a ComposedKernel separating PKernel and FKernel"))
    N_use = N === nothing ? sum(prob.n0) : N
    P, F = _extract_ipm_pf(prob.kernel)
    return _ipm_hill_ne(P, F, N_use; sex_ratio, offspring_variance_ratio, ploidy, scope)
end

function EcologicalInterfaces.effective_size(def::DemographicEffectiveSize,
                                             k::ComposedKernel; N::Real,
                                             scope::Symbol=:local, ploidy::Int=2)
    P, F = _extract_ipm_pf(k)
    return _ipm_hill_ne(P, F, N; sex_ratio=def.sex_ratio,
                        offspring_variance_ratio=def.offspring_variance_ratio, ploidy,
                        scope).estimate
end

function EcologicalInterfaces.effective_size(def::DemographicEffectiveSize,
                                             P::AbstractIPMKernel, F::AbstractIPMKernel;
                                             N::Real, scope::Symbol=:local, ploidy::Int=2)
    return _ipm_hill_ne(materialize(P), materialize(F), N; sex_ratio=def.sex_ratio,
                        offspring_variance_ratio=def.offspring_variance_ratio, ploidy,
                        scope).estimate
end

function EcologicalInterfaces.effective_size(def::DemographicEffectiveSize,
                                             prob::IPMProblem; N::Real=sum(prob.n0),
                                             scope::Symbol=:local, ploidy::Int=2)
    prob.kernel isa ComposedKernel ||
        throw(EffectiveSizeDomainError(:kernel, typeof(prob.kernel),
                                       "IPMProblem.kernel must be a ComposedKernel separating PKernel and FKernel"))
    P, F = _extract_ipm_pf(prob.kernel)
    return _ipm_hill_ne(P, F, N; sex_ratio=def.sex_ratio,
                        offspring_variance_ratio=def.offspring_variance_ratio, ploidy,
                        scope).estimate
end

end # module EffectivePopulationSizeIPMExt
