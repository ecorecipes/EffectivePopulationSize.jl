"""
    EffectivePopulationSizeMPMExt

Weak-dependency extension bridging `EffectivePopulationSize.jl` and
`MatrixProjectionModels.jl`: computes exact overlapping-generation Markov-chain lifetime
reproductive success (LRS) moments, cohort generation time `T_cohort`, Hill (1972) /
Waples, Antao & Luikart (2011) demographic effective population size, and `Ne/N` ratios
from `MatrixProjectionModel` and `MPMProblem`, and extends
`EcologicalInterfaces.effective_size(::DemographicEffectiveSize, ...)`.
"""
module EffectivePopulationSizeMPMExt

using EcologicalInterfaces: EcologicalInterfaces, EffectiveSizeEstimate, effective_size
using EffectivePopulationSize: DemographicEffectiveSize, EffectiveSizeDomainError
using LinearAlgebra: I, dot, eigvals
using MatrixProjectionModels: MPMProblem, MatrixProjectionModel, eigenanalysis_full

# Exact Markov-chain cohort LRS moments (Caswell 2011) and Hill (1972) /
# Waples, Antao & Luikart (2011) overlapping-generation N_e.
function _hill_cohort_ne(U::AbstractMatrix{<:Real}, R::AbstractMatrix{<:Real}, N::Real;
                         sex_ratio::Real=0.5, offspring_variance_ratio::Real=1.0,
                         ploidy::Int=2, scope::Symbol=:local)
    Nf = Float64(N)
    (isfinite(Nf) && Nf > 0.0) ||
        throw(EffectiveSizeDomainError(:N, N, "census size N must be finite and positive"))
    def = DemographicEffectiveSize(; method=:hill, sex_ratio, offspring_variance_ratio)

    Uf = Matrix{Float64}(U)
    Rf = Matrix{Float64}(R)
    A = Uf .+ Rf
    n = size(A, 1)

    ea = eigenanalysis_full(A)
    lam = Float64(ea.lambda)
    w = abs.(Float64.(ea.stable_dist))
    ws = sum(w)
    ws > 0.0 && (w ./= ws)
    v = abs.(Float64.(ea.repro_value))
    vw = dot(v, w)
    abs(vw) > eps(Float64) && (v ./= vw)

    # Cohort entry distribution c0 and per-step recruit flux b
    rw = Rf * w
    b = sum(rw)
    if b <= eps(Float64)
        est = EffectiveSizeEstimate(NaN, NaN, def; scope, timescale=:contemporary,
                                    source=:analytical, ploidy,
                                    notes="reproductive flux is zero; cohort demographic Ne undefined")
        return (; estimate=est, ne=NaN, ne_nc_ratio=NaN, lambda=lam, T_cohort=NaN,
                T_bienvenu_legendre=NaN, R0=0.0, V_k=NaN, cohort_size=0.0)
    end
    c0 = rw ./ b
    N1 = Nf * b

    # Fundamental matrix N_fund = (I - U)^-1 (requires spectral radius of U < 1)
    rho_U = maximum(abs.(eigvals(Uf)))
    rho_U < 1.0 - 1e-12 ||
        throw(EffectiveSizeDomainError(:U, rho_U,
                                       "survival matrix U must have spectral radius < 1 for finite lifespan"))
    N_fund = inv(Matrix{Float64}(I, n, n) .- Uf)

    # Stage-specific per-step fecundity f_j = sum_i R_{ij}
    f = vec(sum(Rf; dims=1))
    # First moment of LRS starting from each stage: M1' = f' * N_fund
    M1 = transpose(N_fund) * f
    R0 = dot(c0, M1)
    if R0 <= eps(Float64)
        est = EffectiveSizeEstimate(NaN, NaN, def; scope, timescale=:contemporary,
                                    source=:analytical, ploidy,
                                    notes="net reproductive rate R0 <= 0; cohort demographic Ne undefined")
        return (; estimate=est, ne=NaN, ne_nc_ratio=NaN, lambda=lam, T_cohort=NaN,
                T_bienvenu_legendre=NaN, R0, V_k=NaN, cohort_size=N1)
    end

    # Cohort generation time T_cohort = f' * (I - U)^-2 * c0 / R0
    # and Bienvenu-Legendre generation time T_BL = lambda / (v' * R * w)
    T_cohort = dot(f, N_fund * (N_fund * c0)) / R0
    repro_flux_v = dot(v, rw)
    T_bl = repro_flux_v > eps(Float64) ? lam / repro_flux_v : NaN

    # Exact trajectory second moment of expected female LRS along life-history paths:
    # M2_traj' = (f.^2 + 2 * f .* (U' * M1))' * N_fund
    rhs2 = (f .^ 2) .+ 2.0 .* (f .* (transpose(Uf) * M1))
    M2_traj = transpose(N_fund) * rhs2
    var_mu_traj = max(0.0, dot(c0, M2_traj) - R0 * R0)

    # Scale to stationary two-sex lifetime gametic output (mean k_bar = 2):
    # V_k = 2 * phi + 4 * Var(mu_traj / R0)
    phi = def.offspring_variance_ratio
    V_k = 2.0 * phi + 4.0 * (var_mu_traj / (R0 * R0))

    sex_factor = 4.0 * def.sex_ratio * (1.0 - def.sex_ratio)
    ne = sex_factor * (4.0 * N1 * T_cohort) / (V_k + 2.0)
    ret = max(0.0, 1.0 - 1.0 / (ploidy * ne))
    notes = "Hill-Caswell-Waples MPM demographic Ne (lambda=$(round(lam; digits=4)), T_c=$(round(T_cohort; digits=3)), R0=$(round(R0; digits=3)), V_k=$(round(V_k; digits=3)), Ne/N=$(round(ne / Nf; digits=3)))"
    est = EffectiveSizeEstimate(ne, ret, def; scope, timescale=:contemporary,
                                source=:analytical, ploidy, notes)
    return (; estimate=est, ne, ne_nc_ratio=ne / Nf, lambda=lam, T_cohort,
            T_bienvenu_legendre=T_bl, R0, V_k, cohort_size=N1)
end

function _demographic_ne_from_mpm(mpm::MatrixProjectionModel; N::Real, sex_ratio::Real=0.5,
                                  offspring_variance_ratio::Real=1.0, ploidy::Int=2,
                                  scope::Symbol=:local)
    return _hill_cohort_ne(mpm.U, mpm.F .+ mpm.C, N; sex_ratio, offspring_variance_ratio,
                           ploidy, scope)
end

function _demographic_ne_from_mpm(prob::MPMProblem; N::Union{Nothing,Real}=nothing,
                                  sex_ratio::Real=0.5, offspring_variance_ratio::Real=1.0,
                                  ploidy::Int=2, scope::Symbol=:local)
    M = prob.matrix
    M isa MatrixProjectionModel ||
        throw(EffectiveSizeDomainError(:matrix, typeof(M),
                                       "MPMProblem.matrix must be a MatrixProjectionModel with U, F, C components"))
    N_use = N === nothing ? sum(prob.n0) : N
    return _hill_cohort_ne(M.U, M.F .+ M.C, N_use; sex_ratio, offspring_variance_ratio,
                           ploidy, scope)
end

function EcologicalInterfaces.effective_size(def::DemographicEffectiveSize,
                                             mpm::MatrixProjectionModel; N::Real,
                                             scope::Symbol=:local, ploidy::Int=2)
    return _hill_cohort_ne(mpm.U, mpm.F .+ mpm.C, N; sex_ratio=def.sex_ratio,
                           offspring_variance_ratio=def.offspring_variance_ratio, ploidy,
                           scope).estimate
end

function EcologicalInterfaces.effective_size(def::DemographicEffectiveSize,
                                             prob::MPMProblem; N::Real=sum(prob.n0),
                                             scope::Symbol=:local, ploidy::Int=2)
    M = prob.matrix
    M isa MatrixProjectionModel ||
        throw(EffectiveSizeDomainError(:matrix, typeof(M),
                                       "MPMProblem.matrix must be a MatrixProjectionModel with U, F, C components"))
    return _hill_cohort_ne(M.U, M.F .+ M.C, N; sex_ratio=def.sex_ratio,
                           offspring_variance_ratio=def.offspring_variance_ratio, ploidy,
                           scope).estimate
end

end # module EffectivePopulationSizeMPMExt
