# Temporal bottlenecks and spatially structured / metapopulation effective population size:
# - Exact multi-generation variance retention Q_T vs harmonic mean, timing sensitivity,
#   and calendar-time conversion via generation length G
# - Exact Wright-Maruyama / Whitlock-Barton (1997) metapopulation N_e and F_ST
# - Exact Hossjer-Laikre-Ryman (2016) IBD transition-matrix eigenvalue effective size

# ==============================================================================
# 1. Temporal Bottlenecks & Multi-Generation Retention
# ==============================================================================

"""
    BottleneckAnalysisResult

Comprehensive analysis of a fluctuating or bottlenecked per-generation effective size
trajectory `N_e(t)`, contrasting exact cumulative neutral retention ``Q_T`` against the
classical harmonic-mean approximation and converting generations into calendar time.
"""
struct BottleneckAnalysisResult
    exact_estimate::EffectiveSizeEstimate{TemporalHarmonicEffectiveSize{InbreedingEffectiveSize}}
    harmonic_estimate::EffectiveSizeEstimate{TemporalHarmonicEffectiveSize{InbreedingEffectiveSize}}
    arithmetic_mean::Float64
    cumulative_retention::Float64
    total_generations::Int
    calendar_duration::Float64
    generation_length::Float64
    bottleneck_min_ne::Float64
    bottleneck_index::Int
    relative_harmonic_error::Float64
    retention_trajectory::Vector{Float64}
    calendar_times::Vector{Float64}
end

"""
    bottleneck_ne(ne_series::AbstractVector{<:Real}; generation_length=1.0, ploidy=2,
                  scope=:local, source=:estimated) -> BottleneckAnalysisResult

Analyse a multi-generation sequence of per-generation effective sizes `ne_series` over `T`
generations:

- Computes exact cumulative neutral variance retention
  ``Q_T = \\prod_{t=1}^T (1 - 1 / (\\text{ploidy} \\cdot N_e(t)))`` and exact equivalent
  constant effective size ``N_e^{(T)} = 1 / (\\text{ploidy} (1 - Q_T^{1/T}))``.
- Compares against the classical harmonic-mean approximation and arithmetic mean, quantifying
  `relative_harmonic_error = (N_e_harm - N_e_exact) / N_e_exact`.
- Converts generational time into calendar time via `generation_length` (``G`` years per
  generation).
"""
function bottleneck_ne(ne_series::AbstractVector{<:Real}; generation_length::Real=1.0,
                       ploidy::Int=2, scope::Symbol=:local, source::Symbol=:estimated)
    isempty(ne_series) &&
        throw(EffectiveSizeDomainError(:ne_series, ne_series, "must be non-empty"))
    G = _check_positive(generation_length, :generation_length)
    p = _check_ploidy(ploidy)
    T = length(ne_series)
    nes = Float64[_check_positive(x, :ne_series) for x in ne_series]

    ret_traj = Vector{Float64}(undef, T + 1)
    ret_traj[1] = 1.0
    for t in 1:T
        step_ret = isinf(nes[t]) ? 1.0 : (1.0 - 1.0 / (p * nes[t]))
        step_ret >= 0.0 ||
            throw(EffectiveSizeDomainError(:ne_series, nes[t],
                                           "per-generation retention 1 - 1/(ploidy*Ne) < 0 at t=$t"))
        ret_traj[t + 1] = ret_traj[t] * step_ret
    end
    Q_T = ret_traj[end]
    cal_times = Float64[Float64(k) * G for k in 0:T]

    def_exact = TemporalHarmonicEffectiveSize(InbreedingEffectiveSize(); exact=true)
    def_harm = TemporalHarmonicEffectiveSize(InbreedingEffectiveSize(); exact=false)
    est_exact = cumulative_effective_size(nes; exact=true, ploidy=p, definition=def_exact,
                                          scope, source,
                                          notes="exact multi-generation bottleneck retention (T=$T, G=$G)")
    est_harm = cumulative_effective_size(nes; exact=false, ploidy=p, definition=def_harm,
                                         scope, source,
                                         notes="harmonic-mean bottleneck approximation (T=$T, G=$G)")
    arith = mean(nes)
    min_ne, min_idx = findmin(nes)
    rel_err = (isfinite(est_exact.value) && est_exact.value > 0.0 &&
               isfinite(est_harm.value)) ?
              (est_harm.value - est_exact.value) / est_exact.value : 0.0

    return BottleneckAnalysisResult(est_exact, est_harm, arith, Q_T, T, T * G, G, min_ne,
                                    min_idx, rel_err, ret_traj, cal_times)
end

"""
    bottleneck_calendar_retention(ne::Real, calendar_years::Real; generation_length=1.0,
                                  ploidy=2) -> NamedTuple

Compute expected neutral genetic variance retention over `calendar_years` for a species
with generation length `generation_length` (years per generation) and constant effective
size `ne`:

```math
T = \\frac{\\text{calendar\\_years}}{G}, \\qquad
Q(T) = \\left(1 - \\frac{1}{\\text{ploidy} \\cdot N_e}\\right)^T.
```

Returns `(; generations, retention, inbreeding_increase, annual_decay_rate)`.
"""
function bottleneck_calendar_retention(ne::Real, calendar_years::Real;
                                       generation_length::Real=1.0, ploidy::Int=2)
    nef = _check_positive(ne, :ne)
    yrs = _check_nonnegative(calendar_years, :calendar_years)
    G = _check_positive(generation_length, :generation_length)
    p = _check_ploidy(ploidy)
    T = yrs / G
    step_ret = isinf(nef) ? 1.0 : (1.0 - 1.0 / (p * nef))
    step_ret >= 0.0 ||
        throw(EffectiveSizeDomainError(:ne, ne, "1 - 1/(ploidy*ne) must be nonnegative"))
    Q = step_ret^T
    annual_decay = 1.0 - step_ret^(1.0 / G)
    return (; generations=T, retention=Q, inbreeding_increase=1.0 - Q,
            annual_decay_rate=annual_decay)
end

# ==============================================================================
# 2. Spatially Structured & Metapopulation N_e
# ==============================================================================

"""
    StructuredPopulationSpec(deme_sizes, migration; local_ne=deme_sizes, ploidy=2,
                             deme_names=nothing)

Specification of a geographically subdivided population or metapopulation with `d` demes:

- `deme_sizes::Vector{Float64}`: census size ``N_i > 0`` of each deme.
- `migration::Matrix{Float64}`: `d × d` row-stochastic backward migration matrix ``M``,
  where ``M_{ij}`` is the probability that a randomly chosen gene copy in deme `i`
  descended from a parent in deme `j` in the previous generation (each row sums to `1`).
- `local_ne::Vector{Float64}`: within-deme effective population sizes ``N_{e,i} > 0``
  (defaults to `deme_sizes`).
- `ploidy::Int`: ploidy convention (default `2`).
- `deme_names::Vector{Symbol}`: optional deme labels.
"""
struct StructuredPopulationSpec
    deme_sizes::Vector{Float64}
    migration::Matrix{Float64}
    local_ne::Vector{Float64}
    ploidy::Int
    deme_names::Vector{Symbol}
end

function StructuredPopulationSpec(deme_sizes::AbstractVector{<:Real},
                                  migration::AbstractMatrix{<:Real};
                                  local_ne::Union{Nothing,AbstractVector{<:Real}}=nothing,
                                  ploidy::Integer=2,
                                  deme_names::Union{Nothing,
                                                    AbstractVector{<:Union{Symbol,
                                                                           AbstractString}}}=nothing)
    d = length(deme_sizes)
    d >= 1 || throw(EffectiveSizeDomainError(:deme_sizes, deme_sizes,
                                             "must contain at least 1 deme"))
    sizes = Float64[_check_positive(x, :deme_sizes) for x in deme_sizes]
    size(migration) == (d, d) ||
        throw(DimensionMismatch("migration matrix size $(size(migration)) must be ($d, $d)"))
    M = Matrix{Float64}(migration)
    for i in 1:d
        row_sum = 0.0
        for j in 1:d
            mij = M[i, j]
            (isfinite(mij) && 0.0 <= mij <= 1.0) ||
                throw(EffectiveSizeDomainError(:migration, mij,
                                               "migration entries must lie in [0, 1]"))
            row_sum += mij
        end
        abs(row_sum - 1.0) <= 1e-6 ||
            throw(EffectiveSizeDomainError(:migration, row_sum,
                                           "row $i of backward migration matrix must sum to 1 (got $row_sum)"))
        M[i, :] ./= row_sum
    end
    lne = local_ne === nothing ? copy(sizes) :
    begin
        length(local_ne) == d ||
            throw(DimensionMismatch("local_ne length ($(length(local_ne))) must match number of demes ($d)"))
        Float64[_check_positive(x, :local_ne) for x in local_ne]
    end
    p = _check_ploidy(ploidy)
    for i in 1:d
        (1.0 - 1.0 / (p * lne[i])) >= 0.0 ||
            throw(EffectiveSizeDomainError(:local_ne, lne[i],
                                           "local_ne[$i] is too small for ploidy=$p"))
    end
    names_vec = if deme_names === nothing
        [Symbol("deme_$i") for i in 1:d]
    else
        length(deme_names) == d ||
            throw(DimensionMismatch("deme_names length must match number of demes ($d)"))
        Symbol[Symbol(nm) for nm in deme_names]
    end
    return StructuredPopulationSpec(sizes, M, lne, p, names_vec)
end

# Map unordered pair (i, j) with 1 <= i <= j <= d to compact index in 1:(d*(d+1)÷2).
@inline function _pair_index(i::Int, j::Int, d::Int)
    a, b = i <= j ? (i, j) : (j, i)
    return (a - 1) * d - div((a - 1) * (a - 2), 2) + (b - a + 1)
end

"""
    ibd_transition_matrix(spec::StructuredPopulationSpec) -> Matrix{Float64}

Construct the exact ``m \\times m`` (``m = d(d+1)/2``) non-IBD (heterozygosity) transition
matrix ``\\mathbf{T}`` governing pairs of gene copies ``(i \\le j)`` across the `d` demes
of `spec` under backward migration ``M`` and local drift ``1 / (\\text{ploidy} \\cdot N_{e,k})``:

```math
H_{ij}^{(t+1)} = \\sum_{k=1}^d \\sum_{l=1}^d M_{ik} M_{jl}
\\left(1 - \\delta_{kl} \\frac{1}{\\text{ploidy} \\cdot N_{e,k}}\\right) H_{kl}^{(t)}.
```

Its leading eigenvalue ``\\lambda_{\\max}`` equals the leading non-unit eigenvalue of the
full identity-by-descent Markov transition matrix (Hössjer, Laikre & Ryman 2016) and
defines the exact metapopulation eigenvalue effective size
``N_{e,\\lambda} = 1 / (\\text{ploidy} (1 - \\lambda_{\\max}))``.
"""
function ibd_transition_matrix(spec::StructuredPopulationSpec)
    d = length(spec.deme_sizes)
    m = div(d * (d + 1), 2)
    T = zeros(Float64, m, m)
    M = spec.migration
    p = spec.ploidy
    drift_keep = Float64[isinf(ne) ? 1.0 : (1.0 - 1.0 / (p * ne)) for ne in spec.local_ne]

    @inbounds for i in 1:d, j in i:d
        row = _pair_index(i, j, d)
        for k in 1:d
            mik = M[i, k]
            mik == 0.0 && continue
            for l in 1:d
                mjl = M[j, l]
                mjl == 0.0 && continue
                col = _pair_index(k, l, d)
                keep = (k == l) ? drift_keep[k] : 1.0
                T[row, col] += mik * mjl * keep
            end
        end
    end
    return T
end

# Compute leading left eigenvector v of row-stochastic migration matrix M (v' * M = v', sum(v) = 1).
function _deme_reproductive_values(M::Matrix{Float64}, deme_sizes::Vector{Float64})
    d = size(M, 1)
    d == 1 && return Float64[1.0]
    F = eigen(transpose(M))
    # Find eigenvalue closest to 1.0
    idx = argmin([abs(v - 1.0) for v in F.values])
    # Check if there are multiple eigenvalues == 1 (reducible / disconnected demes)
    unit_count = count(v -> abs(v - 1.0) < 1e-9, F.values)
    if unit_count > 1
        # Weight by census proportion when demes are disconnected
        w = deme_sizes ./ sum(deme_sizes)
        return w
    end
    v = real.(F.vectors[:, idx])
    if sum(v) < 0.0
        v .= .-v
    end
    v .= max.(0.0, v)
    s = sum(v)
    return s > 0.0 ? (v ./ s) : (deme_sizes ./ sum(deme_sizes))
end

"""
    StructuredPopulationNeResult

Summary of structured/metapopulation effective population size analyses for a
[`StructuredPopulationSpec`](@ref).

# Fields
- `global_eigenvalue_ne::EffectiveSizeEstimate{EigenvalueEffectiveSize}`: exact global
  Hössjer–Laikre–Ryman (2016) eigenvalue effective size from the non-IBD transition matrix.
- `local_eigenvalue_ne::EffectiveSizeEstimate{EigenvalueEffectiveSize}`: local-scope
  harmonic/weighted effective size reflecting within-deme drift.
- `inbreeding_ne::EffectiveSizeEstimate{InbreedingEffectiveSize}`: metapopulation
  inbreeding effective size.
- `variance_ne::EffectiveSizeEstimate{VarianceEffectiveSize}`: metapopulation variance
  effective size (Whitlock & Barton 1997 reproductive-value closure).
- `whitlock_barton_ne::Float64`: strong-migration Whitlock–Barton (1997) effective size
  ``(\\sum_i v_i^2 / N_{e,i})^{-1}``.
- `wright_island_ne::Float64`: Wright–Maruyama effective size ``(\\sum_i N_{e,i}) / (1 - F_{ST})``.
- `leading_eigenvalue::Float64`: exact leading eigenvalue ``\\lambda_{\\max}`` of
  [`ibd_transition_matrix`](@ref).
- `fst::Float64`: quasi-stationary differentiation ``F_{ST} = 1 - H_S / H_T`` from the
  leading right eigenvector of the non-IBD transition matrix.
- `reproductive_values::Vector{Float64}`: deme reproductive values ``v_i`` (`v' M = v'`).
- `local_ne::Vector{Float64}`: input local deme effective sizes.
- `total_census_size::Float64`: ``\\sum_i N_i``.
"""
struct StructuredPopulationNeResult
    global_eigenvalue_ne::EffectiveSizeEstimate{EigenvalueEffectiveSize}
    local_eigenvalue_ne::EffectiveSizeEstimate{EigenvalueEffectiveSize}
    inbreeding_ne::EffectiveSizeEstimate{InbreedingEffectiveSize}
    variance_ne::EffectiveSizeEstimate{VarianceEffectiveSize}
    whitlock_barton_ne::Float64
    wright_island_ne::Float64
    leading_eigenvalue::Float64
    fst::Float64
    reproductive_values::Vector{Float64}
    local_ne::Vector{Float64}
    total_census_size::Float64
end

"""
    eigenvalue_ne(spec::StructuredPopulationSpec; scope=:global) -> EffectiveSizeEstimate

Compute the exact Hössjer–Laikre–Ryman (2016) eigenvalue effective population size from
the non-IBD transition matrix [`ibd_transition_matrix`](@ref) of `spec`.

- `scope = :global` (default): asymptotic metapopulation effective size
  ``N_{e,\\lambda} = 1 / (\\text{ploidy} (1 - \\lambda_{\\max}))`` (returns `Inf` if
  subpopulations are completely isolated so between-deme diversity never coalesces).
- `scope = :local`: within-deme effective size computed from the census-weighted harmonic
  mean of local deme effective sizes (reflecting local drift rather than metapopulation
  persistence).
"""
function eigenvalue_ne(spec::StructuredPopulationSpec; scope::Symbol=:global)
    scope in (:global, :local, :metapopulation, :deme) ||
        throw(EffectiveSizeDomainError(:scope, scope,
                                       "must be :global, :metapopulation, :local, or :deme"))
    p = spec.ploidy
    if scope === :local || scope === :deme
        w = spec.deme_sizes ./ sum(spec.deme_sizes)
        # Census-weighted harmonic mean local Ne (average local drift rate = sum(w_i / (p * Ne_i)))
        mean_drift = sum(w[i] / (p * spec.local_ne[i]) for i in eachindex(w))
        lam_loc = max(0.0, 1.0 - mean_drift)
        ne_loc = mean_drift == 0.0 ? Inf : 1.0 / (p * mean_drift)
        return EffectiveSizeEstimate(ne_loc, lam_loc, EigenvalueEffectiveSize(); scope,
                                     timescale=:multi_generation, source=:analytical,
                                     ploidy=p,
                                     notes="local-scope census-weighted within-deme effective size across $(length(spec.deme_sizes)) demes")
    end
    T = ibd_transition_matrix(spec)
    vals = eigvals(T)
    lam_max = clamp(maximum(real.(vals)), 0.0, 1.0)
    if (1.0 - lam_max) <= 1e-14
        return EffectiveSizeEstimate(Inf, 1.0, EigenvalueEffectiveSize(); scope,
                                     timescale=:multi_generation, source=:analytical,
                                     ploidy=p,
                                     notes="isolated demes (lambda_max == 1); global diversity never completely lost")
    end
    ne_glob = 1.0 / (p * (1.0 - lam_max))
    return EffectiveSizeEstimate(ne_glob, lam_max, EigenvalueEffectiveSize(); scope,
                                 timescale=:multi_generation, source=:analytical, ploidy=p,
                                 notes="exact Hossjer-Laikre-Ryman transition-matrix eigenvalue Ne (lambda=$(round(lam_max; sigdigits=6)))")
end

"""
    metapopulation_ne(spec::StructuredPopulationSpec) -> StructuredPopulationNeResult

Compute exact and analytical metapopulation effective population sizes and quasi-stationary
genetic differentiation ``F_{ST}`` for `spec`, combining:

1. Exact Hössjer–Laikre–Ryman (2016) transition-matrix [`eigenvalue_ne`](@ref) (`:global`
   and `:local` scopes).
2. Quasi-stationary ``F_{ST} = 1 - H_S / H_T`` extracted from the leading eigenvector of
   [`ibd_transition_matrix`](@ref).
3. Whitlock & Barton (1997) reproductive-value effective size
   ``N_{e,\\text{WB}} = (\\sum_i v_i^2 / N_{e,i})^{-1}`` capturing source–sink asymmetry.
4. Wright–Maruyama subdivided effective size ``N_{e,\\text{Wright}} = (\\sum_i N_{e,i}) / (1 - F_{ST})``.
"""
function metapopulation_ne(spec::StructuredPopulationSpec)
    d = length(spec.deme_sizes)
    p = spec.ploidy
    T = ibd_transition_matrix(spec)
    F = eigen(T)
    rvals = real.(F.values)
    idx_max = argmax(rvals)
    lam_max = clamp(rvals[idx_max], 0.0, 1.0)

    # Extract quasi-stationary heterozygosity matrix H* from leading right eigenvector
    hvec = real.(F.vectors[:, idx_max])
    if sum(hvec) < 0.0
        hvec .= .-hvec
    end
    hvec .= max.(0.0, hvec)
    H_mat = zeros(Float64, d, d)
    for i in 1:d, j in i:d
        val = hvec[_pair_index(i, j, d)]
        H_mat[i, j] = val
        H_mat[j, i] = val
    end

    N_tot = sum(spec.deme_sizes)
    w = spec.deme_sizes ./ N_tot
    H_S = sum(w[i] * H_mat[i, i] for i in 1:d)
    H_T = sum(w[i] * w[j] * H_mat[i, j] for i in 1:d, j in 1:d)
    fst = if d == 1
        0.0
    elseif (1.0 - lam_max) <= 1e-14
        1.0
    elseif H_T > 0.0
        clamp(1.0 - H_S / H_T, 0.0, 1.0)
    else
        0.0
    end

    v = _deme_reproductive_values(spec.migration, spec.deme_sizes)
    # Whitlock & Barton (1997) strong-migration reproductive-value closure
    wb_denom = sum((v[i]^2) / spec.local_ne[i] for i in 1:d)
    ne_wb = wb_denom > 0.0 ? 1.0 / wb_denom : Inf
    sum_lne = sum(spec.local_ne)
    ne_wright = fst < 1.0 ? sum_lne / (1.0 - fst) : Inf

    glob_est = eigenvalue_ne(spec; scope=:global)
    loc_est = eigenvalue_ne(spec; scope=:local)

    # Global inbreeding Ne matches asymptotic heterozygosity decay (eigenvalue Ne);
    # variance Ne incorporates Whitlock-Barton reproductive-value weighting and F_ST.
    ne_inb_val = glob_est.value
    inb_ret = isinf(ne_inb_val) ? 1.0 : max(0.0, 1.0 - 1.0 / (p * ne_inb_val))
    inb_est = EffectiveSizeEstimate(ne_inb_val, inb_ret, InbreedingEffectiveSize();
                                    scope=:metapopulation, timescale=:multi_generation,
                                    source=:analytical, ploidy=p,
                                    notes="metapopulation inbreeding Ne (F_ST=$(round(fst; digits=4)))")
    ne_var_val = fst < 1.0 ? ne_wb / (1.0 - fst) : Inf
    var_ret = isinf(ne_var_val) ? 1.0 : max(0.0, 1.0 - 1.0 / (p * ne_var_val))
    var_est = EffectiveSizeEstimate(ne_var_val, var_ret, VarianceEffectiveSize();
                                    scope=:metapopulation, timescale=:multi_generation,
                                    source=:analytical, ploidy=p,
                                    notes="Whitlock-Barton metapopulation variance Ne (F_ST=$(round(fst; digits=4)))")

    return StructuredPopulationNeResult(glob_est, loc_est, inb_est, var_est, ne_wb,
                                        ne_wright, lam_max, fst, v, copy(spec.local_ne),
                                        N_tot)
end

function EcologicalInterfaces.effective_size(::EigenvalueEffectiveSize,
                                             spec::StructuredPopulationSpec;
                                             scope::Symbol=:global)
    return eigenvalue_ne(spec; scope)
end

function EcologicalInterfaces.effective_size(::InbreedingEffectiveSize,
                                             spec::StructuredPopulationSpec;
                                             scope::Symbol=:metapopulation)
    if scope === :local || scope === :deme
        loc = eigenvalue_ne(spec; scope)
        return EffectiveSizeEstimate(loc.value, loc.retention_rate,
                                     InbreedingEffectiveSize(); scope,
                                     timescale=:contemporary, source=:analytical,
                                     ploidy=spec.ploidy, notes=loc.notes)
    end
    return metapopulation_ne(spec).inbreeding_ne
end

function EcologicalInterfaces.effective_size(::VarianceEffectiveSize,
                                             spec::StructuredPopulationSpec;
                                             scope::Symbol=:metapopulation)
    if scope === :local || scope === :deme
        loc = eigenvalue_ne(spec; scope)
        return EffectiveSizeEstimate(loc.value, loc.retention_rate,
                                     VarianceEffectiveSize(); scope,
                                     timescale=:contemporary, source=:analytical,
                                     ploidy=spec.ploidy, notes=loc.notes)
    end
    return metapopulation_ne(spec).variance_ne
end

"""
    gp_transfer_accuracy(r_within::Real, fst::Real; decay_rate=2.5) -> Float64
    gp_transfer_accuracy(r_within::Real, res::StructuredPopulationNeResult;
                         decay_rate=2.5) -> Float64
    gp_transfer_accuracy(r_within::Real, spec::StructuredPopulationSpec;
                         decay_rate=2.5) -> Float64

Predict cross-population genomic prediction (GP) transfer accuracy from within-population
prediction accuracy `r_within ∈ [0, 1]` and genetic differentiation `fst ∈ [0, 1]` under
exponential LD-phase decay:

```math
r_{\\text{transfer}} = r_{\\text{within}} \\exp(-k \\cdot F_{ST}),
```

where `decay_rate` (``k \\ge 0``, default `2.5`) governs how rapidly marker–QTL linkage
phase erodes with population divergence. Dispatches directly on a
[`StructuredPopulationNeResult`](@ref) (using `res.fst`) or a
[`StructuredPopulationSpec`](@ref) (computing `metapopulation_ne(spec).fst`).
"""
function gp_transfer_accuracy(r_within::Real, fst::Real; decay_rate::Real=2.5)
    r = _check_probability(r_within, :r_within)
    f = _check_probability(fst, :fst)
    k = _check_nonnegative(decay_rate, :decay_rate)
    return r * exp(-k * f)
end

function gp_transfer_accuracy(r_within::Real, res::StructuredPopulationNeResult;
                              decay_rate::Real=2.5)
    return gp_transfer_accuracy(r_within, res.fst; decay_rate)
end

function gp_transfer_accuracy(r_within::Real, spec::StructuredPopulationSpec;
                              decay_rate::Real=2.5)
    return gp_transfer_accuracy(r_within, metapopulation_ne(spec).fst; decay_rate)
end
