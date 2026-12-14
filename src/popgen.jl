# Population-genetic effective population size estimators:
# - Temporal allele-frequency variance N_{e,V} (Nei & Tajima 1981; Pollak 1983; Waples 1989;
#   Jorde & Ryman 2007)
# - Single-sample linkage disequilibrium N_e (Hill 1981; Waples 2006; Waples & Do 2008)
# - Pedigree & genomic-relatedness inbreeding N_{e,I} (Wright-Malecot; VanRaden 2008; F_ROH)
# - Classical demographic / breeding corrections (Wright-Fisher, sex ratio, Crow & Denniston)
# - Coalescent & Site-Frequency Spectrum N_{e,C} and N_{e,mu} (Watterson, Tajima, Fu & Li)

# ==============================================================================
# 1. Confidence intervals and result structs
# ==============================================================================

"""
    NeConfidenceInterval(lower, upper, level, method)

Confidence interval for an effective population size estimate.

# Fields
- `lower::Float64`: lower confidence bound (may be `Inf` when sampling noise accounts for
  all observed drift or disequilibrium).
- `upper::Float64`: upper confidence bound (often `Inf` when the lower bound on drift
  variance is non-positive).
- `level::Float64`: nominal coverage probability in `(0, 1)` (default `0.95`).
- `method::Symbol`: interval construction method (e.g. `:chi_squared`, `:jackknife`,
  `:parametric`, `:bootstrap`).
"""
struct NeConfidenceInterval
    lower::Float64
    upper::Float64
    level::Float64
    method::Symbol
    function NeConfidenceInterval(lower::Real, upper::Real, level::Real, method::Symbol)
        c = _check_conf_level(level)
        return new(Float64(lower), Float64(upper), c, method)
    end
end

"""
    ne_ci(est_or_result; kwargs...) -> NeConfidenceInterval

Extract or compute the confidence interval [`NeConfidenceInterval`](@ref) for a temporal
or linkage-disequilibrium effective population size result, or compute a parametric
chi-squared interval directly from an observed `F_hat`, sampling bias `bias`, degrees of
freedom `df`, and elapsed generations `generations` (Waples 1989, Eq. 16):

    ne_ci(F_hat, bias, df, generations; level=0.95, ploidy=2) -> NeConfidenceInterval
"""
function ne_ci(
        F_hat::Real, bias::Real, df::Real, generations::Real; level::Real = 0.95,
        ploidy::Int = 2
    )
    fh = _check_nonnegative(F_hat, :F_hat)
    b = Float64(bias)
    isfinite(b) || throw(EffectiveSizeDomainError(:bias, bias, "must be finite"))
    nu = _check_positive(df, :df)
    t = _check_positive(generations, :generations)
    p = _check_ploidy(ploidy)
    c = _check_conf_level(level)
    alpha = 1.0 - c
    chi_low = quantile(Chisq(nu), alpha / 2.0)
    chi_high = quantile(Chisq(nu), 1.0 - alpha / 2.0)
    F_low = (nu * fh) / chi_high
    F_high = (nu * fh) / chi_low
    Fp_low = F_low - b
    Fp_high = F_high - b
    ne_low = Fp_high > 0.0 ? t / (p * Fp_high) : Inf
    ne_high = Fp_low > 0.0 ? t / (p * Fp_low) : Inf
    return NeConfidenceInterval(ne_low, ne_high, c, :chi_squared)
end

# ==============================================================================
# 2. Temporal allele-frequency variance N_{e,V}
# ==============================================================================

function _normalize_locus_freqs(
        freqs::AbstractVector{<:AbstractVector{<:Real}},
        field::Symbol
    )
    isempty(freqs) &&
        throw(EffectiveSizeDomainError(field, freqs, "must contain at least one locus"))
    out = Vector{Vector{Float64}}(undef, length(freqs))
    for (l, vec) in enumerate(freqs)
        length(vec) >= 2 ||
            throw(
            EffectiveSizeDomainError(
                field, vec,
                "locus $l must have at least 2 allele frequencies"
            )
        )
        v = Float64.(collect(vec))
        all(x -> isfinite(x) && 0.0 <= x <= 1.0, v) ||
            throw(
            EffectiveSizeDomainError(
                field, v,
                "allele frequencies at locus $l must lie in [0, 1]"
            )
        )
        s = sum(v)
        abs(s - 1.0) <= 1.0e-6 ||
            throw(
            EffectiveSizeDomainError(
                field, v,
                "allele frequencies at locus $l must sum to 1 (got $s)"
            )
        )
        out[l] = v ./ s
    end
    return out
end

function _normalize_sample_sizes(S, n_loci::Int, field::Symbol)
    if S isa Real
        sf = _check_positive(S, field)
        return fill(sf, n_loci)
    elseif S isa AbstractVector{<:Real}
        length(S) == n_loci ||
            throw(DimensionMismatch("$field length ($(length(S))) must match number of loci ($n_loci)"))
        return Float64[_check_positive(x, field) for x in S]
    else
        throw(
            EffectiveSizeDomainError(
                field, S,
                "must be a positive Real or vector of Reals"
            )
        )
    end
end

"""
    TemporalAlleleSample(freqs_0, freqs_t, sample_size_0, sample_size_t, generations;
                         sampling_plan=2, census_size=nothing, ploidy=2)

Paired allele-frequency samples taken `generations` apart across one or more multiallelic
or biallelic loci for estimating variance effective population size ``N_{e,V}``.

# Arguments
- `freqs_0`, `freqs_t`: either vectors of biallelic reference-allele frequencies `p in [0, 1]`
  (automatically expanded to `[p, 1 - p]` per locus) or vectors of allele-frequency vectors
  summing to `1` at each locus.
- `sample_size_0`, `sample_size_t`: number of sampled individuals at generation `0` and
  generation `t` (scalar or per-locus vector).
- `generations`: elapsed generations `t > 0`.
- `sampling_plan`: `1` (Plan I: sampled before reproduction from finite census `census_size`
  and returned to breed, requiring `census_size`) or `2` (Plan II: sampled destructively or
  from an effectively infinite gamete pool, default).
- `census_size`: census abundance `N` at generation `0` (required for Plan I).
- `ploidy`: ploidy convention (default `2` for diploid autosomal loci).
"""
struct TemporalAlleleSample
    freqs_0::Vector{Vector{Float64}}
    freqs_t::Vector{Vector{Float64}}
    sample_size_0::Vector{Float64}
    sample_size_t::Vector{Float64}
    generations::Float64
    sampling_plan::Int
    census_size::Union{Nothing, Float64}
    ploidy::Int
end

function TemporalAlleleSample(
        freqs_0::AbstractVector{<:AbstractVector{<:Real}},
        freqs_t::AbstractVector{<:AbstractVector{<:Real}},
        sample_size_0, sample_size_t, generations::Real;
        sampling_plan::Integer = 2,
        census_size::Union{Nothing, Real} = nothing,
        ploidy::Integer = 2
    )
    f0 = _normalize_locus_freqs(freqs_0, :freqs_0)
    ft = _normalize_locus_freqs(freqs_t, :freqs_t)
    n_loci = length(f0)
    length(ft) == n_loci ||
        throw(DimensionMismatch("freqs_0 ($n_loci loci) and freqs_t ($(length(ft)) loci) must have equal length"))
    for l in 1:n_loci
        length(f0[l]) == length(ft[l]) ||
            throw(DimensionMismatch("allele count mismatch at locus $l: $(length(f0[l])) vs $(length(ft[l]))"))
    end
    s0 = _normalize_sample_sizes(sample_size_0, n_loci, :sample_size_0)
    st = _normalize_sample_sizes(sample_size_t, n_loci, :sample_size_t)
    t = _check_positive(generations, :generations)
    plan = Int(sampling_plan)
    plan in (1, 2) ||
        throw(EffectiveSizeDomainError(:sampling_plan, sampling_plan, "must be 1 or 2"))
    nc = census_size === nothing ? nothing : _check_positive(census_size, :census_size)
    if plan == 1 && nc === nothing
        throw(
            EffectiveSizeDomainError(
                :census_size, census_size,
                "Plan I temporal sampling requires a positive `census_size`"
            )
        )
    end
    p = _check_ploidy(ploidy)
    return TemporalAlleleSample(f0, ft, s0, st, t, plan, nc, p)
end

function TemporalAlleleSample(
        p0::AbstractVector{<:Real}, pt::AbstractVector{<:Real},
        sample_size_0, sample_size_t, generations::Real; kwargs...
    )
    length(p0) == length(pt) ||
        throw(DimensionMismatch("p0 ($(length(p0))) and pt ($(length(pt))) must have equal length"))
    f0 = [Float64[Float64(p), 1.0 - Float64(p)] for p in p0]
    ft = [Float64[Float64(p), 1.0 - Float64(p)] for p in pt]
    return TemporalAlleleSample(
        f0, ft, sample_size_0, sample_size_t, generations;
        kwargs...
    )
end

"""
    TemporalNeResult

Result of [`temporal_ne`](@ref), combining the [`EffectiveSizeEstimate`](@ref) with
standardized variance statistics (`F_hat`, drift-adjusted `F_prime`), degrees of freedom,
and confidence interval [`NeConfidenceInterval`](@ref).
"""
struct TemporalNeResult
    estimate::EffectiveSizeEstimate{VarianceEffectiveSize}
    F_hat::Float64
    F_prime::Float64
    ci::NeConfidenceInterval
    df::Float64
    n_loci::Int
    method::Symbol
    sampling_plan::Int
    generations::Float64
end

ne_ci(res::TemporalNeResult) = res.ci

"""
    temporal_ne(sample::TemporalAlleleSample; method=:jorde_ryman, level=0.95,
                exact_drift=false, scope=:local) -> TemporalNeResult

Estimate contemporary variance effective population size ``N_{e,V}`` from temporally spaced
allele-frequency samples using Waples (1989) Plan I or Plan II sampling corrections.

# Methods
- `:jorde_ryman` (default): Jorde & Ryman (2007) unbiased ``F_s`` estimator weighted by
  locus heterozygosity ``\\sum_i \\bar{p}_i (1 - \\bar{p}_i)``, avoiding small-frequency bias.
- `:nei_tajima`: Nei & Tajima (1981) ``F_c`` estimator weighted across loci by `(K_l - 1)`.
- `:pollak`: Pollak (1983) ``F_k`` estimator weighted across loci by `(K_l - 1)`.

Set `exact_drift = true` to invert the exact multi-generation drift equation
``1 - F' = (1 - 1 / (\\text{ploidy} \\cdot N_e))^t`` rather than the standard small-drift
linearisation ``N_e = t / (\\text{ploidy} \\cdot F')``.
"""
function temporal_ne(
        sample::TemporalAlleleSample; method::Symbol = :jorde_ryman,
        level::Real = 0.95, exact_drift::Bool = false, scope::Symbol = :local
    )
    method in (:jorde_ryman, :nei_tajima, :pollak) ||
        throw(
        EffectiveSizeDomainError(
            :method, method,
            "must be :jorde_ryman, :nei_tajima, or :pollak"
        )
    )
    c = _check_conf_level(level)
    p = sample.ploidy
    t = sample.generations
    nc = sample.census_size
    plan_corr = if sample.sampling_plan == 1
        nc === nothing &&
            throw(
            EffectiveSizeDomainError(
                :census_size, nothing,
                "Plan I temporal sampling requires a positive `census_size`"
            )
        )
        2.0 / (p * nc)
    else
        0.0
    end

    df_total = 0.0
    n_used = 0
    F_hat = 0.0
    F_prime = 0.0
    bias_eff = 0.0

    if method === :jorde_ryman
        w_sum = 0.0
        fs_raw_num = 0.0
        fs_prime_num = 0.0
        bias_num = 0.0
        for l in eachindex(sample.freqs_0)
            x = sample.freqs_0[l]
            y = sample.freqs_t[l]
            # Restrict to alleles observed in at least one sample
            num = 0.0
            den = 0.0
            k_poly = 0
            for i in eachindex(x)
                pbar = 0.5 * (x[i] + y[i])
                if pbar > 0.0 && pbar < 1.0
                    k_poly += 1
                    num += (x[i] - y[i])^2
                    den += pbar * (1.0 - pbar)
                end
            end
            (k_poly >= 2 && den > 0.0) || continue
            n_used += 1
            df_total += Float64(k_poly - 1)
            n0 = p * sample.sample_size_0[l]
            nt = p * sample.sample_size_t[l]
            n_harm = 2.0 / (1.0 / n0 + 1.0 / nt)
            z = num / den
            # Exact Jorde & Ryman (2007) Eq. 4-5 with optional Plan I finite-census correction
            samp_term = (2.0 / n_harm) - plan_corr
            scale_den = (1.0 + 0.25 * z) * (1.0 - 1.0 / nt)
            fs_raw = (z * (1.0 - 1.0 / (2.0 * n_harm))) / scale_den
            fs_bias = samp_term / scale_den
            fs_p = fs_raw - fs_bias
            w_sum += den
            fs_raw_num += den * fs_raw
            fs_prime_num += den * fs_p
            bias_num += den * fs_bias
        end
        if n_used == 0 || w_sum <= 0.0
            est = EffectiveSizeEstimate(
                NaN, NaN, VarianceEffectiveSize(); scope,
                timescale = :contemporary, source = :estimated,
                ploidy = p,
                notes = "no polymorphic loci in temporal sample"
            )
            ci = NeConfidenceInterval(NaN, NaN, c, :chi_squared)
            return TemporalNeResult(
                est, NaN, NaN, ci, 0.0, 0, method,
                sample.sampling_plan, t
            )
        end
        F_hat = fs_raw_num / w_sum
        F_prime = fs_prime_num / w_sum
        bias_eff = bias_num / w_sum
    else
        f_num = 0.0
        b_num = 0.0
        for l in eachindex(sample.freqs_0)
            x = sample.freqs_0[l]
            y = sample.freqs_t[l]
            k_poly = 0
            s_val = 0.0
            for i in eachindex(x)
                pbar = 0.5 * (x[i] + y[i])
                if pbar > 0.0 && pbar < 1.0
                    k_poly += 1
                    if method === :nei_tajima
                        denom = pbar - x[i] * y[i]
                        denom > 0.0 && (s_val += (x[i] - y[i])^2 / denom)
                    else
                        s_val += (x[i] - y[i])^2 / pbar
                    end
                end
            end
            k_poly >= 2 || continue
            n_used += 1
            df_l = Float64(k_poly - 1)
            fl = method === :nei_tajima ? (s_val / k_poly) : (s_val / df_l)
            n0 = p * sample.sample_size_0[l]
            nt = p * sample.sample_size_t[l]
            bl = 1.0 / n0 + 1.0 / nt - plan_corr
            df_total += df_l
            f_num += df_l * fl
            b_num += df_l * bl
        end
        if n_used == 0 || df_total <= 0.0
            est = EffectiveSizeEstimate(
                NaN, NaN, VarianceEffectiveSize(); scope,
                timescale = :contemporary, source = :estimated,
                ploidy = p,
                notes = "no polymorphic loci in temporal sample"
            )
            ci = NeConfidenceInterval(NaN, NaN, c, :chi_squared)
            return TemporalNeResult(
                est, NaN, NaN, ci, 0.0, 0, method,
                sample.sampling_plan, t
            )
        end
        F_hat = f_num / df_total
        bias_eff = b_num / df_total
        F_prime = F_hat - bias_eff
    end

    ne_val = if F_prime <= 0.0
        Inf
    elseif exact_drift && F_prime < 1.0
        per_gen_ret = (1.0 - F_prime)^(1.0 / t)
        per_gen_ret >= 1.0 ? Inf : 1.0 / (p * (1.0 - per_gen_ret))
    else
        t / (p * F_prime)
    end
    ret = isinf(ne_val) ? 1.0 : max(0.0, 1.0 - 1.0 / (p * ne_val))
    note = F_prime <= 0.0 ?
        "sampling variance exceeds or equals observed temporal variance (F' <= 0); Ne estimate is Inf" :
        "temporal $(method) Plan $(sample.sampling_plan) estimate across $(n_used) loci (t=$(t))"
    est = EffectiveSizeEstimate(
        ne_val, ret, VarianceEffectiveSize(); scope,
        timescale = :contemporary, source = :estimated, ploidy = p,
        notes = note
    )
    ci = ne_ci(max(0.0, F_hat), bias_eff, df_total, t; level = c, ploidy = p)
    return TemporalNeResult(
        est, F_hat, F_prime, ci, df_total, n_used, method,
        sample.sampling_plan, t
    )
end

function EcologicalInterfaces.effective_size(
        ::VarianceEffectiveSize,
        sample::TemporalAlleleSample;
        method::Symbol = :jorde_ryman, level::Real = 0.95,
        exact_drift::Bool = false, scope::Symbol = :local
    )
    return temporal_ne(sample; method, level, exact_drift, scope).estimate
end

# ==============================================================================
# 3. Linkage Disequilibrium (LD) N_e (Hill 1981; Waples 2006; Waples & Do 2008)
# ==============================================================================

"""
    GenotypeMatrix(genotypes; locus_names=nothing)

Diploid biallelic genotype dosage matrix (`n_individuals × n_loci`) with entries in
`{0, 1, 2}` or `missing`.

Accepts matrices of integers (`0, 1, 2`), `Union{Missing,Integer}`, or floating-point
matrices where `NaN` or negative values are converted to `missing`.
"""
struct GenotypeMatrix
    genotypes::Matrix{Union{Missing, Int8}}
    locus_names::Vector{Symbol}
end

function GenotypeMatrix(
        G::AbstractMatrix;
        locus_names::Union{
            Nothing,
            AbstractVector{
                <:Union{
                    Symbol,
                    AbstractString,
                },
            },
        } = nothing
    )
    n_ind, n_loci = size(G)
    (n_ind >= 2 && n_loci >= 1) ||
        throw(
        EffectiveSizeDomainError(
            :genotypes, size(G),
            "genotype matrix must have at least 2 individuals and 1 locus"
        )
    )
    out = Matrix{Union{Missing, Int8}}(undef, n_ind, n_loci)
    for j in 1:n_loci, i in 1:n_ind
        v = G[i, j]
        if ismissing(v) || (v isa AbstractFloat && isnan(v))
            out[i, j] = missing
        elseif v isa Real
            iv = Int(v)
            (iv == 0 || iv == 1 || iv == 2) ||
                throw(
                EffectiveSizeDomainError(
                    :genotypes, v,
                    "diploid dosages must be 0, 1, 2, or missing"
                )
            )
            out[i, j] = Int8(iv)
        else
            throw(
                EffectiveSizeDomainError(
                    :genotypes, v,
                    "unsupported genotype entry type $(typeof(v))"
                )
            )
        end
    end
    names_vec = if locus_names === nothing
        [Symbol("locus_$j") for j in 1:n_loci]
    else
        length(locus_names) == n_loci ||
            throw(DimensionMismatch("locus_names length ($(length(locus_names))) must match n_loci ($n_loci)"))
        Symbol[Symbol(nm) for nm in locus_names]
    end
    return GenotypeMatrix(out, names_vec)
end

"""
    LDNeResult

Result of [`ld_ne`](@ref), containing the [`EffectiveSizeEstimate`](@ref), observed mean
Burrows' composite `r2_hat`, finite-sample bias `r2_expected_sample`, drift signal
`r2_drift`, confidence interval [`NeConfidenceInterval`](@ref), pair count, and mating
system.
"""
struct LDNeResult
    estimate::EffectiveSizeEstimate{LinkageDisequilibriumEffectiveSize}
    r2_hat::Float64
    r2_expected_sample::Float64
    r2_drift::Float64
    ci::NeConfidenceInterval
    n_pairs::Int
    n_loci_used::Int
    mean_sample_size::Float64
    mating_system::Symbol
end

ne_ci(res::LDNeResult) = res.ci

# Waples (2006) Table 1 finite-sample expectation E[r^2_sample] for Burrows' r^2.
function _waples2006_expected_r2(S::Float64)
    if S >= 30.0
        return 1.0 / S + 3.19 / (S * S)
    else
        return 0.0018 + 0.907 / S + 4.44 / (S * S)
    end
end

# Convert drift-adjusted r^2_drift into N_e via Waples (2006) Table 1 (unlinked c = 0.5)
# or Sved/Weir-Hill recombination adjustment for linked loci (c < 0.5).
function _r2_drift_to_ne(r2_drift::Float64, S::Float64, mating_system::Symbol, c::Float64)
    r2_drift <= 0.0 && return Inf
    if abs(c - 0.5) < 1.0e-12
        if mating_system === :random
            if S >= 30.0
                disc = (1.0 / 9.0) - 2.76 * r2_drift
                return disc >= 0.0 ? ((1.0 / 3.0) + sqrt(disc)) / (2.0 * r2_drift) :
                    1.0 / (3.0 * r2_drift)
            else
                disc = 0.308^2 - 2.08 * r2_drift
                return disc >= 0.0 ? (0.308 + sqrt(disc)) / (2.0 * r2_drift) :
                    1.0 / (3.0 * r2_drift)
            end
        else
            # Monogamy (Waples 2006, Table 1)
            if S >= 30.0
                disc = (4.0 / 9.0) - 7.2 * r2_drift
                return disc >= 0.0 ? ((2.0 / 3.0) + sqrt(disc)) / (2.0 * r2_drift) :
                    2.0 / (3.0 * r2_drift)
            else
                disc = 0.618^2 - 5.24 * r2_drift
                return disc >= 0.0 ? (0.618 + sqrt(disc)) / (2.0 * r2_drift) :
                    2.0 / (3.0 * r2_drift)
            end
        end
    else
        # Weir & Hill (1980) recombination scaling: E[r^2] = ((1-c)^2 + c^2) / (2 * Ne * c * (2-c))
        # (doubled under lifetime monogamy)
        mult = mating_system === :monogamy ? 2.0 : 1.0
        coeff = mult * ((1.0 - c)^2 + c^2) / (2.0 * c * (2.0 - c))
        return coeff / r2_drift
    end
end

# Compute Burrows' composite r^2 (Weir 1979; Waples 2006) for a single pair of loci.
function _burrows_r2_pair(G::Matrix{Union{Missing, Int8}}, a::Int, b::Int, p_crit::Float64)
    n_ind = size(G, 1)
    S = 0
    sum_a = 0.0
    sum_b = 0.0
    sum_ab = 0.0
    hom2_a = 0.0
    hom2_b = 0.0
    @inbounds for i in 1:n_ind
        ga = G[i, a]
        gb = G[i, b]
        (ismissing(ga) || ismissing(gb)) && continue
        fa = Float64(ga)
        fb = Float64(gb)
        S += 1
        sum_a += fa
        sum_b += fb
        sum_ab += fa * fb
        ga == 2 && (hom2_a += 1.0)
        gb == 2 && (hom2_b += 1.0)
    end
    S >= 4 || return (NaN, 0)
    Sf = Float64(S)
    pA = sum_a / (2.0 * Sf)
    pB = sum_b / (2.0 * Sf)
    mafA = min(pA, 1.0 - pA)
    mafB = min(pB, 1.0 - pB)
    (mafA >= p_crit && mafB >= p_crit && mafA > 0.0 && mafB > 0.0) || return (NaN, 0)
    hA = hom2_a / Sf
    hB = hom2_b / Sf
    DA = pA * (1.0 - pA) + (hA - pA * pA)
    DB = pB * (1.0 - pB) + (hB - pB * pB)
    (DA > 1.0e-12 && DB > 1.0e-12) || return (NaN, 0)
    # Weir (1979) composite Delta_AB with S / (S - 1) factor matching Waples (2006)
    delta_AB = (Sf / (Sf - 1.0)) * (sum_ab / (2.0 * Sf) - 2.0 * pA * pB)
    r2 = (delta_AB * delta_AB) / (DA * DB)
    return (r2, S)
end

"""
    ld_ne(gm::GenotypeMatrix; p_crit=0.02, mating_system=:random, recombination_rate=0.5,
          ci_method=:jackknife, level=0.95, scope=:local) -> LDNeResult

Estimate contemporary breeding effective population size from single-sample linkage
disequilibrium using Burrows' composite ``\\hat{r}^2`` and Waples (2006) / Waples & Do
(2008) finite-sample bias corrections.

# Arguments
- `p_crit`: minor-allele-frequency filter in `[0, 0.5)` (default `0.02`).
- `mating_system`: `:random` (default) or `:monogamy`.
- `recombination_rate`: pairwise recombination rate `c in (0, 0.5]` (default `0.5`,
  unlinked loci).
- `ci_method`: `:jackknife` (locus-level jackknife of Jones et al. 2016, default when at
  least 4 informative loci are available) or `:parametric` (chi-squared across pairs, Hill
  1981 / Waples 2006).
- `level`: nominal confidence level (default `0.95`).
"""
function ld_ne(
        gm::GenotypeMatrix; p_crit::Real = 0.02, mating_system::Symbol = :random,
        recombination_rate::Real = 0.5, ci_method::Symbol = :jackknife,
        level::Real = 0.95, scope::Symbol = :local
    )
    def = LinkageDisequilibriumEffectiveSize(; mating_system, p_crit, recombination_rate)
    ci_method in (:jackknife, :parametric) ||
        throw(
        EffectiveSizeDomainError(
            :ci_method, ci_method,
            "must be :jackknife or :parametric"
        )
    )
    c_lev = _check_conf_level(level)

    G = gm.genotypes
    L = size(G, 2)
    # Pre-filter loci by marginal MAF >= p_crit for efficiency
    keep_loci = Int[]
    for j in 1:L
        cnt = 0
        s = 0.0
        @inbounds for i in 1:size(G, 1)
            g = G[i, j]
            if !ismissing(g)
                cnt += 1
                s += Float64(g)
            end
        end
        if cnt >= 4
            p = s / (2.0 * cnt)
            maf = min(p, 1.0 - p)
            if maf >= def.p_crit && maf > 0.0
                push!(keep_loci, j)
            end
        end
    end

    m = length(keep_loci)
    if m < 2
        est = EffectiveSizeEstimate(
            NaN, NaN, def; scope, timescale = :contemporary,
            source = :estimated, ploidy = 2,
            notes = "fewer than 2 polymorphic loci passing p_crit=$(def.p_crit)"
        )
        return LDNeResult(
            est, NaN, NaN, NaN,
            NeConfidenceInterval(NaN, NaN, c_lev, ci_method), 0, m, 0.0,
            def.mating_system
        )
    end

    # Store per-pair r2, bias, and sample size along with locus indices for jackknife
    pair_r2 = Float64[]
    pair_bias = Float64[]
    pair_S = Float64[]
    pair_i = Int[]
    pair_j = Int[]
    for idx_a in 1:(m - 1)
        la = keep_loci[idx_a]
        for idx_b in (idx_a + 1):m
            lb = keep_loci[idx_b]
            r2, S_pair = _burrows_r2_pair(G, la, lb, def.p_crit)
            if isfinite(r2) && S_pair >= 4
                push!(pair_r2, r2)
                push!(pair_bias, _waples2006_expected_r2(Float64(S_pair)))
                push!(pair_S, Float64(S_pair))
                push!(pair_i, idx_a)
                push!(pair_j, idx_b)
            end
        end
    end

    n_pairs = length(pair_r2)
    if n_pairs == 0
        est = EffectiveSizeEstimate(
            NaN, NaN, def; scope, timescale = :contemporary,
            source = :estimated, ploidy = 2,
            notes = "no valid locus pairs after filtering"
        )
        return LDNeResult(
            est, NaN, NaN, NaN,
            NeConfidenceInterval(NaN, NaN, c_lev, ci_method), 0, 0, 0.0,
            def.mating_system
        )
    end

    # Weight pairs by sample size S_pair (Waples & Do 2008)
    w_tot = sum(pair_S)
    r2_hat = sum(pair_S[k] * pair_r2[k] for k in 1:n_pairs) / w_tot
    r2_exp = sum(pair_S[k] * pair_bias[k] for k in 1:n_pairs) / w_tot
    r2_drift = r2_hat - r2_exp
    S_harm = n_pairs / sum(1.0 / s for s in pair_S)

    ne_val = _r2_drift_to_ne(r2_drift, S_harm, def.mating_system, def.recombination_rate)
    ret = isinf(ne_val) ? 1.0 : max(0.0, 1.0 - 1.0 / (2.0 * ne_val))

    # Confidence interval
    used_ci_method = (ci_method === :jackknife && m >= 4) ? :jackknife : :parametric
    ci = if used_ci_method === :jackknife
        # Leave-one-locus-out jackknife on r2_drift (Jones et al. 2016)
        jk_vals = Float64[]
        for drop in 1:m
            ws = 0.0
            r2s = 0.0
            bs = 0.0
            @inbounds for k in 1:n_pairs
                if pair_i[k] != drop && pair_j[k] != drop
                    w = pair_S[k]
                    ws += w
                    r2s += w * pair_r2[k]
                    bs += w * pair_bias[k]
                end
            end
            ws > 0.0 && push!(jk_vals, (r2s - bs) / ws)
        end
        nj = length(jk_vals)
        if nj >= 3
            jk_mean = mean(jk_vals)
            # Jackknife variance of the mean estimator: ((nj - 1) / nj) * sum((theta_(-i) - mean)^2)
            jk_var = ((nj - 1.0) / nj) * sum((v - jk_mean)^2 for v in jk_vals)
            jk_se = sqrt(max(0.0, jk_var))
            t_crit = quantile(TDist(nj - 1), 1.0 - (1.0 - c_lev) / 2.0)
            r2_d_low = r2_drift - t_crit * jk_se
            r2_d_high = r2_drift + t_crit * jk_se
            ne_low = _r2_drift_to_ne(
                r2_d_high, S_harm, def.mating_system,
                def.recombination_rate
            )
            ne_high = _r2_drift_to_ne(
                r2_d_low, S_harm, def.mating_system,
                def.recombination_rate
            )
            NeConfidenceInterval(ne_low, ne_high, c_lev, :jackknife)
        else
            used_ci_method = :parametric
            alpha = 1.0 - c_lev
            nu = Float64(n_pairs)
            r2_low = (nu * r2_hat) / quantile(Chisq(nu), 1.0 - alpha / 2.0)
            r2_high = (nu * r2_hat) / quantile(Chisq(nu), alpha / 2.0)
            ne_low = _r2_drift_to_ne(
                r2_high - r2_exp, S_harm, def.mating_system,
                def.recombination_rate
            )
            ne_high = _r2_drift_to_ne(
                r2_low - r2_exp, S_harm, def.mating_system,
                def.recombination_rate
            )
            NeConfidenceInterval(ne_low, ne_high, c_lev, :parametric)
        end
    else
        alpha = 1.0 - c_lev
        nu = Float64(n_pairs)
        r2_low = (nu * r2_hat) / quantile(Chisq(nu), 1.0 - alpha / 2.0)
        r2_high = (nu * r2_hat) / quantile(Chisq(nu), alpha / 2.0)
        ne_low = _r2_drift_to_ne(
            r2_high - r2_exp, S_harm, def.mating_system,
            def.recombination_rate
        )
        ne_high = _r2_drift_to_ne(
            r2_low - r2_exp, S_harm, def.mating_system,
            def.recombination_rate
        )
        NeConfidenceInterval(ne_low, ne_high, c_lev, :parametric)
    end

    note = r2_drift <= 0.0 ?
        "sampling disequilibrium exceeds observed r^2 (r2_drift <= 0); LD Ne estimate is Inf" :
        "Waples-Do LD Ne ($(def.mating_system), $(n_pairs) pairs across $(m) loci, p_crit=$(def.p_crit))"
    est = EffectiveSizeEstimate(
        ne_val, ret, def; scope, timescale = :contemporary,
        source = :estimated, ploidy = 2, notes = note
    )
    return LDNeResult(
        est, r2_hat, r2_exp, r2_drift, ci, n_pairs, m, S_harm,
        def.mating_system
    )
end

function EcologicalInterfaces.effective_size(
        def::LinkageDisequilibriumEffectiveSize,
        gm::GenotypeMatrix;
        ci_method::Symbol = :jackknife,
        level::Real = 0.95, scope::Symbol = :local
    )
    return ld_ne(
        gm; p_crit = def.p_crit, mating_system = def.mating_system,
        recombination_rate = def.recombination_rate, ci_method, level,
        scope
    ).estimate
end

# ==============================================================================
# 4. Pedigree & Genomic-Relatedness Inbreeding N_{e,I}
# ==============================================================================

"""
    PedigreeData(id, sire, dam; generation=nothing)

Pedigree table recording individual identifiers (`1:n` or arbitrary unique integers), sire
identifiers (`0` for unknown/founder), dam identifiers (`0` for unknown/founder), and
optional generation indices.

Cycles are detected and rejected on construction; rows may be supplied in any order and are
topologically ordered internally for exact Wright–Malécot tabular kinship calculation.
"""
struct PedigreeData
    id::Vector{Int}
    sire::Vector{Int}
    dam::Vector{Int}
    generation::Vector{Int}
    topo_order::Vector{Int}
    sire_idx::Vector{Int}
    dam_idx::Vector{Int}
end

function PedigreeData(
        id::AbstractVector{<:Integer}, sire::AbstractVector{<:Integer},
        dam::AbstractVector{<:Integer};
        generation::Union{Nothing, AbstractVector{<:Integer}} = nothing
    )
    n = length(id)
    (n >= 1 && length(sire) == n && length(dam) == n) ||
        throw(DimensionMismatch("id, sire, and dam must have identical positive lengths"))
    ids = Int.(collect(id))
    sires = Int.(collect(sire))
    dams = Int.(collect(dam))

    id_to_idx = Dict{Int, Int}()
    for (i, x) in enumerate(ids)
        x > 0 || throw(EffectiveSizeDomainError(:id, x, "individual ids must be positive"))
        haskey(id_to_idx, x) &&
            throw(EffectiveSizeDomainError(:id, x, "duplicate individual id $x"))
        id_to_idx[x] = i
    end

    sire_idx = zeros(Int, n)
    dam_idx = zeros(Int, n)
    indeg = zeros(Int, n)
    children = [Int[] for _ in 1:n]
    for i in 1:n
        s = sires[i]
        d = dams[i]
        if s != 0
            haskey(id_to_idx, s) ||
                throw(
                EffectiveSizeDomainError(
                    :sire, s,
                    "sire id $s for individual $(ids[i]) not found"
                )
            )
            si = id_to_idx[s]
            si == i &&
                throw(
                EffectiveSizeDomainError(
                    :sire, s,
                    "individual cannot be its own sire"
                )
            )
            sire_idx[i] = si
            push!(children[si], i)
            indeg[i] += 1
        end
        if d != 0
            haskey(id_to_idx, d) ||
                throw(
                EffectiveSizeDomainError(
                    :dam, d,
                    "dam id $d for individual $(ids[i]) not found"
                )
            )
            di = id_to_idx[d]
            di == i &&
                throw(EffectiveSizeDomainError(:dam, d, "individual cannot be its own dam"))
            dam_idx[i] = di
            if di != sire_idx[i]
                push!(children[di], i)
                indeg[i] += 1
            end
        end
    end

    # Kahn's topological sort verifying acyclic pedigree
    queue = Int[i for i in 1:n if indeg[i] == 0]
    topo = Int[]
    sizehint!(topo, n)
    head = 1
    while head <= length(queue)
        u = queue[head]
        head += 1
        push!(topo, u)
        for v in children[u]
            indeg[v] -= 1
            indeg[v] == 0 && push!(queue, v)
        end
    end
    length(topo) == n ||
        throw(
        EffectiveSizeDomainError(
            :pedigree, ids,
            "pedigree contains a cycle (invalid ancestry)"
        )
    )

    gen = if generation === nothing
        g = zeros(Int, n)
        for i in topo
            si = sire_idx[i]
            di = dam_idx[i]
            gs = si == 0 ? -1 : g[si]
            gd = di == 0 ? -1 : g[di]
            g[i] = (si == 0 && di == 0) ? 0 : (1 + max(gs, gd))
        end
        g
    else
        length(generation) == n ||
            throw(DimensionMismatch("generation length ($(length(generation))) must match pedigree size ($n)"))
        Int.(collect(generation))
    end

    return PedigreeData(ids, sires, dams, gen, topo, sire_idx, dam_idx)
end

"""
    pedigree_kinship(ped::PedigreeData) -> Matrix{Float64}

Compute the exact Wright–Malécot coancestry (kinship) matrix ``K`` for `ped` via the
tabular method, where ``K_{ii} = (1 + F_i)/2`` and ``K_{ij}`` is the probability that two
alleles drawn randomly from individuals `i` and `j` are identical by descent. Twice this
matrix (`2K`) is Henderson's additive numerator relationship matrix ``A``.
"""
function pedigree_kinship(ped::PedigreeData)
    n = length(ped.id)
    K = zeros(Float64, n, n)
    processed = Int[]
    sizehint!(processed, n)
    @inbounds for i in ped.topo_order
        si = ped.sire_idx[i]
        di = ped.dam_idx[i]
        for j in processed
            ks = si == 0 ? 0.0 : K[si, j]
            kd = di == 0 ? 0.0 : K[di, j]
            val = 0.5 * (ks + kd)
            K[i, j] = val
            K[j, i] = val
        end
        F_i = (si == 0 || di == 0) ? 0.0 : K[si, di]
        K[i, i] = 0.5 * (1.0 + F_i)
        push!(processed, i)
    end
    return K
end

"""
    pedigree_inbreeding(ped::PedigreeData) -> Vector{Float64}

Compute exact individual Wright inbreeding coefficients ``F_i = 2 K_{ii} - 1 = K_{s_i, d_i}``
for all individuals in `ped`.
"""
function pedigree_inbreeding(ped::PedigreeData)
    K = pedigree_kinship(ped)
    return Float64[2.0 * K[i, i] - 1.0 for i in 1:size(K, 1)]
end

"""
    inbreeding_rate(F_series::AbstractVector{<:Real}) -> Float64
    inbreeding_rate(ped::PedigreeData) -> Float64

Compute the per-generation rate of inbreeding ``\\Delta F``.

- For a generational inbreeding trajectory ``F_0, F_1, \\dots, F_T``, returns the exact
  equivalent per-generation rate ``\\Delta F = 1 - ((1 - F_T) / (1 - F_0))^{1/T}``.
- For a [`PedigreeData`](@ref) object, averages individual ``F_i`` by generation and
  computes the exact equivalent rate across the observed generation span.
"""
function inbreeding_rate(F_series::AbstractVector{<:Real})
    length(F_series) >= 2 ||
        throw(
        EffectiveSizeDomainError(
            :F_series, F_series,
            "at least 2 generations are required to compute inbreeding rate"
        )
    )
    F0 = _check_probability(F_series[1], :F_0)
    FT = _check_probability(F_series[end], :F_T)
    T = Float64(length(F_series) - 1)
    F0 >= 1.0 && return NaN
    ratio = (1.0 - FT) / (1.0 - F0)
    ratio <= 0.0 && return 1.0
    return 1.0 - ratio^(1.0 / T)
end

function inbreeding_rate(ped::PedigreeData)
    F = pedigree_inbreeding(ped)
    gens = sort(unique(ped.generation))
    length(gens) >= 2 || return NaN
    g0 = gens[1]
    gT = gens[end]
    dt = Float64(gT - g0)
    dt > 0.0 || return NaN
    F0 = mean(F[i] for i in eachindex(F) if ped.generation[i] == g0)
    FT = mean(F[i] for i in eachindex(F) if ped.generation[i] == gT)
    F0 >= 1.0 && return NaN
    ratio = (1.0 - FT) / (1.0 - F0)
    ratio <= 0.0 && return 1.0
    return 1.0 - ratio^(1.0 / dt)
end

"""
    PedigreeInbreedingResult

Summary of pedigree coancestry, individual inbreeding coefficients, inbreeding rate
``\\Delta F``, and inbreeding effective size ``N_{e,I}``.
"""
struct PedigreeInbreedingResult
    inbreeding::Vector{Float64}
    kinship::Matrix{Float64}
    mean_inbreeding_by_generation::Vector{Pair{Int, Float64}}
    delta_F::Float64
    estimate::EffectiveSizeEstimate{InbreedingEffectiveSize}
end

function EcologicalInterfaces.effective_size(
        def::InbreedingEffectiveSize,
        ped::PedigreeData; scope::Symbol = :local,
        ploidy::Int = 2
    )
    p = _check_ploidy(ploidy)
    dF = inbreeding_rate(ped)
    if isnan(dF)
        return EffectiveSizeEstimate(
            NaN, NaN, def; scope, timescale = :multi_generation,
            source = :estimated, ploidy = p,
            notes = "pedigree spans fewer than 2 distinct generations or F_0 == 1"
        )
    elseif dF == 0.0
        return EffectiveSizeEstimate(
            Inf, 1.0, def; scope, timescale = :multi_generation,
            source = :estimated, ploidy = p,
            notes = "zero pedigree inbreeding increment"
        )
    elseif dF < 0.0
        return EffectiveSizeEstimate(
            NaN, 1.0 - dF, def; scope, timescale = :multi_generation,
            source = :estimated, ploidy = p,
            notes = "pedigree inbreeding decreased (Delta F < 0); positive N_{e,I} undefined"
        )
    end
    ne = 1.0 / (p * dF)
    return EffectiveSizeEstimate(
        ne, 1.0 - dF, def; scope, timescale = :multi_generation,
        source = :estimated, ploidy = p,
        notes = "exact tabular Wright-Malecot pedigree N_{e,I}"
    )
end

"""
    InbreedingSeries(values; generations=nothing)

Typed multi-generation inbreeding trajectory ``F_0, F_1, \\dots, F_T`` for dispatching
`effective_size(InbreedingEffectiveSize(), series)` without type piracy on `AbstractVector`.
"""
struct InbreedingSeries
    values::Vector{Float64}
    generations::Vector{Float64}
    function InbreedingSeries(
            values::AbstractVector{<:Real};
            generations::Union{Nothing, AbstractVector{<:Real}} = nothing
        )
        length(values) >= 2 ||
            throw(
            EffectiveSizeDomainError(
                :values, values,
                "InbreedingSeries requires at least 2 generations"
            )
        )
        vals = Float64[_check_probability(x, :values) for x in values]
        gens = if generations === nothing
            Float64[Float64(i - 1) for i in eachindex(vals)]
        else
            length(generations) == length(vals) ||
                throw(DimensionMismatch("generations length ($(length(generations))) must match values length ($(length(vals)))"))
            g = Float64.(collect(generations))
            all(diff(g) .> 0.0) ||
                throw(
                EffectiveSizeDomainError(
                    :generations, generations,
                    "generations must be strictly increasing"
                )
            )
            g
        end
        return new(vals, gens)
    end
end

function EcologicalInterfaces.effective_size(
        def::InbreedingEffectiveSize,
        series::InbreedingSeries;
        scope::Symbol = :local, ploidy::Int = 2,
        source::Symbol = :estimated
    )
    p = _check_ploidy(ploidy)
    dt = series.generations[end] - series.generations[1]
    F0 = series.values[1]
    FT = series.values[end]
    if F0 >= 1.0
        return EffectiveSizeEstimate(
            NaN, NaN, def; scope, timescale = :multi_generation,
            source, ploidy = p,
            notes = "initial inbreeding F_0 == 1; N_{e,I} undefined"
        )
    end
    ratio = (1.0 - FT) / (1.0 - F0)
    per_gen_ret = ratio <= 0.0 ? 0.0 : ratio^(1.0 / dt)
    dF = 1.0 - per_gen_ret
    if dF == 0.0
        return EffectiveSizeEstimate(
            Inf, 1.0, def; scope, timescale = :multi_generation,
            source, ploidy = p, notes = "zero inbreeding increment"
        )
    elseif dF < 0.0
        return EffectiveSizeEstimate(
            NaN, per_gen_ret, def; scope,
            timescale = :multi_generation, source, ploidy = p,
            notes = "inbreeding decreased (Delta F < 0); positive N_{e,I} undefined"
        )
    end
    return EffectiveSizeEstimate(
        1.0 / (p * dF), per_gen_ret, def; scope,
        timescale = :multi_generation, source, ploidy = p,
        notes = "multi-generation inbreeding trajectory N_{e,I}"
    )
end

"""
    vanraden_grm(gm::GenotypeMatrix; allele_freqs=nothing) -> Matrix{Float64}

Compute the VanRaden (2008, Method 1) Genomic Relationship Matrix (GRM) from diploid
genotype dosages `gm`:

```math
\\mathbf{G} = \\frac{\\mathbf{Z} \\mathbf{Z}^\\top}{2 \\sum_j p_j (1 - p_j)},
\\qquad Z_{ij} = g_{ij} - 2 p_j,
```

with missing entries centred to `0`. Optional `allele_freqs` supplies reference-population
allele frequencies; otherwise sample allele frequencies are computed from `gm`.
"""
function vanraden_grm(
        gm::GenotypeMatrix;
        allele_freqs::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    G = gm.genotypes
    n_ind, n_loci = size(G)
    p = Vector{Float64}(undef, n_loci)
    if allele_freqs === nothing
        for j in 1:n_loci
            s = 0.0
            cnt = 0
            @inbounds for i in 1:n_ind
                g = G[i, j]
                if !ismissing(g)
                    s += Float64(g)
                    cnt += 1
                end
            end
            p[j] = cnt > 0 ? s / (2.0 * cnt) : 0.0
        end
    else
        length(allele_freqs) == n_loci ||
            throw(DimensionMismatch("allele_freqs length ($(length(allele_freqs))) must match n_loci ($n_loci)"))
        for j in 1:n_loci
            p[j] = _check_probability(allele_freqs[j], :allele_freqs)
        end
    end

    denom = 2.0 * sum(pj * (1.0 - pj) for pj in p)
    denom > 0.0 ||
        throw(
        EffectiveSizeDomainError(
            :genotypes, gm,
            "no polymorphic loci available to compute VanRaden GRM"
        )
    )
    Z = zeros(Float64, n_ind, n_loci)
    @inbounds for j in 1:n_loci
        two_p = 2.0 * p[j]
        for i in 1:n_ind
            g = G[i, j]
            if !ismissing(g)
                Z[i, j] = Float64(g) - two_p
            end
        end
    end
    GRM = (Z * transpose(Z)) ./ denom
    return Matrix{Float64}(0.5 .* (GRM .+ transpose(GRM)))
end

"""
    genomic_inbreeding(grm::AbstractMatrix) -> Vector{Float64}
    genomic_inbreeding(gm::GenotypeMatrix; method=:vanraden, allele_freqs=nothing) -> Vector{Float64}

Compute individual genomic inbreeding coefficients:

- From a Genomic Relationship Matrix `grm`: returns `diag(grm) .- 1.0`.
- From a [`GenotypeMatrix`](@ref): uses `:vanraden` (default, diagonal of
  [`vanraden_grm`](@ref) minus `1`) or `:excess_homozygosity` (Wright's method-of-moments
  excess homozygosity ``(O_{\\text{hom}} - E_{\\text{hom}}) / (L - E_{\\text{hom}})``).
"""
function genomic_inbreeding(grm::AbstractMatrix{<:Real})
    n, m = size(grm)
    n == m || throw(DimensionMismatch("GRM must be square, got ($n, $m)"))
    return Float64[Float64(grm[i, i]) - 1.0 for i in 1:n]
end

function genomic_inbreeding(
        gm::GenotypeMatrix; method::Symbol = :vanraden,
        allele_freqs::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    method in (:vanraden, :excess_homozygosity) ||
        throw(
        EffectiveSizeDomainError(
            :method, method,
            "must be :vanraden or :excess_homozygosity"
        )
    )
    if method === :vanraden
        return genomic_inbreeding(vanraden_grm(gm; allele_freqs))
    end
    G = gm.genotypes
    n_ind, n_loci = size(G)
    p = Vector{Float64}(undef, n_loci)
    if allele_freqs === nothing
        for j in 1:n_loci
            s = 0.0
            c = 0
            @inbounds for i in 1:n_ind
                g = G[i, j]
                if !ismissing(g)
                    s += Float64(g)
                    c += 1
                end
            end
            p[j] = c > 0 ? s / (2.0 * c) : 0.0
        end
    else
        length(allele_freqs) == n_loci ||
            throw(DimensionMismatch("allele_freqs length must match n_loci"))
        for j in 1:n_loci
            p[j] = _check_probability(allele_freqs[j], :allele_freqs)
        end
    end
    F_hom = Vector{Float64}(undef, n_ind)
    for i in 1:n_ind
        obs_het = 0.0
        exp_het = 0.0
        for j in 1:n_loci
            g = G[i, j]
            ismissing(g) && continue
            exp_het += 2.0 * p[j] * (1.0 - p[j])
            g == 1 && (obs_het += 1.0)
        end
        F_hom[i] = exp_het > 0.0 ? (1.0 - obs_het / exp_het) : NaN
    end
    return F_hom
end

"""
    rohs_inbreeding(roh_lengths::AbstractVector{<:Real}, genome_length::Real) -> Float64
    rohs_inbreeding(individual_rohs::AbstractVector{<:AbstractVector{<:Real}},
                    genome_length::Real) -> Vector{Float64}

Compute runs-of-homozygosity inbreeding ``F_{\\text{ROH}} = \\sum L_{\\text{ROH}} / L_{\\text{genome}}``
for one individual or a vector of individuals.
"""
function rohs_inbreeding(roh_lengths::AbstractVector{<:Real}, genome_length::Real)
    L_gen = _check_positive(genome_length, :genome_length)
    total = 0.0
    for len in roh_lengths
        total += _check_nonnegative(len, :roh_lengths)
    end
    total <= L_gen * (1.0 + 1.0e-9) ||
        throw(
        EffectiveSizeDomainError(
            :roh_lengths, total,
            "total ROH length exceeds genome_length ($L_gen)"
        )
    )
    return clamp(total / L_gen, 0.0, 1.0)
end

function rohs_inbreeding(
        individual_rohs::AbstractVector{<:AbstractVector{<:Real}},
        genome_length::Real
    )
    return Float64[rohs_inbreeding(r, genome_length) for r in individual_rohs]
end

"""
    GenomicRelationshipMatrix(matrix)

Typed symmetric Genomic Relationship Matrix wrapper (e.g. from [`vanraden_grm`](@ref))
supporting `effective_size(InbreedingEffectiveSize(), grm_0, grm_t; generations)` cleanly
without type piracy on `AbstractMatrix`.
"""
struct GenomicRelationshipMatrix
    matrix::Matrix{Float64}
    function GenomicRelationshipMatrix(M::AbstractMatrix{<:Real})
        n, m = size(M)
        (n >= 1 && n == m) ||
            throw(DimensionMismatch("GRM must be a non-empty square matrix, got ($n, $m)"))
        return new(Matrix{Float64}(M))
    end
end

genomic_inbreeding(grm::GenomicRelationshipMatrix) = genomic_inbreeding(grm.matrix)

function _grm_temporal_ne(
        def::InbreedingEffectiveSize, grm_0::AbstractMatrix{<:Real},
        grm_t::AbstractMatrix{<:Real}, generations::Real, scope::Symbol,
        ploidy::Int
    )
    t = _check_positive(generations, :generations)
    p = _check_ploidy(ploidy)
    F0 = mean(genomic_inbreeding(grm_0))
    Ft = mean(genomic_inbreeding(grm_t))
    if F0 >= 1.0
        return EffectiveSizeEstimate(
            NaN, NaN, def; scope, timescale = :multi_generation,
            source = :estimated, ploidy = p,
            notes = "initial mean genomic inbreeding >= 1"
        )
    end
    ratio = (1.0 - Ft) / (1.0 - F0)
    if ratio <= 0.0
        return EffectiveSizeEstimate(
            NaN, 0.0, def; scope, timescale = :multi_generation,
            source = :estimated, ploidy = p,
            notes = "terminal mean genomic inbreeding >= 1"
        )
    end
    per_gen_ret = ratio^(1.0 / t)
    if per_gen_ret > 1.0
        return EffectiveSizeEstimate(
            NaN, per_gen_ret, def; scope,
            timescale = :multi_generation, source = :estimated,
            ploidy = p,
            notes = "mean genomic inbreeding decreased; positive N_{e,I} undefined"
        )
    elseif per_gen_ret == 1.0
        return EffectiveSizeEstimate(
            Inf, 1.0, def; scope, timescale = :multi_generation,
            source = :estimated, ploidy = p,
            notes = "zero genomic inbreeding increment"
        )
    end
    ne = 1.0 / (p * (1.0 - per_gen_ret))
    return EffectiveSizeEstimate(
        ne, per_gen_ret, def; scope, timescale = :multi_generation,
        source = :estimated, ploidy = p,
        notes = "genomic-relatedness N_{e,I} over t=$t generations"
    )
end

function EcologicalInterfaces.effective_size(
        def::InbreedingEffectiveSize,
        grm_0::GenomicRelationshipMatrix,
        grm_t::GenomicRelationshipMatrix;
        generations::Real = 1.0, scope::Symbol = :local,
        ploidy::Int = 2
    )
    return _grm_temporal_ne(def, grm_0.matrix, grm_t.matrix, generations, scope, ploidy)
end

function _sample_allele_freqs(gm::GenotypeMatrix)
    G = gm.genotypes
    n_ind, n_loci = size(G)
    p = Vector{Float64}(undef, n_loci)
    for j in 1:n_loci
        s = 0.0
        cnt = 0
        @inbounds for i in 1:n_ind
            g = G[i, j]
            if !ismissing(g)
                s += Float64(g)
                cnt += 1
            end
        end
        p[j] = cnt > 0 ? s / (2.0 * cnt) : 0.0
    end
    return p
end

"""
    effective_size(def::InbreedingEffectiveSize, gm_0::GenotypeMatrix, gm_t::GenotypeMatrix;
                   generations=1.0, scope=:local, ploidy=2, allele_freqs=nothing)

Estimate temporal inbreeding effective size ``N_{e,I}`` from two temporal genotype matrices
`gm_0` and `gm_t`. When `allele_freqs === nothing`, both VanRaden GRMs are centred and scaled
against the shared generation-0 base allele frequencies computed from `gm_0` so that
``F_t`` measures inbreeding accumulated since generation 0 rather than within-sample HWE
departure.
"""
function EcologicalInterfaces.effective_size(
        def::InbreedingEffectiveSize,
        gm_0::GenotypeMatrix, gm_t::GenotypeMatrix;
        generations::Real = 1.0, scope::Symbol = :local,
        ploidy::Int = 2,
        allele_freqs::Union{
            Nothing,
            AbstractVector{<:Real},
        } = nothing
    )
    base_freqs = allele_freqs === nothing ? _sample_allele_freqs(gm_0) : allele_freqs
    grm0 = vanraden_grm(gm_0; allele_freqs = base_freqs)
    grmt = vanraden_grm(gm_t; allele_freqs = base_freqs)
    return _grm_temporal_ne(def, grm0, grmt, generations, scope, ploidy)
end

# ==============================================================================
# 5. Classical Demographic / Breeding Corrections
# ==============================================================================

"""
    wright_fisher_ne(N::Real; ploidy=2, scope=:local) -> EffectiveSizeEstimate

Return the idealised Wright–Fisher baseline effective size ``N_e = N`` (where variance,
inbreeding, coalescent, eigenvalue, and additive-variance effective sizes all coincide).
"""
function wright_fisher_ne(N::Real; ploidy::Int = 2, scope::Symbol = :local)
    Nf = _check_positive(N, :N)
    p = _check_ploidy(ploidy)
    ret = max(0.0, 1.0 - 1.0 / (p * Nf))
    return EffectiveSizeEstimate(
        Nf, ret, VarianceEffectiveSize(); scope,
        timescale = :contemporary, source = :analytical, ploidy = p,
        notes = "idealised Wright-Fisher baseline (N_e = N)"
    )
end

"""
    sex_ratio_ne(N_females::Real, N_males::Real; ploidy=2,
                 scope=:local) -> EffectiveSizeEstimate

Wright's (1931) unequal-sex-ratio effective population size:

```math
N_e = \\frac{4 N_f N_m}{N_f + N_m}.
```
"""
function sex_ratio_ne(N_females::Real, N_males::Real; ploidy::Int = 2, scope::Symbol = :local)
    nf = _check_positive(N_females, :N_females)
    nm = _check_positive(N_males, :N_males)
    p = _check_ploidy(ploidy)
    ne = (4.0 * nf * nm) / (nf + nm)
    ret = max(0.0, 1.0 - 1.0 / (p * ne))
    return EffectiveSizeEstimate(
        ne, ret, InbreedingEffectiveSize(); scope,
        timescale = :contemporary, source = :analytical, ploidy = p,
        notes = "Wright unequal sex-ratio correction (N_f=$nf, N_m=$nm)"
    )
end

"""
    family_size_variance_ne(N::Real, k_mean::Real, k_var::Real; type=:inbreeding,
                            ploidy=2, scope=:local) -> EffectiveSizeEstimate

Crow & Denniston (1988) effective population size under non-Poisson variance in family size
(gametes contributed per parent: mean `k_mean`, sample variance `k_var`):

- `type = :inbreeding`: ``N_{e,I} = (N \\bar{k} - 1) / (\\bar{k} - 1 + V_k / \\bar{k})``
  (reflects parental size ``N_{t-1}`` in growing/shrinking populations).
- `type = :variance`: ``N_{e,V} = N \\bar{k} / (1 + V_k / \\bar{k})``
  (reflects offspring size ``N_t = N \\bar{k} / 2`` in growing/shrinking populations).
"""
function family_size_variance_ne(
        N::Real, k_mean::Real, k_var::Real;
        type::Symbol = :inbreeding, ploidy::Int = 2,
        scope::Symbol = :local
    )
    Nf = _check_positive(N, :N)
    km = _check_positive(k_mean, :k_mean)
    kv = _check_nonnegative(k_var, :k_var)
    p = _check_ploidy(ploidy)
    type in (:inbreeding, :variance) ||
        throw(EffectiveSizeDomainError(:type, type, "must be :inbreeding or :variance"))
    if type === :inbreeding
        num = Nf * km - 1.0
        den = km - 1.0 + kv / km
        ne = (num > 0.0 && den > 0.0) ? num / den : NaN
        ret = (isfinite(ne) && ne > 0.0) ? max(0.0, 1.0 - 1.0 / (p * ne)) : NaN
        return EffectiveSizeEstimate(
            ne, ret, InbreedingEffectiveSize(); scope,
            timescale = :contemporary, source = :analytical, ploidy = p,
            notes = "Crow-Denniston family-size-variance N_{e,I} (k_bar=$km, V_k=$kv)"
        )
    else
        ne = (Nf * km) / (1.0 + kv / km)
        ret = max(0.0, 1.0 - 1.0 / (p * ne))
        return EffectiveSizeEstimate(
            ne, ret, VarianceEffectiveSize(); scope,
            timescale = :contemporary, source = :analytical, ploidy = p,
            notes = "Crow-Denniston family-size-variance N_{e,V} (k_bar=$km, V_k=$kv)"
        )
    end
end

"""
    crow_denniston_ne(N_f, N_m, k_mean_f, k_var_f, k_mean_m, k_var_m;
                      type=:inbreeding, ploidy=2, scope=:local) -> EffectiveSizeEstimate

Separate-sexes Crow & Denniston (1988) effective population size combining sex-specific
inbreeding or variance effective sizes via ``1 / N_e = 1 / (4 N_{e,f}) + 1 / (4 N_{e,m})``.
"""
function crow_denniston_ne(
        N_f::Real, N_m::Real, k_mean_f::Real, k_var_f::Real,
        k_mean_m::Real, k_var_m::Real; type::Symbol = :inbreeding,
        ploidy::Int = 2, scope::Symbol = :local
    )
    est_f = family_size_variance_ne(N_f, k_mean_f, k_var_f; type, ploidy, scope)
    est_m = family_size_variance_ne(N_m, k_mean_m, k_var_m; type, ploidy, scope)
    def = type === :inbreeding ? InbreedingEffectiveSize() : VarianceEffectiveSize()
    if !(
            isfinite(est_f.value) && est_f.value > 0.0 && isfinite(est_m.value) &&
                est_m.value > 0.0
        )
        return EffectiveSizeEstimate(
            NaN, NaN, def; scope, timescale = :contemporary,
            source = :analytical, ploidy,
            notes = "sex-specific Crow-Denniston Ne undefined"
        )
    end
    ne = 1.0 / (0.25 / est_f.value + 0.25 / est_m.value)
    ret = max(0.0, 1.0 - 1.0 / (ploidy * ne))
    return EffectiveSizeEstimate(
        ne, ret, def; scope, timescale = :contemporary,
        source = :analytical, ploidy,
        notes = "separate-sexes Crow-Denniston $(type) Ne (Ne_f=$(round(est_f.value; digits = 2)), Ne_m=$(round(est_m.value; digits = 2)))"
    )
end

"""
    ryman_laikre_ne(x::Real, ne_captive::Real, ne_wild::Real; ploidy=2,
                    scope=:local) -> EffectiveSizeEstimate

Ryman & Laikre (1991) effective population size of a wild population supplemented by a
captive/hatchery breeding program contributing fraction `x ∈ [0, 1]` of the reproducing
generation:

```math
N_e = \\frac{1}{\\dfrac{x^2}{N_{e,c}} + \\dfrac{(1 - x)^2}{N_{e,w}}}.
```

The maximum combined effective size ``N_{e,\\max} = N_{e,c} + N_{e,w}`` occurs at
``x_{\\text{opt}} = N_{e,c} / (N_{e,c} + N_{e,w})``, whereas stocking above the neutral
threshold [`ryman_laikre_neutral_fraction`](@ref) ``x^* = 2 N_{e,c} / (N_{e,c} + N_{e,w})``
depresses total ``N_e`` below the unsupplemented wild effective size ``N_{e,w}``.
"""
function ryman_laikre_ne(
        x::Real, ne_captive::Real, ne_wild::Real; ploidy::Int = 2,
        scope::Symbol = :local
    )
    xf = _check_probability(x, :x)
    nc = _check_positive(ne_captive, :ne_captive)
    nw = _check_positive(ne_wild, :ne_wild)
    p = _check_ploidy(ploidy)
    term_c = xf == 0.0 ? 0.0 : (xf * xf) / nc
    term_w = xf == 1.0 ? 0.0 : ((1.0 - xf) * (1.0 - xf)) / nw
    ne = 1.0 / (term_c + term_w)
    ret = max(0.0, 1.0 - 1.0 / (p * ne))
    def = RymanLaikreEffectiveSize(; stocking_fraction = xf, ne_captive = nc, ne_wild = nw)
    return EffectiveSizeEstimate(
        ne, ret, def; scope, timescale = :contemporary,
        source = :analytical, ploidy = p,
        notes = "Ryman-Laikre supportive breeding Ne (x=$xf, Ne_c=$nc, Ne_w=$nw)"
    )
end

"""
    ryman_laikre_neutral_fraction(ne_captive::Real, ne_wild::Real) -> Float64

Critical captive stocking fraction ``x^*`` in the Ryman–Laikre (1991) model above which
supportive breeding reduces total effective population size below the unsupplemented wild
effective size ``N_{e,w}``:

```math
x^* = \\min\\!\\left(1, \\frac{2 N_{e,c}}{N_{e,c} + N_{e,w}}\\right).
```

Whenever ``N_{e,c} < N_{e,w}``, ``x^* = 2 N_{e,c} / (N_{e,c} + N_{e,w}) \\in (0, 1)``
satisfies `ryman_laikre_ne(x^*, ne_captive, ne_wild).value ≈ ne_wild`; when
``N_{e,c} \\ge N_{e,w}``, no stocking fraction in `[0, 1]` lowers ``N_e`` below
``N_{e,w}`` and `1.0` is returned.
"""
function ryman_laikre_neutral_fraction(ne_captive::Real, ne_wild::Real)
    nc = _check_positive(ne_captive, :ne_captive)
    nw = _check_positive(ne_wild, :ne_wild)
    return min(1.0, (2.0 * nc) / (nc + nw))
end

"""
    haplodiploid_ne(N_females::Real, N_males::Real;
                    scope=:local) -> EffectiveSizeEstimate

Wright's (1933) / Zayed & Packer's (2005) effective population size for haplodiploid
species (diploid females `N_females > 0`, haploid males `N_males > 0`):

```math
N_e = \\frac{9 N_f N_m}{4 N_m + 2 N_f}.
```

Reported on the standard diploid autosomal-equivalent drift scale (`ploidy = 2`,
per-generation retention ``1 - 1 / (2 N_e)``). At an equal breeding sex ratio
``N_f = N_m = N / 2``, ``N_e = 0.75 N < N``.
"""
function haplodiploid_ne(N_females::Real, N_males::Real; scope::Symbol = :local)
    nf = _check_positive(N_females, :N_females)
    nm = _check_positive(N_males, :N_males)
    ne = (9.0 * nf * nm) / (4.0 * nm + 2.0 * nf)
    ret = max(0.0, 1.0 - 1.0 / (2.0 * ne))
    def = HaplodiploidEffectiveSize(; female_fraction = nf / (nf + nm))
    return EffectiveSizeEstimate(
        ne, ret, def; scope, timescale = :contemporary,
        source = :analytical, ploidy = 2,
        notes = "Wright haplodiploid effective size (N_f=$nf, N_m=$nm, autosomal-equivalent ploidy=2)"
    )
end

# ==============================================================================
# 6. Coalescent & Site-Frequency Spectrum (SFS) N_{e,C} and N_{e,mu}
# ==============================================================================

"""
    SiteFrequencySpectrum(counts, n_samples; sequence_length=1.0, folded=false)

Site-frequency spectrum (SFS) for `n_samples` sampled haploid chromosomes (`n >= 4`) over
`sequence_length` callable sites.

- Unfolded (`folded = false`): `counts` has length `n_samples - 1`, where `counts[i]` is
  the number of segregating sites with derived allele count `i`.
- Folded (`folded = true`): `counts` has length `div(n_samples, 2)`, where `counts[i]` is
  the number of segregating sites with minor allele count `i`.
"""
struct SiteFrequencySpectrum
    counts::Vector{Float64}
    n_samples::Int
    sequence_length::Float64
    folded::Bool
end

function SiteFrequencySpectrum(
        counts::AbstractVector{<:Real}, n_samples::Integer;
        sequence_length::Real = 1.0, folded::Bool = false
    )
    n = Int(n_samples)
    n >= 4 || throw(
        EffectiveSizeDomainError(
            :n_samples, n_samples,
            "SFS requires at least 4 sampled chromosomes"
        )
    )
    L = _check_positive(sequence_length, :sequence_length)
    expected_len = folded ? div(n, 2) : (n - 1)
    length(counts) == expected_len ||
        throw(DimensionMismatch("expected $expected_len SFS bins for n_samples=$n (folded=$folded), got $(length(counts))"))
    c_vec = Float64[_check_nonnegative(x, :counts) for x in counts]
    return SiteFrequencySpectrum(c_vec, n, L, folded)
end

function _harmonic_sums(n::Int)
    a1 = 0.0
    a2 = 0.0
    for i in 1:(n - 1)
        inv_i = 1.0 / i
        a1 += inv_i
        a2 += inv_i * inv_i
    end
    return a1, a2
end

"""
    watterson_theta(sfs::SiteFrequencySpectrum) -> Float64

Compute Watterson's (1975) per-site population mutation parameter ``\\hat{\\theta}_W = S / (a_1 L)``.
"""
function watterson_theta(sfs::SiteFrequencySpectrum)
    a1, _ = _harmonic_sums(sfs.n_samples)
    S = sum(sfs.counts)
    return S / (a1 * sfs.sequence_length)
end

"""
    nucleotide_diversity(sfs::SiteFrequencySpectrum) -> Float64

Compute Tajima's (1983) per-site mean pairwise nucleotide diversity ``\\hat{\\pi}`` from an
unfolded or folded [`SiteFrequencySpectrum`](@ref).
"""
function nucleotide_diversity(sfs::SiteFrequencySpectrum)
    n = sfs.n_samples
    pairs = 0.5 * n * (n - 1)
    acc = 0.0
    for i in eachindex(sfs.counts)
        acc += Float64(i * (n - i)) * sfs.counts[i]
    end
    return acc / (pairs * sfs.sequence_length)
end

"""
    tajima_d(sfs::SiteFrequencySpectrum) -> Float64

Compute Tajima's (1989) neutrality test statistic ``D`` comparing pairwise diversity
``\\hat{\\pi}`` against Watterson's ``\\hat{\\theta}_W``. Returns `NaN` when fewer than 2
segregating sites are present.
"""
function tajima_d(sfs::SiteFrequencySpectrum)
    n = sfs.n_samples
    S = sum(sfs.counts)
    S >= 2.0 || return NaN
    a1, a2 = _harmonic_sums(n)
    theta_w = S / a1
    theta_pi = nucleotide_diversity(sfs) * sfs.sequence_length
    b1 = (n + 1.0) / (3.0 * (n - 1.0))
    b2 = (2.0 * (n * n + n + 3.0)) / (9.0 * n * (n - 1.0))
    c1 = b1 - 1.0 / a1
    c2 = b2 - (n + 2.0) / (a1 * n) + a2 / (a1 * a1)
    e1 = c1 / a1
    e2 = c2 / (a1 * a1 + a2)
    denom = sqrt(max(0.0, e1 * S + e2 * S * (S - 1.0)))
    denom > 0.0 || return NaN
    return (theta_pi - theta_w) / denom
end

"""
    fu_li_diagnostics(sfs::SiteFrequencySpectrum) -> NamedTuple

Compute Fu & Li's (1993; Simonsen et al. 1995) ``D^*`` and ``F^*`` neutrality diagnostics
from singletons in a folded or unfolded [`SiteFrequencySpectrum`](@ref), plus unfolded
``D`` when `!sfs.folded`. Returns `(; D_star, F_star, D_unfolded, singletons)`.
"""
function fu_li_diagnostics(sfs::SiteFrequencySpectrum)
    n = sfs.n_samples
    S = sum(sfs.counts)
    eta1 = sfs.folded ? sfs.counts[1] : (sfs.counts[1] + sfs.counts[end])
    if S < 2.0
        return (; D_star = NaN, F_star = NaN, D_unfolded = NaN, singletons = eta1)
    end
    an, bn = _harmonic_sums(n)
    an1 = an + 1.0 / n
    nf = Float64(n)
    cn = 2.0 * (nf * an - 2.0 * (nf - 1.0)) / ((nf - 1.0) * (nf - 2.0))
    dn = cn + (nf - 2.0) / ((nf - 1.0)^2) +
        (2.0 / (nf - 1.0)) * (1.5 - (2.0 * an1 - 3.0) / (nf - 2.0) - 1.0 / nf)
    vD_star = (
        ((nf / (nf - 1.0))^2) * bn + an * an * dn -
            2.0 * (nf * an * (an + 1.0)) / ((nf - 1.0)^2)
    ) / (an * an + bn)
    uD_star = (nf / (nf - 1.0)) * (an - nf / (nf - 1.0)) - vD_star
    var_D_star = uD_star * S + vD_star * S * S
    D_star = var_D_star > 0.0 ? ((nf / (nf - 1.0)) * S - an * eta1) / sqrt(var_D_star) : NaN

    # Simonsen, Churchill & Aquadro (1995) verified F* variance coefficients
    vF_star = (
        (2.0 * nf^3 + 110.0 * nf^2 - 255.0 * nf + 153.0) /
            (9.0 * nf * nf * (nf - 1.0)) +
            (2.0 * (nf - 1.0) * an) / (nf * nf) - 8.0 * bn / nf
    ) / (an * an + bn)
    uF_star = (
        (4.0 * nf * nf + 19.0 * nf + 3.0 - 12.0 * (nf + 1.0) * an1) /
            (3.0 * nf * (nf - 1.0))
    ) / an - vF_star
    theta_pi = nucleotide_diversity(sfs) * sfs.sequence_length
    var_F_star = uF_star * S + vF_star * S * S
    F_star = var_F_star > 0.0 ?
        (theta_pi - ((nf - 1.0) / nf) * eta1) / sqrt(var_F_star) : NaN

    D_unfolded = if !sfs.folded
        xi1 = sfs.counts[1]
        vD = 1.0 + (an * an / (bn + an * an)) * (cn - (nf + 1.0) / (nf - 1.0))
        uD = an - 1.0 - vD
        var_D = uD * S + vD * S * S
        var_D > 0.0 ? (S - an * xi1) / sqrt(var_D) : NaN
    else
        NaN
    end

    return (; D_star, F_star, D_unfolded, singletons = eta1)
end

"""
    SFSResult

Comprehensive summary of a [`SiteFrequencySpectrum`](@ref), including Watterson's
`theta_watterson`, Tajima's `pi_diversity`, `tajima_d`, Fu–Li `fu_li_d_star` and
`fu_li_f_star`, and historical coalescent and mutation effective population sizes when
`mutation_rate` is supplied.
"""
struct SFSResult
    theta_watterson::Float64
    pi_diversity::Float64
    tajima_d::Float64
    fu_li_d_star::Float64
    fu_li_f_star::Float64
    segregating_sites::Float64
    n_samples::Int
    sequence_length::Float64
    coalescent_ne::Union{Nothing, EffectiveSizeEstimate{CoalescentEffectiveSize}}
    mutation_ne::Union{Nothing, EffectiveSizeEstimate{MutationEffectiveSize}}
end

function EcologicalInterfaces.effective_size(
        def::CoalescentEffectiveSize,
        sfs::SiteFrequencySpectrum;
        scope::Symbol = :global, ploidy::Int = 2
    )
    def.mutation_rate === nothing &&
        throw(
        EffectiveSizeDomainError(
            :mutation_rate, nothing,
            "CoalescentEffectiveSize(; mutation_rate=mu) requires a positive mutation_rate to invert SFS diversity pi = 2 * ploidy * N_{e,C} * mu"
        )
    )
    pi_val = nucleotide_diversity(sfs)
    return effective_size(
        def, pi_val; scope, timescale = :historical, source = :estimated,
        ploidy,
        notes = "SFS pairwise diversity pi=$(round(pi_val; sigdigits = 4)) (historical equilibrium N_{e,C})"
    )
end

function EcologicalInterfaces.effective_size(
        def::MutationEffectiveSize,
        sfs::SiteFrequencySpectrum;
        scope::Symbol = :global, ploidy::Int = 2
    )
    def.mutation_rate === nothing &&
        throw(
        EffectiveSizeDomainError(
            :mutation_rate, nothing,
            "MutationEffectiveSize(; mutation_rate=mu) requires a positive mutation_rate to invert theta_W = 2 * ploidy * N_{e,mu} * mu"
        )
    )
    p = _check_ploidy(ploidy)
    tw = watterson_theta(sfs)
    ne = tw / (2.0 * p * def.mutation_rate)
    ret = ne > 0.0 ? max(0.0, 1.0 - 1.0 / (p * ne)) : NaN
    return EffectiveSizeEstimate(
        ne, ret, def; scope, timescale = :historical,
        source = :estimated, ploidy = p,
        notes = "Watterson theta_W=$(round(tw; sigdigits = 4)) (historical equilibrium N_{e,mu})"
    )
end

"""
    sfs_summary(sfs::SiteFrequencySpectrum; mutation_rate=nothing, ploidy=2,
                scope=:global) -> SFSResult

Compute all standard site-frequency-spectrum diversity and neutrality statistics
(`watterson_theta`, `nucleotide_diversity`, `tajima_d`, `fu_li_diagnostics`) together with
historical coalescent (`N_{e,C}`) and mutation (`N_{e,mu}`) effective population size
estimates when `mutation_rate` is provided.
"""
function sfs_summary(
        sfs::SiteFrequencySpectrum;
        mutation_rate::Union{Nothing, Real} = nothing, ploidy::Int = 2,
        scope::Symbol = :global
    )
    tw = watterson_theta(sfs)
    pi_val = nucleotide_diversity(sfs)
    td = tajima_d(sfs)
    fl = fu_li_diagnostics(sfs)
    ne_c = mutation_rate === nothing ? nothing :
        effective_size(CoalescentEffectiveSize(; mutation_rate), sfs; scope, ploidy)
    ne_m = mutation_rate === nothing ? nothing :
        effective_size(MutationEffectiveSize(; mutation_rate), sfs; scope, ploidy)
    return SFSResult(
        tw, pi_val, td, fl.D_star, fl.F_star, sum(sfs.counts), sfs.n_samples,
        sfs.sequence_length, ne_c, ne_m
    )
end

# ==============================================================================
# 7. Genetic sampling precision & required sample size planning
# ==============================================================================

"""
    required_genetic_sample_size(ne_target::Real; method=:temporal, target_cv=0.2,
                                 n_loci=50, alleles_per_locus=2, generations=5.0,
                                 sampling_plan=2, census_size=nothing,
                                 mating_system=:random, ploidy=2) -> NamedTuple

Calculate the per-sample individual count `S` required to estimate `ne_target` to a target
asymptotic coefficient of variation `target_cv` (relative standard error of `1 / N_e`) under
either `:temporal` (Waples 1989 chi-squared variance of `F_hat`) or `:ld` (Hill 1981 /
Waples & Do 2008 pairwise `r^2` variance) sampling.

Returns `(; sample_size, achieved_cv, expected_signal, sampling_noise, signal_to_noise,
df_or_pairs, method)`.
"""
function required_genetic_sample_size(
        ne_target::Real; method::Symbol = :temporal,
        target_cv::Real = 0.2, n_loci::Integer = 50,
        alleles_per_locus::Integer = 2, generations::Real = 5.0,
        sampling_plan::Integer = 2,
        census_size::Union{Nothing, Real} = nothing,
        mating_system::Symbol = :random, ploidy::Integer = 2
    )
    ne = _check_positive(ne_target, :ne_target)
    cv_req = _check_positive(target_cv, :target_cv)
    L = Int(n_loci)
    L >= 2 || throw(EffectiveSizeDomainError(:n_loci, n_loci, "must be >= 2"))
    K = Int(alleles_per_locus)
    K >= 2 ||
        throw(
        EffectiveSizeDomainError(
            :alleles_per_locus, alleles_per_locus,
            "must be >= 2"
        )
    )
    p = _check_ploidy(ploidy)
    method in (:temporal, :ld) ||
        throw(EffectiveSizeDomainError(:method, method, "must be :temporal or :ld"))

    if method === :temporal
        t = _check_positive(generations, :generations)
        plan = Int(sampling_plan)
        plan in (1, 2) ||
            throw(EffectiveSizeDomainError(:sampling_plan, sampling_plan, "must be 1 or 2"))
        df = Float64(L * (K - 1))
        F_drift = t / (p * ne)
        plan_corr = if plan == 1
            nc = census_size === nothing ? ne : _check_positive(census_size, :census_size)
            2.0 / (p * nc)
        else
            0.0
        end
        # CV(F') = sqrt(2 / df) * (F_drift + 2 / (p * S) - plan_corr) / F_drift <= cv_req
        factor = sqrt(2.0 / df)
        if factor >= cv_req
            # Even with infinite sample size, locus count limits precision
            return (;
                sample_size = typemax(Int), achieved_cv = factor,
                expected_signal = F_drift, sampling_noise = 0.0, signal_to_noise = Inf,
                df_or_pairs = df, method, feasible = false,
            )
        end
        max_noise = F_drift * (cv_req / factor - 1.0) + plan_corr
        S_req = max(4, ceil(Int, 2.0 / (p * max(max_noise, 1.0e-12))))
        noise = max(0.0, 2.0 / (p * S_req) - plan_corr)
        cv_ach = factor * (F_drift + noise) / F_drift
        return (;
            sample_size = S_req, achieved_cv = cv_ach, expected_signal = F_drift,
            sampling_noise = noise, signal_to_noise = noise > 0 ? F_drift / noise : Inf,
            df_or_pairs = df, method, feasible = true,
        )
    else
        mating_system in (:random, :monogamy) ||
            throw(
            EffectiveSizeDomainError(
                :mating_system, mating_system,
                "must be :random or :monogamy"
            )
        )
        n_pairs = Float64(div(L * (L - 1), 2))
        r2_drift = (mating_system === :monogamy ? 2.0 : 1.0) / (3.0 * ne)
        factor = sqrt(2.0 / n_pairs)
        if factor >= cv_req
            return (;
                sample_size = typemax(Int), achieved_cv = factor,
                expected_signal = r2_drift, sampling_noise = 0.0, signal_to_noise = Inf,
                df_or_pairs = n_pairs, method, feasible = false,
            )
        end
        max_noise = r2_drift * (cv_req / factor - 1.0)
        # Solve 1/S + 3.19/S^2 <= max_noise cleanly via integer search/quadratic bound
        S_approx = max(10, ceil(Int, 1.0 / max(max_noise, 1.0e-12)))
        S_req = S_approx
        while _waples2006_expected_r2(Float64(S_req)) > max_noise && S_req < 10_000_000
            S_req = max(S_req + 1, ceil(Int, 1.1 * S_req))
        end
        # Tighten downwards if overshot
        while S_req > 10 && _waples2006_expected_r2(Float64(S_req - 1)) <= max_noise
            S_req -= 1
        end
        noise = _waples2006_expected_r2(Float64(S_req))
        cv_ach = factor * (r2_drift + noise) / r2_drift
        return (;
            sample_size = S_req, achieved_cv = cv_ach, expected_signal = r2_drift,
            sampling_noise = noise, signal_to_noise = r2_drift / noise,
            df_or_pairs = n_pairs, method, feasible = true,
        )
    end
end
