# Pluggable AbstractEffectiveSizeDefinition subtypes extending EcologicalInterfaces.jl.

"""
    LinkageDisequilibriumEffectiveSize(; mating_system=:random, p_crit=0.02,
                                       recombination_rate=0.5)

Pluggable effective population size definition (`<: AbstractEffectiveSizeDefinition`)
estimating contemporary breeding effective size from single-sample linkage disequilibrium
(Hill 1981; Waples 2006; Waples & Do 2008).

# Fields
- `mating_system::Symbol`: `:random` (default) or `:monogamy`.
- `p_crit::Float64`: minor-allele-frequency threshold in `[0, 0.5)` excluding rare alleles
  that bias Burrows' composite `r^2` (default `0.02`).
- `recombination_rate::Float64`: recombination fraction `c` in `(0, 0.5]` (`0.5` for
  unlinked loci, default `0.5`).
"""
struct LinkageDisequilibriumEffectiveSize <: AbstractEffectiveSizeDefinition
    mating_system::Symbol
    p_crit::Float64
    recombination_rate::Float64
    function LinkageDisequilibriumEffectiveSize(; mating_system::Symbol=:random,
                                                p_crit::Real=0.02,
                                                recombination_rate::Real=0.5)
        mating_system in (:random, :monogamy) ||
            throw(EffectiveSizeDomainError(:mating_system, mating_system,
                                           "must be :random or :monogamy"))
        pc = Float64(p_crit)
        (isfinite(pc) && 0.0 <= pc < 0.5) ||
            throw(EffectiveSizeDomainError(:p_crit, p_crit, "must lie in [0, 0.5)"))
        c = Float64(recombination_rate)
        (isfinite(c) && 0.0 < c <= 0.5) ||
            throw(EffectiveSizeDomainError(:recombination_rate, recombination_rate,
                                           "must lie in (0, 0.5]"))
        return new(mating_system, pc, c)
    end
end

"""
    DemographicEffectiveSize(; method=:hill, sex_ratio=0.5, offspring_variance_ratio=1.0)

Pluggable demographic effective population size definition
(`<:` `EcologicalInterfaces.AbstractEffectiveSizeDefinition`) capturing unequal sex ratio,
offspring-number overdispersion, and overlapping-generation life history (Hill 1972;
Crow & Denniston 1988; Waples, Antao & Luikart 2011).

When applied to a scalar census size `N`, computes the closed-form separate-sexes Crow &
Denniston effective size `N_e = 4 * p_f * (1 - p_f) * N / ((1 + phi) / 2)` where `p_f` is
`sex_ratio` and `phi = offspring_variance_ratio` (`V_k / k_bar`, equal to `1.0` for Poisson
reproduction). When `MatrixProjectionModels.jl` or `IntegralProjectionModels.jl` is loaded,
dispatches on `MatrixProjectionModel`, `MPMProblem`, `ComposedKernel`, and `IPMProblem`
to compute overlapping-generation cohort `N_e`, generation time `T`, and lifetime
reproductive success variance `V_k`.
"""
struct DemographicEffectiveSize <: AbstractEffectiveSizeDefinition
    method::Symbol
    sex_ratio::Float64
    offspring_variance_ratio::Float64
    function DemographicEffectiveSize(; method::Symbol=:hill, sex_ratio::Real=0.5,
                                      offspring_variance_ratio::Real=1.0)
        method in (:hill, :engen_lande_saether, :crow_denniston) ||
            throw(EffectiveSizeDomainError(:method, method,
                                           "must be :hill, :engen_lande_saether, or :crow_denniston"))
        sr = _check_probability(sex_ratio, :sex_ratio; strict_lower=true, strict_upper=true)
        ovr = _check_nonnegative(offspring_variance_ratio, :offspring_variance_ratio)
        return new(method, sr, ovr)
    end
end

function EcologicalInterfaces.effective_size(def::DemographicEffectiveSize, N::Real;
                                             scope::Symbol=:local,
                                             timescale::Symbol=:contemporary,
                                             source::Symbol=:analytical, ploidy::Int=2,
                                             notes::AbstractString="")
    Nf = _check_nonnegative(N, :N)
    p = _check_ploidy(ploidy)
    if Nf == 0.0
        return EffectiveSizeEstimate(0.0, NaN, def; scope, timescale, source, ploidy=p,
                                     notes=isempty(notes) ? "zero census abundance" : notes)
    end
    sex_factor = 4.0 * def.sex_ratio * (1.0 - def.sex_ratio)
    # Under constant population size (k_bar = 2) with V_k / k_bar = offspring_variance_ratio:
    # Crow-Denniston ratio is 2 / (1 + V_k / k_bar).
    var_factor = 2.0 / (1.0 + def.offspring_variance_ratio)
    ne = Nf * sex_factor * var_factor
    ret = max(0.0, 1.0 - 1.0 / (p * ne))
    note = isempty(notes) ?
           "demographic closure (sex_ratio=$(def.sex_ratio), V_k/k_bar=$(def.offspring_variance_ratio))" :
           String(notes)
    return EffectiveSizeEstimate(ne, ret, def; scope, timescale, source, ploidy=p,
                                 notes=note)
end

"""
    FixedEffectiveSize(ne::Real)

Pluggable effective population size definition (`<: AbstractEffectiveSizeDefinition`)
holding `N_e` constant at a prescribed positive value `ne` (or `Inf` for an infinite ideal
population), independent of census abundance. Always marks `source = :imposed` in
[`EffectiveSizeEstimate`](@ref) unless overridden.
"""
struct FixedEffectiveSize <: AbstractEffectiveSizeDefinition
    ne::Float64
    function FixedEffectiveSize(ne::Real)
        v = Float64(ne)
        (v > 0.0 && !isnan(v)) ||
            throw(EffectiveSizeDomainError(:ne, ne, "must be positive (or Inf)"))
        return new(v)
    end
end

function EcologicalInterfaces.effective_size(def::FixedEffectiveSize, ::Real;
                                             scope::Symbol=:local,
                                             timescale::Symbol=:contemporary,
                                             source::Symbol=:imposed, ploidy::Int=2,
                                             notes::AbstractString="imposed constant effective size")
    p = _check_ploidy(ploidy)
    ret = isinf(def.ne) ? 1.0 : max(0.0, 1.0 - 1.0 / (p * def.ne))
    return EffectiveSizeEstimate(def.ne, ret, def; scope, timescale, source, ploidy=p,
                                 notes)
end

"""
    effective_size_from_estimate(est::EffectiveSizeEstimate;
                                 census_size=nothing) -> AbstractEffectiveSizeDefinition

Convert a point [`EffectiveSizeEstimate`](@ref) into a pluggable
`AbstractEffectiveSizeDefinition` suitable for coupled eco-evolutionary or viability
simulations:

- If `census_size` is provided and positive, returns `ProportionalEffectiveSize(est.value / census_size)`.
- Otherwise returns [`FixedEffectiveSize`](@ref)`(est.value)`.

Throws [`EffectiveSizeDomainError`](@ref) if `est.value` is `NaN` or non-positive.
"""
function effective_size_from_estimate(est::EffectiveSizeEstimate;
                                      census_size::Union{Nothing,Real}=nothing)
    (est.value > 0.0 && !isnan(est.value)) ||
        throw(EffectiveSizeDomainError(:est, est.value,
                                       "cannot build a closure from undefined or non-positive EffectiveSizeEstimate"))
    if census_size !== nothing
        nc = _check_positive(census_size, :census_size)
        isfinite(est.value) ||
            throw(EffectiveSizeDomainError(:est, est.value,
                                           "cannot compute finite Ne/Nc ratio from infinite Ne estimate"))
        return ProportionalEffectiveSize(est.value / nc)
    end
    return FixedEffectiveSize(est.value)
end
