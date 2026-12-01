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
    RymanLaikreEffectiveSize(; stocking_fraction=0.5, ne_captive=10.0,
                             ne_wild=nothing, wild_ne_ratio=0.2)
    RymanLaikreEffectiveSize(stocking_fraction, ne_captive; ne_wild=nothing,
                             wild_ne_ratio=0.2)
    RymanLaikreEffectiveSize(stocking_fraction, ne_captive, ne_wild; wild_ne_ratio=0.2)

Pluggable supportive-breeding effective population size definition
(`<: AbstractEffectiveSizeDefinition`) implementing the Ryman–Laikre (1991) effect for
mixed captive-reared and wild reproduction:

```math
N_e = \\left(\\frac{x^2}{N_{e,c}} + \\frac{(1 - x)^2}{N_{e,w}}\\right)^{-1},
```

where ``x = \\text{stocking\\_fraction} \\in [0, 1]`` is the genetic contribution of
captive-origin breeders with effective size ``N_{e,c} = \\text{ne\\_captive} > 0`` and
``N_{e,w}`` is the wild effective size.

When applied dynamically to a census abundance `N` via `effective_size(def, N)` (e.g., in
coupled eco-evolutionary PVA or moving-optimum simulations), uses `ne_wild` if fixed or
otherwise sets ``N_{e,w} = \\text{wild\\_ne\\_ratio} \\cdot N``. See also
[`ryman_laikre_ne`](@ref) and [`ryman_laikre_neutral_fraction`](@ref).

# Fields
- `stocking_fraction::Float64`: captive contribution fraction ``x \\in [0, 1]``.
- `ne_captive::Float64`: effective size ``N_{e,c} > 0`` of the captive/hatchery broodstock.
- `ne_wild::Union{Nothing,Float64}`: optional fixed wild effective size ``N_{e,w} > 0``
  (`nothing` to derive dynamically from census size `N * wild_ne_ratio`).
- `wild_ne_ratio::Float64`: wild ``N_{e,w} / N`` ratio (`> 0`, default `0.2`) used when
  `ne_wild === nothing`.
"""
struct RymanLaikreEffectiveSize <: AbstractEffectiveSizeDefinition
    stocking_fraction::Float64
    ne_captive::Float64
    ne_wild::Union{Nothing,Float64}
    wild_ne_ratio::Float64
    function RymanLaikreEffectiveSize(; stocking_fraction::Real=0.5, ne_captive::Real=10.0,
                                      ne_wild::Union{Nothing,Real}=nothing,
                                      wild_ne_ratio::Real=0.2)
        x = _check_probability(stocking_fraction, :stocking_fraction)
        nc = _check_positive(ne_captive, :ne_captive)
        nw = ne_wild === nothing ? nothing : _check_positive(ne_wild, :ne_wild)
        rho = _check_positive(wild_ne_ratio, :wild_ne_ratio)
        return new(x, nc, nw, rho)
    end
end

function RymanLaikreEffectiveSize(stocking_fraction::Real, ne_captive::Real;
                                  ne_wild::Union{Nothing,Real}=nothing,
                                  wild_ne_ratio::Real=0.2)
    return RymanLaikreEffectiveSize(; stocking_fraction, ne_captive, ne_wild, wild_ne_ratio)
end

function RymanLaikreEffectiveSize(stocking_fraction::Real, ne_captive::Real, ne_wild::Real;
                                  wild_ne_ratio::Real=0.2)
    return RymanLaikreEffectiveSize(; stocking_fraction, ne_captive, ne_wild, wild_ne_ratio)
end

function EcologicalInterfaces.effective_size(def::RymanLaikreEffectiveSize, N::Real;
                                             scope::Symbol=:local,
                                             timescale::Symbol=:contemporary,
                                             source::Symbol=:analytical, ploidy::Int=2,
                                             notes::AbstractString="")
    Nf = _check_nonnegative(N, :N)
    p = _check_ploidy(ploidy)
    nw = if def.ne_wild !== nothing
        def.ne_wild
    else
        if Nf == 0.0
            return EffectiveSizeEstimate(0.0, NaN, def; scope, timescale, source, ploidy=p,
                                         notes=isempty(notes) ? "zero census abundance" :
                                               String(notes))
        end
        def.wild_ne_ratio * Nf
    end
    x = def.stocking_fraction
    term_c = x == 0.0 ? 0.0 : (x * x) / def.ne_captive
    term_w = x == 1.0 ? 0.0 : ((1.0 - x) * (1.0 - x)) / nw
    ne = 1.0 / (term_c + term_w)
    ret = max(0.0, 1.0 - 1.0 / (p * ne))
    note = isempty(notes) ?
           "Ryman-Laikre supportive breeding (x=$(x), Ne_c=$(def.ne_captive), Ne_w=$(round(nw; sigdigits=4)))" :
           String(notes)
    return EffectiveSizeEstimate(ne, ret, def; scope, timescale, source, ploidy=p,
                                 notes=note)
end

"""
    HaplodiploidEffectiveSize(; female_fraction=0.5)
    HaplodiploidEffectiveSize(female_fraction)

Pluggable effective population size definition (`<: AbstractEffectiveSizeDefinition`) for
haplodiploid (and X-linked) genetic systems (Wright 1933; Crow & Kimura 1970; Zayed &
Packer 2005), where females are diploid and males are haploid:

```math
N_e = \\frac{9 N_f N_m}{4 N_f + 2 N_m}.
```

Reported on the standard diploid autosomal-equivalent scale (`ploidy = 2`, per-generation
drift rate ``1 / (2 N_e)``), so that an equal sex ratio ``N_f = N_m = N / 2`` gives
``N_e = 0.75 N < N``.

Supports both scalar census dispatch `effective_size(def, N)` (splitting total census
abundance `N` into `N_f = female_fraction * N` and `N_m = (1 - female_fraction) * N`) and
explicit two-sex dispatch `effective_size(def, N_females, N_males)`. See also
[`haplodiploid_ne`](@ref).

# Fields
- `female_fraction::Float64`: proportion of breeding females in `(0, 1)` (default `0.5`).
"""
struct HaplodiploidEffectiveSize <: AbstractEffectiveSizeDefinition
    female_fraction::Float64
    function HaplodiploidEffectiveSize(; female_fraction::Real=0.5)
        pf = _check_probability(female_fraction, :female_fraction; strict_lower=true,
                                strict_upper=true)
        return new(pf)
    end
end

function HaplodiploidEffectiveSize(female_fraction::Real)
    return HaplodiploidEffectiveSize(; female_fraction)
end

function EcologicalInterfaces.effective_size(def::HaplodiploidEffectiveSize, N::Real;
                                             scope::Symbol=:local,
                                             timescale::Symbol=:contemporary,
                                             source::Symbol=:analytical, ploidy::Int=2,
                                             notes::AbstractString="")
    Nf_tot = _check_nonnegative(N, :N)
    p = _check_ploidy(ploidy)
    p == 2 ||
        throw(EffectiveSizeDomainError(:ploidy, ploidy,
                                       "HaplodiploidEffectiveSize uses autosomal-equivalent ploidy = 2 (drift rate 1 / (2 N_e))"))
    if Nf_tot == 0.0
        return EffectiveSizeEstimate(0.0, NaN, def; scope, timescale, source, ploidy=2,
                                     notes=isempty(notes) ? "zero census abundance" :
                                           String(notes))
    end
    nf = def.female_fraction * Nf_tot
    nm = (1.0 - def.female_fraction) * Nf_tot
    ne = (9.0 * nf * nm) / (4.0 * nf + 2.0 * nm)
    ret = max(0.0, 1.0 - 1.0 / (2.0 * ne))
    note = isempty(notes) ?
           "Wright haplodiploid effective size (female_fraction=$(def.female_fraction), autosomal-equivalent ploidy=2)" :
           String(notes)
    return EffectiveSizeEstimate(ne, ret, def; scope, timescale, source, ploidy=2,
                                 notes=note)
end

function EcologicalInterfaces.effective_size(def::HaplodiploidEffectiveSize,
                                             N_females::Real, N_males::Real;
                                             scope::Symbol=:local,
                                             timescale::Symbol=:contemporary,
                                             source::Symbol=:analytical, ploidy::Int=2,
                                             notes::AbstractString="")
    nf = _check_nonnegative(N_females, :N_females)
    nm = _check_nonnegative(N_males, :N_males)
    p = _check_ploidy(ploidy)
    p == 2 ||
        throw(EffectiveSizeDomainError(:ploidy, ploidy,
                                       "HaplodiploidEffectiveSize uses autosomal-equivalent ploidy = 2 (drift rate 1 / (2 N_e))"))
    if nf == 0.0 || nm == 0.0
        return EffectiveSizeEstimate(0.0, NaN, def; scope, timescale, source, ploidy=2,
                                     notes=isempty(notes) ?
                                           "zero breeding females or males" : String(notes))
    end
    ne = (9.0 * nf * nm) / (4.0 * nf + 2.0 * nm)
    ret = max(0.0, 1.0 - 1.0 / (2.0 * ne))
    note = isempty(notes) ?
           "Wright haplodiploid effective size (N_f=$nf, N_m=$nm, autosomal-equivalent ploidy=2)" :
           String(notes)
    return EffectiveSizeEstimate(ne, ret, def; scope, timescale, source, ploidy=2,
                                 notes=note)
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
