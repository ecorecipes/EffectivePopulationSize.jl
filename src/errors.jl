# Typed domain and extension exceptions for EffectivePopulationSize.jl (ADR 0013).

"""
    EffectiveSizeError <: Exception

Abstract supertype for structured exceptions thrown by `EffectivePopulationSize.jl`.
"""
abstract type EffectiveSizeError <: Exception end

"""
    EffectiveSizeDomainError(field::Symbol, value, message::AbstractString)

Exception thrown when a model parameter, genetic matrix, or sample input violates its
mathematical or biological domain (for example non-positive sample size, invalid allele
frequency, cyclic pedigree, or indefinite additive genetic covariance matrix).
"""
struct EffectiveSizeDomainError <: EffectiveSizeError
    field::Symbol
    value::Any
    message::String
end

function Base.showerror(io::IO, err::EffectiveSizeDomainError)
    print(io, "EffectiveSizeDomainError for `", err.field, "` (got ", repr(err.value),
          "): ",
          err.message)
    return nothing
end

"""
    MissingEffectiveSizeExtensionError(func::Symbol, package::Symbol)

Exception thrown when an optional weak-dependency bridge function `func` is called before
loading `package` (for example `using MatrixProjectionModels`).
"""
struct MissingEffectiveSizeExtensionError <: EffectiveSizeError
    func::Symbol
    package::Symbol
end

function Base.showerror(io::IO, err::MissingEffectiveSizeExtensionError)
    print(io, "MissingEffectiveSizeExtensionError: `", err.func, "` requires loading `",
          err.package, "` first (`using ", err.package, "`).")
    return nothing
end

# Validation helpers
function _check_positive(val::Real, field::Symbol)
    f = Float64(val)
    (isfinite(f) && f > 0.0) ||
        throw(EffectiveSizeDomainError(field, val, "must be finite and strictly positive"))
    return f
end

function _check_nonnegative(val::Real, field::Symbol)
    f = Float64(val)
    (isfinite(f) && f >= 0.0) ||
        throw(EffectiveSizeDomainError(field, val, "must be finite and nonnegative"))
    return f
end

function _check_probability(val::Real, field::Symbol; strict_lower::Bool=false,
                            strict_upper::Bool=false)
    f = Float64(val)
    ok_low = strict_lower ? (f > 0.0) : (f >= 0.0)
    ok_high = strict_upper ? (f < 1.0) : (f <= 1.0)
    (isfinite(f) && ok_low && ok_high) ||
        throw(EffectiveSizeDomainError(field, val,
                                       "must lie in " *
                                       (strict_lower ? "(" : "[") * "0, 1" *
                                       (strict_upper ? ")" : "]")))
    return f
end

function _check_ploidy(ploidy::Integer)
    p = Int(ploidy)
    p >= 1 || throw(EffectiveSizeDomainError(:ploidy, ploidy, "ploidy must be at least 1"))
    return p
end

function _check_conf_level(level::Real)
    c = Float64(level)
    (isfinite(c) && 0.0 < c < 1.0) ||
        throw(EffectiveSizeDomainError(:level, level,
                                       "confidence level must lie strictly in (0, 1)"))
    return c
end
