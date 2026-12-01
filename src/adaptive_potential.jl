# Quantitative genetics, Hansen-Houle (2008) evolvability metrics, environment-specific
# adaptive variance A(E) = beta(E)' G(E) beta(E), additive-variance retention N_{e,AV},
# and the exploratory proposed directional adaptive-variance effective size N_{e,adapt}(E).

# ==============================================================================
# 1. Positive-semidefinite G-matrix validation & GeneticCovarianceSpec
# ==============================================================================

function _validate_psd_matrix(M::AbstractMatrix{<:Real}, field::Symbol;
                              sym_tol::Float64=1e-8, eig_tol::Float64=1e-9)
    n, m = size(M)
    (n >= 1 && n == m) ||
        throw(DimensionMismatch("$field must be a non-empty square matrix, got ($n, $m)"))
    A = Matrix{Float64}(M)
    all(isfinite, A) ||
        throw(EffectiveSizeDomainError(field, M, "matrix entries must be finite"))
    asym = maximum(abs.(A .- transpose(A)))
    asym <= sym_tol ||
        throw(EffectiveSizeDomainError(field, asym,
                                       "matrix must be symmetric (max asymmetry = $asym > $sym_tol)"))
    S = Symmetric(0.5 .* (A .+ transpose(A)))
    lam_min = eigmin(S)
    lam_min >= -eig_tol ||
        throw(EffectiveSizeDomainError(field, lam_min,
                                       "matrix must be positive semidefinite (minimum eigenvalue = $lam_min < -$eig_tol)"))
    return Matrix{Float64}(S)
end

"""
    GeneticCovarianceSpec(G, selection_gradient; P=nothing, trait_names=nothing,
                          environment=:default, drift_replicates=nothing)

Multivariate quantitative-genetic specification for environment `environment`:

- `G::Matrix{Float64}`: symmetric positive-semidefinite additive genetic covariance matrix
  ``\\mathbf{G}(E)`` (validated on construction).
- `P::Union{Nothing,Matrix{Float64}}`: optional symmetric positive-semidefinite phenotypic
  covariance matrix ``\\mathbf{P}(E)``.
- `selection_gradient::Vector{Float64}`: phenotypic selection gradient
  ``\\boldsymbol{\\beta}(E)``.
- `trait_names::Vector{Symbol}`: optional trait labels.
- `environment::Symbol`: environment label (default `:default`).
- `drift_replicates::Union{Nothing,Vector{Matrix{Float64}}}`: optional replicate
  post-drift additive covariance matrices ``\\mathbf{G}'_r(E)`` used to estimate
  ``N_{e,AV}``, the proposed directional ``N_{e,\\mathrm{adapt}}(E)``, and bootstrap
  uncertainty intervals.
"""
struct GeneticCovarianceSpec
    G::Matrix{Float64}
    P::Union{Nothing,Matrix{Float64}}
    selection_gradient::Vector{Float64}
    trait_names::Vector{Symbol}
    environment::Symbol
    drift_replicates::Union{Nothing,Vector{Matrix{Float64}}}
end

function GeneticCovarianceSpec(G::AbstractMatrix{<:Real},
                               selection_gradient::AbstractVector{<:Real};
                               P::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
                               trait_names::Union{Nothing,
                                                  AbstractVector{<:Union{Symbol,
                                                                         AbstractString}}}=nothing,
                               environment::Symbol=:default,
                               drift_replicates::Union{Nothing,
                                                       AbstractVector{<:AbstractMatrix{<:Real}}}=nothing)
    G_mat = _validate_psd_matrix(G, :G)
    k = size(G_mat, 1)
    beta = Float64.(collect(selection_gradient))
    length(beta) == k ||
        throw(DimensionMismatch("selection_gradient length ($(length(beta))) must match size(G, 1) ($k)"))
    all(isfinite, beta) ||
        throw(EffectiveSizeDomainError(:selection_gradient, selection_gradient,
                                       "selection_gradient entries must be finite"))
    P_mat = if P === nothing
        nothing
    else
        pm = _validate_psd_matrix(P, :P)
        size(pm, 1) == k ||
            throw(DimensionMismatch("P size $(size(pm)) must match G size ($k, $k)"))
        pm
    end
    t_names = if trait_names === nothing
        [Symbol("trait_$i") for i in 1:k]
    else
        length(trait_names) == k ||
            throw(DimensionMismatch("trait_names length ($(length(trait_names))) must match trait dimension ($k)"))
        Symbol[Symbol(nm) for nm in trait_names]
    end
    reps = if drift_replicates === nothing
        nothing
    else
        isempty(drift_replicates) &&
            throw(EffectiveSizeDomainError(:drift_replicates, drift_replicates,
                                           "drift_replicates cannot be empty when supplied"))
        out = Vector{Matrix{Float64}}(undef, length(drift_replicates))
        for (r, Gr) in enumerate(drift_replicates)
            gm = _validate_psd_matrix(Gr, :drift_replicates)
            size(gm, 1) == k ||
                throw(DimensionMismatch("drift_replicates[$r] size $(size(gm)) must match G size ($k, $k)"))
            out[r] = gm
        end
        out
    end
    return GeneticCovarianceSpec(G_mat, P_mat, beta, t_names, environment, reps)
end

# ==============================================================================
# 2. Lande Multivariate Response & Hansen-Houle (2008) Evolvability Metrics
# ==============================================================================

"""
    lande_response(G::AbstractMatrix, beta::AbstractVector) -> Vector{Float64}
    lande_response(spec::GeneticCovarianceSpec) -> Vector{Float64}

Compute the multivariate Lande (1979) single-generation evolutionary response to selection
``\\Delta \\bar{\\mathbf{z}} = \\mathbf{G} \\boldsymbol{\\beta}``.
"""
function lande_response(G::AbstractMatrix{<:Real}, beta::AbstractVector{<:Real})
    G_mat = _validate_psd_matrix(G, :G)
    b = Float64.(collect(beta))
    length(b) == size(G_mat, 1) ||
        throw(DimensionMismatch("length(beta) ($(length(b))) must match size(G, 1) ($(size(G_mat, 1)))"))
    return G_mat * b
end

lande_response(spec::GeneticCovarianceSpec) = spec.G * spec.selection_gradient

function _unit_direction(beta::AbstractVector{<:Real})
    b = Float64.(collect(beta))
    nrm = norm(b)
    (isfinite(nrm) && nrm > 0.0) ||
        throw(EffectiveSizeDomainError(:selection_gradient, beta,
                                       "direction vector must have positive finite norm"))
    return b ./ nrm, nrm
end

"""
    evolvability(G::AbstractMatrix, beta::AbstractVector) -> Float64
    evolvability(spec::GeneticCovarianceSpec) -> Float64

Compute Hansen & Houle (2008) unconstrained directional evolvability along
``\\boldsymbol{\\beta}``:

```math
e(\\boldsymbol{\\beta}) = \\frac{\\boldsymbol{\\beta}^\\top \\mathbf{G} \\boldsymbol{\\beta}}
{\\|\\boldsymbol{\\beta}\\|_2^2}.
```

Unlike [`adaptive_variance`](@ref) (``A(E) = \\boldsymbol{\\beta}^\\top \\mathbf{G} \\boldsymbol{\\beta}``),
`evolvability` normalises by ``\\|\\boldsymbol{\\beta}\\|_2^2`` so it measures additive
genetic variance per unit selection gradient.
"""
function evolvability(G::AbstractMatrix{<:Real}, beta::AbstractVector{<:Real})
    G_mat = _validate_psd_matrix(G, :G)
    u, _ = _unit_direction(beta)
    length(u) == size(G_mat, 1) ||
        throw(DimensionMismatch("length(beta) ($(length(u))) must match size(G, 1) ($(size(G_mat, 1)))"))
    return max(0.0, dot(u, G_mat * u))
end

evolvability(spec::GeneticCovarianceSpec) = evolvability(spec.G, spec.selection_gradient)

"""
    conditional_evolvability(G::AbstractMatrix, beta::AbstractVector;
                             tol=1e-12) -> Float64
    conditional_evolvability(spec::GeneticCovarianceSpec; tol=1e-12) -> Float64

Compute Hansen & Houle (2008) conditional evolvability
``c(\\boldsymbol{\\beta}) = (\\tilde{\\boldsymbol{\\beta}}^\\top \\mathbf{G}^{-1} \\tilde{\\boldsymbol{\\beta}})^{-1}``
where ``\\tilde{\\boldsymbol{\\beta}} = \\boldsymbol{\\beta} / \\|\\boldsymbol{\\beta}\\|_2``:
the evolutionary response in the direction of ``\\boldsymbol{\\beta}`` when all traits
orthogonal to ``\\boldsymbol{\\beta}`` are held under stabilising selection.

For singular positive-semidefinite ``\\mathbf{G}``, returns `0.0` if
``\\tilde{\\boldsymbol{\\beta}}`` has a non-zero component in the nullspace of ``\\mathbf{G}``,
and evaluates the exact pseudoinverse formula when ``\\tilde{\\boldsymbol{\\beta}}`` lies
entirely within the range of ``\\mathbf{G}``.
"""
function conditional_evolvability(G::AbstractMatrix{<:Real}, beta::AbstractVector{<:Real};
                                  tol::Real=1e-12)
    G_mat = _validate_psd_matrix(G, :G)
    u, _ = _unit_direction(beta)
    k = size(G_mat, 1)
    length(u) == k ||
        throw(DimensionMismatch("length(beta) ($(length(u))) must match size(G, 1) ($k)"))
    F = eigen(Symmetric(G_mat))
    lam_max = maximum(F.values)
    lam_max <= 0.0 && return 0.0
    cutoff = Float64(tol) * max(1.0, lam_max)
    inv_quad = 0.0
    null_proj_sq = 0.0
    for i in 1:k
        proj = dot(view(F.vectors, :, i), u)
        if F.values[i] > cutoff
            inv_quad += (proj * proj) / F.values[i]
        else
            null_proj_sq += proj * proj
        end
    end
    null_proj_sq > cutoff && return 0.0
    return inv_quad > 0.0 ? 1.0 / inv_quad : 0.0
end

function conditional_evolvability(spec::GeneticCovarianceSpec; tol::Real=1e-12)
    return conditional_evolvability(spec.G, spec.selection_gradient; tol)
end

"""
    autonomy(G::AbstractMatrix, beta::AbstractVector; tol=1e-12) -> Float64
    autonomy(spec::GeneticCovarianceSpec; tol=1e-12) -> Float64

Compute Hansen & Houle (2008) autonomy ``a(\\boldsymbol{\\beta}) = c(\\boldsymbol{\\beta}) / e(\\boldsymbol{\\beta}) \\in [0, 1]``,
the fraction of directional evolvability independent of genetic correlations with
orthogonal traits. Returns `NaN` if `evolvability == 0`.
"""
function autonomy(G::AbstractMatrix{<:Real}, beta::AbstractVector{<:Real}; tol::Real=1e-12)
    e = evolvability(G, beta)
    e <= 0.0 && return NaN
    c = conditional_evolvability(G, beta; tol)
    return clamp(c / e, 0.0, 1.0)
end

function autonomy(spec::GeneticCovarianceSpec; tol::Real=1e-12)
    return autonomy(spec.G, spec.selection_gradient; tol)
end

"""
    integration(G::AbstractMatrix, beta::AbstractVector; tol=1e-12) -> Float64
    integration(spec::GeneticCovarianceSpec; tol=1e-12) -> Float64

Compute Hansen & Houle (2008) genetic integration
``i(\\boldsymbol{\\beta}) = 1 - a(\\boldsymbol{\\beta}) \\in [0, 1]``.
"""
function integration(G::AbstractMatrix{<:Real}, beta::AbstractVector{<:Real};
                     tol::Real=1e-12)
    a = autonomy(G, beta; tol)
    return isnan(a) ? NaN : (1.0 - a)
end

function integration(spec::GeneticCovarianceSpec; tol::Real=1e-12)
    return integration(spec.G, spec.selection_gradient; tol)
end

"""
    respondability(G::AbstractMatrix, beta::AbstractVector) -> Float64
    respondability(spec::GeneticCovarianceSpec) -> Float64

Compute Hansen & Houle (2008) respondability
``r(\\boldsymbol{\\beta}) = \\|\\mathbf{G} \\boldsymbol{\\beta}\\|_2 / \\|\\boldsymbol{\\beta}\\|_2``.
"""
function respondability(G::AbstractMatrix{<:Real}, beta::AbstractVector{<:Real})
    G_mat = _validate_psd_matrix(G, :G)
    u, _ = _unit_direction(beta)
    length(u) == size(G_mat, 1) ||
        throw(DimensionMismatch("length(beta) ($(length(u))) must match size(G, 1) ($(size(G_mat, 1)))"))
    return norm(G_mat * u)
end

function respondability(spec::GeneticCovarianceSpec)
    return respondability(spec.G, spec.selection_gradient)
end

"""
    mean_evolvability(G::AbstractMatrix) -> Float64
    mean_evolvability(spec::GeneticCovarianceSpec) -> Float64

Compute the average evolvability across uniformly distributed selection directions
``\\bar{e} = \\operatorname{tr}(\\mathbf{G}) / k`` (Hansen & Houle 2008).
"""
function mean_evolvability(G::AbstractMatrix{<:Real})
    G_mat = _validate_psd_matrix(G, :G)
    return tr(G_mat) / size(G_mat, 1)
end

mean_evolvability(spec::GeneticCovarianceSpec) = mean_evolvability(spec.G)

"""
    g_matrix_orientation(G::AbstractMatrix, beta::AbstractVector) -> Float64
    g_matrix_orientation(spec::GeneticCovarianceSpec) -> Float64

Compute the absolute cosine alignment ``|\\cos \\theta| = |\\mathbf{g}_{\\max}^\\top \\tilde{\\boldsymbol{\\beta}}| \\in [0, 1]``
between the selection gradient ``\\boldsymbol{\\beta}`` and the leading eigenvector
``\\mathbf{g}_{\\max}`` (genetic line of least resistance) of ``\\mathbf{G}``.
"""
function g_matrix_orientation(G::AbstractMatrix{<:Real}, beta::AbstractVector{<:Real})
    G_mat = _validate_psd_matrix(G, :G)
    u, _ = _unit_direction(beta)
    length(u) == size(G_mat, 1) ||
        throw(DimensionMismatch("length(beta) ($(length(u))) must match size(G, 1) ($(size(G_mat, 1)))"))
    F = eigen(Symmetric(G_mat))
    gmax = F.vectors[:, argmax(F.values)]
    return clamp(abs(dot(gmax, u)), 0.0, 1.0)
end

function g_matrix_orientation(spec::GeneticCovarianceSpec)
    return g_matrix_orientation(spec.G, spec.selection_gradient)
end

# ==============================================================================
# 3. Adaptive Variance A(E), N_{e,AV}, and Proposed Directional N_{e,adapt}(E)
# ==============================================================================

function EcologicalInterfaces.adaptive_variance(spec::GeneticCovarianceSpec)
    return adaptive_variance(spec.G, spec.selection_gradient)
end

function _variance_retention_estimate(v_t::Float64, v_next::Float64,
                                      def::AbstractEffectiveSizeDefinition;
                                      scope::Symbol, timescale::Symbol, source::Symbol,
                                      ploidy::Int, base_note::AbstractString)
    if !(v_t > 0.0 && isfinite(v_t)) || !isfinite(v_next)
        return EffectiveSizeEstimate(NaN, NaN, def; scope, timescale, source, ploidy,
                                     notes=base_note *
                                           "initial adaptive variance is zero or non-finite; retention ratio undefined")
    end
    rho = v_next / v_t
    if v_next == v_t
        return EffectiveSizeEstimate(Inf, 1.0, def; scope, timescale, source, ploidy,
                                     notes=base_note *
                                           "zero drift loss; effective size is infinite")
    elseif v_next > v_t
        return EffectiveSizeEstimate(NaN, rho, def; scope, timescale, source, ploidy,
                                     notes=base_note *
                                           "expected variance increased (retention_rate > 1); positive drift effective size is undefined")
    else
        loss = (v_t - v_next) / v_t
        return EffectiveSizeEstimate(1.0 / (ploidy * loss), rho, def; scope, timescale,
                                     source, ploidy,
                                     notes=isempty(base_note) ? "" : strip(base_note))
    end
end

"""
    additive_variance_ne(G_t::AbstractMatrix, G_next_or_replicates; scope=:local,
                         timescale=:contemporary, source=:estimated,
                         ploidy=2) -> EffectiveSizeEstimate

Compute one-generation total additive genetic variance effective size ``N_{e,AV}`` from
the trace retention ``\\mathbb{E}[\\operatorname{tr}(\\mathbf{G}')] / \\operatorname{tr}(\\mathbf{G}_t)``
given either a single post-drift covariance matrix `G_next` or a vector of neutral drift
replicate matrices `G_replicates`.
"""
function additive_variance_ne(G_t::AbstractMatrix{<:Real}, G_next::AbstractMatrix{<:Real};
                              scope::Symbol=:local, timescale::Symbol=:contemporary,
                              source::Symbol=:estimated, ploidy::Int=2)
    Gt = _validate_psd_matrix(G_t, :G_t)
    Gn = _validate_psd_matrix(G_next, :G_next)
    size(Gt) == size(Gn) ||
        throw(DimensionMismatch("G_t $(size(Gt)) and G_next $(size(Gn)) must match"))
    return effective_size(AdditiveVarianceEffectiveSize(), tr(Gt), tr(Gn); scope,
                          timescale, source, ploidy,
                          notes="total additive genetic variance retention tr(G') / tr(G)")
end

function additive_variance_ne(G_t::AbstractMatrix{<:Real},
                              G_replicates::AbstractVector{<:AbstractMatrix{<:Real}};
                              scope::Symbol=:local, timescale::Symbol=:contemporary,
                              source::Symbol=:estimated, ploidy::Int=2)
    isempty(G_replicates) &&
        throw(EffectiveSizeDomainError(:G_replicates, G_replicates, "must be non-empty"))
    Gt = _validate_psd_matrix(G_t, :G_t)
    va_t = tr(Gt)
    va_next = mean(tr(_validate_psd_matrix(Gr, :G_replicates)) for Gr in G_replicates)
    return effective_size(AdditiveVarianceEffectiveSize(), va_t, va_next; scope, timescale,
                          source, ploidy,
                          notes="expected total additive variance retention across $(length(G_replicates)) drift replicates")
end

function EcologicalInterfaces.effective_size(def::AdditiveVarianceEffectiveSize,
                                             spec::GeneticCovarianceSpec;
                                             scope::Symbol=:local,
                                             timescale::Symbol=:contemporary,
                                             source::Symbol=:estimated, ploidy::Int=2)
    spec.drift_replicates === nothing &&
        throw(EffectiveSizeDomainError(:drift_replicates, nothing,
                                       "GeneticCovarianceSpec requires `drift_replicates` to estimate N_{e,AV}"))
    return additive_variance_ne(spec.G, spec.drift_replicates; scope, timescale, source,
                                ploidy)
end

"""
    directional_adaptive_ne(G_t::AbstractMatrix, G_replicates, beta::AbstractVector;
                            scope=:local, timescale=:contemporary, source=:estimated,
                            ploidy=2) -> EffectiveSizeEstimate

Compute the exploratory proposed directional adaptive-variance effective size
``N_{e,\\mathrm{adapt}}(E) = A(E) / (\\text{ploidy} [A(E) - \\mathbb{E}_{\\mathrm{drift}}(A'(E))])``
along phenotypic selection gradient `beta` across one or more neutral drift replicate
covariance matrices `G_replicates`.

Note: this is an exploratory proposed extension (not an established population-genetics
standard). When ``A(E) = 0`` or expected adaptive variance increases, `value` is `NaN`
while `retention_rate` preserves the signed ratio.
"""
function directional_adaptive_ne(G_t::AbstractMatrix{<:Real},
                                 G_replicates::AbstractVector{<:AbstractMatrix{<:Real}},
                                 beta::AbstractVector{<:Real}; scope::Symbol=:local,
                                 timescale::Symbol=:contemporary, source::Symbol=:estimated,
                                 ploidy::Int=2)
    isempty(G_replicates) &&
        throw(EffectiveSizeDomainError(:G_replicates, G_replicates, "must be non-empty"))
    p = _check_ploidy(ploidy)
    def = DirectionalAdaptiveEffectiveSize(beta)
    Gt = _validate_psd_matrix(G_t, :G_t)
    a_t = adaptive_variance(Gt, def.selection_gradient)
    a_next = mean(adaptive_variance(_validate_psd_matrix(Gr, :G_replicates),
                                    def.selection_gradient) for Gr in G_replicates)
    prefix = "exploratory proposed directional N_{e,adapt}(E) across $(length(G_replicates)) drift replicates: "
    return _variance_retention_estimate(a_t, a_next, def; scope, timescale, source,
                                        ploidy=p, base_note=prefix)
end

function directional_adaptive_ne(G_t::AbstractMatrix{<:Real},
                                 G_next::AbstractMatrix{<:Real},
                                 beta::AbstractVector{<:Real}; kwargs...)
    return directional_adaptive_ne(G_t, [G_next], beta; kwargs...)
end

function EcologicalInterfaces.effective_size(def::DirectionalAdaptiveEffectiveSize,
                                             spec::GeneticCovarianceSpec;
                                             scope::Symbol=:local,
                                             timescale::Symbol=:contemporary,
                                             source::Symbol=:estimated, ploidy::Int=2)
    spec.drift_replicates === nothing &&
        throw(EffectiveSizeDomainError(:drift_replicates, nothing,
                                       "GeneticCovarianceSpec requires `drift_replicates` to estimate directional N_{e,adapt}(E)"))
    return directional_adaptive_ne(spec.G, spec.drift_replicates, def.selection_gradient;
                                   scope, timescale, source, ploidy)
end

"""
    AdaptivePotentialSummary

Joint summary of standing multivariate adaptive potential and (when `drift_replicates` are
supplied) neutral variance-retention effective sizes ``N_{e,AV}`` and the exploratory
proposed directional ``N_{e,\\mathrm{adapt}}(E)`` with nonparametric bootstrap intervals.
"""
struct AdaptivePotentialSummary
    environment::Symbol
    adaptive_variance::Float64
    trace_G::Float64
    evolvability::Float64
    conditional_evolvability::Float64
    autonomy::Float64
    integration::Float64
    respondability::Float64
    gmax_alignment::Float64
    lande_response::Vector{Float64}
    expected_next_adaptive_variance::Float64
    retention_rate::Float64
    retention_ci::Union{Nothing,Tuple{Float64,Float64}}
    ne_adapt::Union{Nothing,EffectiveSizeEstimate{DirectionalAdaptiveEffectiveSize}}
    ne_adapt_ci::Union{Nothing,NeConfidenceInterval}
    ne_av::Union{Nothing,EffectiveSizeEstimate{AdditiveVarianceEffectiveSize}}
    ne_av_ci::Union{Nothing,NeConfidenceInterval}
end

"""
    adaptive_potential_summary(spec::GeneticCovarianceSpec; n_boot=1000, conf=0.95,
                               ploidy=2, scope=:local,
                               rng=Xoshiro(1)) -> AdaptivePotentialSummary

Evaluate standing directional adaptive potential (`adaptive_variance`, `evolvability`,
`conditional_evolvability`, `autonomy`, `integration`, `respondability`, `lande_response`,
`g_matrix_orientation`) for `spec`.

When `spec.drift_replicates` is provided, also computes the one-generation total additive
variance effective size ``N_{e,AV}``, the exploratory proposed directional
``N_{e,\\mathrm{adapt}}(E)``, the signed retention ratio
``\\mathbb{E}_{\\mathrm{drift}}[A'(E)] / A(E)``, and nonparametric bootstrap confidence
intervals across replicates. Reporting ``A(E)``, its signed retention ratio, and bootstrap
uncertainty together avoids over-interpreting derived effective sizes near edge cases.
"""
function adaptive_potential_summary(spec::GeneticCovarianceSpec; n_boot::Integer=1000,
                                    conf::Real=0.95, ploidy::Int=2, scope::Symbol=:local,
                                    rng::AbstractRNG=Xoshiro(1))
    nb = Int(n_boot)
    nb >= 10 || throw(EffectiveSizeDomainError(:n_boot, n_boot, "must be >= 10"))
    c = _check_conf_level(conf)
    p = _check_ploidy(ploidy)

    A_E = adaptive_variance(spec)
    trG = tr(spec.G)
    e_val = evolvability(spec)
    c_val = conditional_evolvability(spec)
    a_val = autonomy(spec)
    i_val = integration(spec)
    r_val = respondability(spec)
    align = g_matrix_orientation(spec)
    resp = lande_response(spec)

    if spec.drift_replicates === nothing
        return AdaptivePotentialSummary(spec.environment, A_E, trG, e_val, c_val, a_val,
                                        i_val, r_val, align, resp, NaN, NaN, nothing,
                                        nothing, nothing, nothing, nothing)
    end

    reps = spec.drift_replicates
    R = length(reps)
    a_reps = Float64[adaptive_variance(Gr, spec.selection_gradient) for Gr in reps]
    tr_reps = Float64[tr(Gr) for Gr in reps]

    def_dir = DirectionalAdaptiveEffectiveSize(spec.selection_gradient)
    ne_adapt = effective_size(def_dir, spec; scope, ploidy=p)
    ne_av = effective_size(AdditiveVarianceEffectiveSize(), spec; scope, ploidy=p)

    # Nonparametric bootstrap over replicate draws
    alpha = 1.0 - c
    boot_ret = Vector{Float64}(undef, nb)
    boot_ret_tr = Vector{Float64}(undef, nb)
    for b in 1:nb
        s_a = 0.0
        s_tr = 0.0
        @inbounds for _ in 1:R
            idx = rand(rng, 1:R)
            s_a += a_reps[idx]
            s_tr += tr_reps[idx]
        end
        boot_ret[b] = A_E > 0.0 ? (s_a / R) / A_E : NaN
        boot_ret_tr[b] = trG > 0.0 ? (s_tr / R) / trG : NaN
    end

    ret_ci = if A_E > 0.0
        (quantile(boot_ret, alpha / 2.0), quantile(boot_ret, 1.0 - alpha / 2.0))
    else
        (NaN, NaN)
    end

    # Invert retention CI monotonically: larger retention -> larger Ne
    ne_adapt_ci = if A_E > 0.0
        rl, rh = ret_ci
        ne_low = rl >= 1.0 ? Inf : (1.0 / (p * (1.0 - rl)))
        ne_high = rh >= 1.0 ? Inf : (1.0 / (p * (1.0 - rh)))
        NeConfidenceInterval(ne_low, ne_high, c, :bootstrap)
    else
        NeConfidenceInterval(NaN, NaN, c, :bootstrap)
    end

    ne_av_ci = if trG > 0.0
        rl = quantile(boot_ret_tr, alpha / 2.0)
        rh = quantile(boot_ret_tr, 1.0 - alpha / 2.0)
        ne_low = rl >= 1.0 ? Inf : (1.0 / (p * (1.0 - rl)))
        ne_high = rh >= 1.0 ? Inf : (1.0 / (p * (1.0 - rh)))
        NeConfidenceInterval(ne_low, ne_high, c, :bootstrap)
    else
        NeConfidenceInterval(NaN, NaN, c, :bootstrap)
    end

    return AdaptivePotentialSummary(spec.environment, A_E, trG, e_val, c_val, a_val, i_val,
                                    r_val, align, resp, mean(a_reps),
                                    ne_adapt.retention_rate, ret_ci, ne_adapt, ne_adapt_ci,
                                    ne_av, ne_av_ci)
end
