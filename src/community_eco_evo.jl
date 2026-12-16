# Multi-species coupled eco-evolutionary shared-pool model and community critical speed
# (non-compositional evolutionary rescue & competitive displacement under moving optima).

# ==============================================================================
# 1. SpeciesEvoSpec, ResourcePoolSpec & CommunityEcoEvoModel
# ==============================================================================

"""
    SpeciesEvoSpec(; name = :species, conversion = 1.5, mortality = 0.2,
                   self_limitation = 0.9, uptake = 0.35, spillover_slope = 0.0,
                   allee_a = 0.0, allee_h = 0.22, omega2 = 0.5, V_E = 0.0,
                   V_M = 0.002, x0 = 0.8, z0 = 0.0, V_A0 = 0.05, F0 = 0.0,
                   lethal_equivalents = 0.0, ne_scale = 200.0,
                   ne_definition = ProportionalEffectiveSize(0.2),
                   selection_variance_fn = ZeroSelectionVariance(),
                   ploidy = 2, dynamic_va = false)

Immutable specification of one evolving consumer species in a
[`CommunityEcoEvoModel`](@ref) coupled to a shared [`ResourcePoolSpec`](@ref).

Per-capita growth rate at shared pool level ``R``, abundance ``x_i``, mean trait ``z_i``,
additive genetic variance ``V_{A,i}``, and inbreeding ``F_i`` is

```math
r_i = g_i R - d_{0,i} - \\frac{(\\theta(t) - z_i)^2}{2 \\omega_i^2}
      - q_i x_i - \\frac{a_i}{h_i + x_i} - B_i F_i,
```

(plus standing variance load ``-(V_{A,i} + V_{E,i})/(2\\omega_i^2)`` when
`include_variance_load = true` on [`CommunityEcoEvoModel`](@ref)), with Lande trait
evolution ``dz_i/dt = G_i \\beta_i`` (``G_i = V_{A,i}``) and trait-linked pool uptake
``c_{i,\\text{eff}}(z_i) = c_i + \\gamma_{\\text{evo},i} \\max(z_i, 0)``.
"""
struct SpeciesEvoSpec{D <: AbstractEffectiveSizeDefinition, S}
    name::Symbol
    conversion::Float64
    mortality::Float64
    self_limitation::Float64
    uptake::Float64
    spillover_slope::Float64
    allee_a::Float64
    allee_h::Float64
    omega2::Float64
    V_E::Float64
    V_M::Float64
    x0::Float64
    z0::Float64
    V_A0::Float64
    F0::Float64
    lethal_equivalents::Float64
    ne_scale::Float64
    ne_definition::D
    selection_variance_fn::S
    ploidy::Int
    dynamic_va::Bool
end

function SpeciesEvoSpec(;
        name::Symbol = :species,
        conversion::Real = 1.5,
        mortality::Real = 0.2,
        self_limitation::Real = 0.9,
        uptake::Real = 0.35,
        spillover_slope::Real = 0.0,
        allee_a::Real = 0.0,
        allee_h::Real = 0.22,
        omega2::Real = 0.5,
        V_E::Real = 0.0,
        V_M::Real = 0.002,
        x0::Real = 0.8,
        z0::Real = 0.0,
        V_A0::Real = 0.05,
        F0::Real = 0.0,
        lethal_equivalents::Real = 0.0,
        ne_scale::Real = 200.0,
        ne_definition::D = ProportionalEffectiveSize(0.2),
        selection_variance_fn::S = ZeroSelectionVariance(),
        ploidy::Integer = 2,
        dynamic_va::Bool = false
    ) where {D <: AbstractEffectiveSizeDefinition, S}
    g = _check_positive(conversion, :conversion)
    d0 = _check_nonnegative(mortality, :mortality)
    q = _check_nonnegative(self_limitation, :self_limitation)
    c = _check_nonnegative(uptake, :uptake)
    gam = _check_nonnegative(spillover_slope, :spillover_slope)
    aa = _check_nonnegative(allee_a, :allee_a)
    ah = _check_positive(allee_h, :allee_h)
    w2 = _check_positive(omega2, :omega2)
    ve = _check_nonnegative(V_E, :V_E)
    vm = _check_nonnegative(V_M, :V_M)
    x_init = _check_nonnegative(x0, :x0)
    z_init = Float64(z0)
    isfinite(z_init) || throw(EffectiveSizeDomainError(:z0, z0, "must be finite"))
    va_init = _check_nonnegative(V_A0, :V_A0)
    f_init = _check_probability(F0, :F0; strict_upper = true)
    B = _check_nonnegative(lethal_equivalents, :lethal_equivalents)
    ns = _check_positive(ne_scale, :ne_scale)
    pl = _check_ploidy(ploidy)
    return SpeciesEvoSpec{D, S}(
        name, g, d0, q, c, gam, aa, ah, w2, ve, vm, x_init, z_init, va_init,
        f_init, B, ns, ne_definition, selection_variance_fn, pl, dynamic_va
    )
end

"""
    ResourcePoolSpec(; inflow = 1.15, habitat_boost = 0.85, habitat_effort = 0.0,
                     decay = 1.0, timescale = 0.5, R0 = 0.85, coupled = true)

Immutable specification of a shared chemostat resource/interaction pool ``R(t)`` obeying

```math
\\frac{dR}{dt} = \\frac{(I_0 + \\beta_H u_H) - \\delta R
  - \\mathbb{I}[\\text{coupled}] \\left(\\sum_{i=1}^{S} c_{i,\\text{eff}}(z_i) x_i\\right) R}{\\tau_R}.
```
"""
struct ResourcePoolSpec
    inflow::Float64
    habitat_boost::Float64
    habitat_effort::Float64
    decay::Float64
    timescale::Float64
    R0::Float64
    coupled::Bool

    function ResourcePoolSpec(;
            inflow::Real = 1.15,
            habitat_boost::Real = 0.85,
            habitat_effort::Real = 0.0,
            decay::Real = 1.0,
            timescale::Real = 0.5,
            R0::Real = 0.85,
            coupled::Bool = true
        )
        I0 = _check_positive(inflow, :inflow)
        bh = _check_nonnegative(habitat_boost, :habitat_boost)
        uh = _check_nonnegative(habitat_effort, :habitat_effort)
        del = _check_positive(decay, :decay)
        tau = _check_positive(timescale, :timescale)
        r0 = _check_nonnegative(R0, :R0)
        return new(I0, bh, uh, del, tau, r0, coupled)
    end
end

"""
    CommunityEcoEvoModel(species::AbstractVector{<:SpeciesEvoSpec},
                         pool::ResourcePoolSpec = ResourcePoolSpec();
                         optimum_speed = 0.03, theta0 = 0.0,
                         optimum_fn = nothing,
                         include_variance_load = false,
                         tspan = (0.0, 80.0))

Multi-species coupled eco-evolutionary moving-optimum model over a shared resource pool
[`ResourcePoolSpec`](@ref). Each species evolves via Lande quantitative-genetic dynamics
``dz_i/dt = G_i \\beta_i`` while competing indirectly through shared-pool drawdown
(and optional trait-linked uptake spillover `spillover_slope`).

Demonstrates **non-compositional evolutionary rescue**: single-species
[`isolated_critical_speed`](@ref) (or [`critical_speed`](@ref)) can overestimate safe
climate velocity when a faster-evolving focal species draws down the shared pool and
collapses a slower-evolving competitor below persistence or across its Allee threshold
([`community_critical_speed`](@ref)).
"""
struct CommunityEcoEvoModel{Sp <: SpeciesEvoSpec, F}
    species::Vector{Sp}
    pool::ResourcePoolSpec
    optimum_speed::Float64
    theta0::Float64
    optimum_fn::F
    include_variance_load::Bool
    tspan::Tuple{Float64, Float64}
end

function CommunityEcoEvoModel(
        species::AbstractVector{Sp},
        pool::ResourcePoolSpec = ResourcePoolSpec();
        optimum_speed::Real = 0.03,
        theta0::Real = 0.0,
        optimum_fn = nothing,
        include_variance_load::Bool = false,
        tspan::Tuple{Real, Real} = (0.0, 80.0)
    ) where {Sp <: SpeciesEvoSpec}
    isempty(species) &&
        throw(EffectiveSizeDomainError(:species, species, "must contain at least 1 species"))
    sp_vec = collect(species)
    nms = Symbol[s.name for s in sp_vec]
    allunique(nms) ||
        throw(EffectiveSizeDomainError(:species, nms, "species names must be distinct"))
    c = Float64(optimum_speed)
    isfinite(c) ||
        throw(EffectiveSizeDomainError(:optimum_speed, optimum_speed, "must be finite"))
    th0 = Float64(theta0)
    isfinite(th0) ||
        throw(EffectiveSizeDomainError(:theta0, theta0, "must be finite"))
    opt = optimum_fn === nothing ? LinearOptimum(th0, c) : optimum_fn
    t0, t1 = Float64(tspan[1]), Float64(tspan[2])
    (isfinite(t0) && isfinite(t1) && t1 > t0) ||
        throw(EffectiveSizeDomainError(:tspan, tspan, "must satisfy t0 < t1 and be finite"))
    return CommunityEcoEvoModel{Sp, typeof(opt)}(
        sp_vec, pool, c, th0, opt, include_variance_load, (t0, t1)
    )
end

function CommunityEcoEvoModel(;
        species::AbstractVector{<:SpeciesEvoSpec},
        pool::ResourcePoolSpec = ResourcePoolSpec(),
        kwargs...
    )
    return CommunityEcoEvoModel(species, pool; kwargs...)
end

function _resolve_community_species_idx(
        model::CommunityEcoEvoModel, species::Union{Integer, Symbol}
    )::Int
    S = length(model.species)
    idx = if species isa Integer
        Int(species)
    else
        k = findfirst(s -> s.name === species, model.species)
        k === nothing && throw(
            EffectiveSizeDomainError(
                :species, species,
                "species :$species not found in $(Symbol[s.name for s in model.species])"
            )
        )
        k
    end
    (1 <= idx <= S) || throw(BoundsError(model.species, idx))
    return idx
end

# ==============================================================================
# 2. Trajectory Container & Deterministic RK4 Integrator
# ==============================================================================

"""
    CommunityEcoEvoTrajectory

Deterministic continuous-time multi-species eco-evolutionary trajectory returned by
[`simulate_community_eco_evo`](@ref). Implements `Tables.jl` row and column access over
time steps (reporting `t`, `theta`, `R`, and per-species `x_<name>`, `z_<name>`,
`lag_<name>`).
"""
struct CommunityEcoEvoTrajectory{M <: CommunityEcoEvoModel}
    t::Vector{Float64}
    species_names::Vector{Symbol}
    x::Matrix{Float64}
    R::Vector{Float64}
    z::Matrix{Float64}
    theta::Vector{Float64}
    lag::Matrix{Float64}
    V_A::Matrix{Float64}
    F::Matrix{Float64}
    N_e::Matrix{Float64}
    final_abundances::Vector{Float64}
    min_abundances::Vector{Float64}
    final_pool::Float64
    model::M
end

function _community_rhs!(
        du::Vector{Float64},
        u::Vector{Float64},
        model::CommunityEcoEvoModel,
        t::Float64
    )
    S = length(model.species)
    R = max(0.0, u[1])
    th = Float64(model.optimum_fn(t))
    uptake_tot = 0.0
    inc_vl = model.include_variance_load

    @inbounds for i in 1:S
        sp = model.species[i]
        xi = max(0.0, u[1 + i])
        zi = u[1 + S + i]
        vai = max(0.0, u[1 + 2S + i])
        Fi = clamp(u[1 + 3S + i], 0.0, 0.999999)

        lag = th - zi
        vp = vai + sp.V_E
        load_lag = (lag * lag) / (2.0 * sp.omega2)
        load_var = inc_vl ? (vp / (2.0 * sp.omega2)) : 0.0
        load_inb = sp.lethal_equivalents * Fi
        allee_term = sp.allee_a > 0.0 ? (sp.allee_a * xi / (sp.allee_h + xi)) : 0.0

        r_inst = sp.conversion * R - sp.mortality - load_lag - load_var - load_inb -
            sp.self_limitation * xi
        du[1 + i] = xi > 0.0 ? (xi * r_inst - allee_term) : 0.0

        if model.pool.coupled
            c_eff = sp.uptake + sp.spillover_slope * max(zi, 0.0)
            uptake_tot += c_eff * xi
        end

        if xi > 1.0e-9
            denom_sel = inc_vl ? (sp.omega2 + vp) : sp.omega2
            beta_i = lag / denom_sel
            du[1 + S + i] = vai * beta_i
            if sp.dynamic_va
                ni = sp.ne_scale * xi
                ne_i = _eval_model_ne(sp.ne_definition, ni, sp.ploidy)
                drift_rate = (isfinite(ne_i) && ne_i > 1.0e-9) ? (1.0 / (sp.ploidy * ne_i)) :
                    (isinf(ne_i) ? 0.0 : 1.0)
                sa = Float64(sp.selection_variance_fn(vai, sp.V_E, sp.omega2, lag))
                dva = sp.V_M - vai * drift_rate + sa
                du[1 + 2S + i] = (vai <= 0.0 && dva < 0.0) ? 0.0 : dva
                du[1 + 3S + i] = (1.0 - Fi) * drift_rate
            else
                du[1 + 2S + i] = 0.0
                du[1 + 3S + i] = 0.0
            end
        else
            du[1 + S + i] = 0.0
            du[1 + 2S + i] = 0.0
            du[1 + 3S + i] = 0.0
        end
    end

    inflow_eff = model.pool.inflow + model.pool.habitat_boost * model.pool.habitat_effort
    du[1] = (inflow_eff - model.pool.decay * R - uptake_tot * R) / model.pool.timescale
    return du
end

function _clamp_community_state!(u::Vector{Float64}, S::Int)
    u[1] = max(0.0, u[1])
    @inbounds for i in 1:S
        u[1 + i] = max(0.0, u[1 + i])
        u[1 + 2S + i] = max(0.0, u[1 + 2S + i])
        u[1 + 3S + i] = clamp(u[1 + 3S + i], 0.0, 1.0)
    end
    return u
end

"""
    simulate_community_eco_evo(model::CommunityEcoEvoModel;
                               dt = 0.05, tspan = model.tspan) -> CommunityEcoEvoTrajectory

Integrate the coupled multi-species shared-pool eco-evolutionary ODEs of `model` via
4th-order Runge–Kutta with step size `dt`, returning abundance, resource pool, mean trait,
lag, additive genetic variance, inbreeding, and effective population size trajectories.
"""
function simulate_community_eco_evo(
        model::CommunityEcoEvoModel;
        dt::Real = 0.05,
        tspan::Tuple{Real, Real} = model.tspan
    )::CommunityEcoEvoTrajectory
    h_req = _check_positive(dt, :dt)
    t0, t1 = Float64(tspan[1]), Float64(tspan[2])
    (isfinite(t0) && isfinite(t1) && t1 > t0) ||
        throw(EffectiveSizeDomainError(:tspan, tspan, "must satisfy t0 < t1 and be finite"))
    n_steps = max(1, ceil(Int, (t1 - t0) / h_req))
    h = (t1 - t0) / n_steps

    S = length(model.species)
    dim = 1 + 4S
    names_v = Symbol[sp.name for sp in model.species]

    ts = Vector{Float64}(undef, n_steps + 1)
    Rs = Vector{Float64}(undef, n_steps + 1)
    ths = Vector{Float64}(undef, n_steps + 1)
    xs = Matrix{Float64}(undef, n_steps + 1, S)
    zs = Matrix{Float64}(undef, n_steps + 1, S)
    lags = Matrix{Float64}(undef, n_steps + 1, S)
    vas = Matrix{Float64}(undef, n_steps + 1, S)
    Fs = Matrix{Float64}(undef, n_steps + 1, S)
    nes = Matrix{Float64}(undef, n_steps + 1, S)

    u = Vector{Float64}(undef, dim)
    u[1] = model.pool.R0
    @inbounds for i in 1:S
        sp = model.species[i]
        u[1 + i] = sp.x0
        u[1 + S + i] = sp.z0
        u[1 + 2S + i] = sp.V_A0
        u[1 + 3S + i] = sp.F0
    end

    k1 = Vector{Float64}(undef, dim)
    k2 = Vector{Float64}(undef, dim)
    k3 = Vector{Float64}(undef, dim)
    k4 = Vector{Float64}(undef, dim)
    tmp = Vector{Float64}(undef, dim)

    for step in 0:n_steps
        t = t0 + step * h
        idx = step + 1
        th = Float64(model.optimum_fn(t))
        ts[idx] = t
        Rs[idx] = u[1]
        ths[idx] = th
        @inbounds for i in 1:S
            sp = model.species[i]
            xi = u[1 + i]
            zi = u[1 + S + i]
            xs[idx, i] = xi
            zs[idx, i] = zi
            lags[idx, i] = th - zi
            vas[idx, i] = u[1 + 2S + i]
            Fs[idx, i] = u[1 + 3S + i]
            nes[idx, i] = _eval_model_ne(sp.ne_definition, sp.ne_scale * xi, sp.ploidy)
        end

        step == n_steps && break

        _community_rhs!(k1, u, model, t)
        @inbounds for j in 1:dim
            tmp[j] = u[j] + 0.5 * h * k1[j]
        end
        _clamp_community_state!(tmp, S)
        _community_rhs!(k2, tmp, model, t + 0.5 * h)

        @inbounds for j in 1:dim
            tmp[j] = u[j] + 0.5 * h * k2[j]
        end
        _clamp_community_state!(tmp, S)
        _community_rhs!(k3, tmp, model, t + 0.5 * h)

        @inbounds for j in 1:dim
            tmp[j] = u[j] + h * k3[j]
        end
        _clamp_community_state!(tmp, S)
        _community_rhs!(k4, tmp, model, t + h)

        @inbounds for j in 1:dim
            u[j] += (h / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j])
        end
        _clamp_community_state!(u, S)
    end

    final_ab = Float64[xs[end, i] for i in 1:S]
    min_ab = Float64[minimum(@view xs[:, i]) for i in 1:S]
    return CommunityEcoEvoTrajectory(
        ts, names_v, xs, Rs, zs, ths, lags, vas, Fs, nes,
        final_ab, min_ab, Rs[end], model
    )
end

# ==============================================================================
# 3. Isolated vs. Community Critical Speed & Resilience Adapter
# ==============================================================================

"""
    isolated_critical_speed(model::CommunityEcoEvoModel,
                            species::Union{Integer, Symbol} = 1) -> Float64

Analytical single-species critical optimum shift speed for `species` in `model` evaluated
at the uncompeted shared-pool level ``R_0 = (I_0 + \\beta_H u_H) / \\delta`` (ignoring
shared-pool drawdown by co-occurring competitors).

Matches [`critical_speed`](@ref) when `model.include_variance_load == true`, and gives
``(V_{A,i} / \\omega_i^2) \\sqrt{\\max(0, 2 r_{\\max,i}^{\\text{iso}} \\omega_i^2)}`` under
pure Lande lag load (`include_variance_load == false`). Comparing this single-species bound
against [`community_critical_speed`](@ref) directly quantifies non-compositional
overestimation caused by competitive pool drawdown.
"""
function isolated_critical_speed(
        model::CommunityEcoEvoModel,
        species::Union{Integer, Symbol} = 1
    )::Float64
    idx = _resolve_community_species_idx(model, species)
    sp = model.species[idx]
    R_iso = (model.pool.inflow + model.pool.habitat_boost * model.pool.habitat_effort) /
        model.pool.decay
    r_base = sp.conversion * R_iso - sp.mortality - sp.lethal_equivalents * sp.F0
    r_iso = if sp.allee_a > 0.0 && sp.self_limitation > 0.0
        # Peak net per-capita growth rate above the Holling-II Allee saddle-node fold
        x_opt = max(0.0, sqrt(sp.allee_a / sp.self_limitation) - sp.allee_h)
        r_base - sp.self_limitation * x_opt - sp.allee_a / (sp.allee_h + x_opt)
    else
        r_base
    end
    va = sp.V_A0
    va <= 0.0 && return 0.0
    if model.include_variance_load
        vp = va + sp.V_E
        disc = 2.0 * r_iso * sp.omega2 - vp
        return disc > 0.0 ? (va / (sp.omega2 + vp)) * sqrt(disc) : 0.0
    end
    disc = 2.0 * r_iso * sp.omega2
    return disc > 0.0 ? (va / sp.omega2) * sqrt(disc) : 0.0
end

function _with_community_speed(model::CommunityEcoEvoModel{Sp, F}, speed::Float64) where {Sp, F}
    opt = LinearOptimum(model.theta0, speed)
    return CommunityEcoEvoModel{Sp, LinearOptimum}(
        model.species, model.pool, speed, model.theta0, opt,
        model.include_variance_load, model.tspan
    )
end

function _community_species_persists(
        model::CommunityEcoEvoModel, idx::Int, speed::Float64,
        thresh::Float64, tspan::Tuple{Float64, Float64}, dt::Float64
    )::Bool
    m_v = _with_community_speed(model, speed)
    tr = simulate_community_eco_evo(m_v; dt, tspan)
    return tr.final_abundances[idx] >= thresh
end

"""
    community_critical_speed(model::CommunityEcoEvoModel,
                             species::Union{Integer, Symbol} = 1;
                             persistence_threshold = 0.05,
                             tspan = model.tspan, dt = 0.05,
                             tol = 1e-4, max_speed = nothing,
                             n_bracket = 25) -> Float64

Compute the **community-conditioned critical optimum shift speed** ``c_{\\text{crit,comm}}``
for `species` inside the coupled shared-pool [`CommunityEcoEvoModel`](@ref), defined as the
largest nonnegative climate velocity `v` such that `species` persists (`x_i(T) >=
persistence_threshold`) across `[0, v]` in the full interacting community.

Unlike single-species [`critical_speed`](@ref) and [`isolated_critical_speed`](@ref),
`community_critical_speed` captures shared-pool resource drawdown, trait-linked uptake
spillover, and Allee tipping induced by faster-evolving competitors—exposing cases where
single-species theory overestimates safe persistence and misses non-compositional collapse.
"""
function community_critical_speed(
        model::CommunityEcoEvoModel,
        species::Union{Integer, Symbol} = 1;
        persistence_threshold::Real = 0.05,
        tspan::Tuple{Real, Real} = model.tspan,
        dt::Real = 0.05,
        tol::Real = 1.0e-4,
        max_speed::Union{Nothing, Real} = nothing,
        n_bracket::Integer = 25
    )::Float64
    idx = _resolve_community_species_idx(model, species)
    thresh = _check_positive(persistence_threshold, :persistence_threshold)
    h = _check_positive(dt, :dt)
    eps_tol = _check_positive(tol, :tol)
    nb = Int(n_bracket)
    nb >= 4 || throw(EffectiveSizeDomainError(:n_bracket, n_bracket, "must be >= 4"))
    t0, t1 = Float64(tspan[1]), Float64(tspan[2])
    (isfinite(t0) && isfinite(t1) && t1 > t0) ||
        throw(EffectiveSizeDomainError(:tspan, tspan, "must satisfy t0 < t1 and be finite"))
    ts = (t0, t1)

    # Check persistence at zero optimum shift speed
    _community_species_persists(model, idx, 0.0, thresh, ts, h) || return 0.0

    c_iso = isolated_critical_speed(model, idx)
    v_cap = max_speed === nothing ? max(4.0 * max(c_iso, 0.25), 2.0) :
        _check_positive(max_speed, :max_speed)

    # Scan a dense grid up to max(1.5 * c_iso, 0.25) first to catch non-monotonic
    # intermediate asymmetric-displacement collapse windows before expanding upward.
    v_scan_hi = min(v_cap, max(1.5 * c_iso, 0.25))
    lo = 0.0
    hi = -1.0
    for k in 1:nb
        vk = v_scan_hi * (k / nb)
        if _community_species_persists(model, idx, vk, thresh, ts, h)
            lo = vk
        else
            hi = vk
            break
        end
    end

    # If still persisting at v_scan_hi, expand geometrically up to v_cap
    if hi < 0.0
        v_cur = v_scan_hi
        while v_cur < v_cap
            v_next = min(v_cap, 2.0 * v_cur)
            if _community_species_persists(model, idx, v_next, thresh, ts, h)
                lo = v_next
                v_cur = v_next
            else
                hi = v_next
                break
            end
        end
        hi < 0.0 && return v_cap
    end

    # Bisect exact collapse boundary in [lo, hi]
    for _ in 1:60
        (hi - lo) <= eps_tol && break
        mid = 0.5 * (lo + hi)
        if _community_species_persists(model, idx, mid, thresh, ts, h)
            lo = mid
        else
            hi = mid
        end
    end
    return 0.5 * (lo + hi)
end

function EcologicalInterfaces.evaluate_resilience(
        def::CriticalSpeedResilience,
        model::CommunityEcoEvoModel;
        species::Union{Integer, Symbol} = 1,
        persistence_threshold::Real = 0.05,
        dt::Real = 0.05,
        tol::Real = 1.0e-4
    )
    idx = _resolve_community_species_idx(model, species)
    c_iso = isolated_critical_speed(model, idx)
    c_comm = community_critical_speed(model, idx; persistence_threshold, dt, tol)
    speed = abs(model.optimum_speed)
    ratio = c_comm > 1.0e-12 ? (c_iso / c_comm) : (c_iso > 0.0 ? Inf : 1.0)
    return ResilienceEstimate(
        c_comm, def, :community_critical_speed;
        metadata = (;
            species = model.species[idx].name,
            species_idx = idx,
            community_critical_speed = c_comm,
            isolated_critical_speed = c_iso,
            overestimation_ratio = ratio,
            non_compositional_collapse = c_comm < c_iso - 1.0e-4,
            optimum_speed = model.optimum_speed,
            speed_margin = c_comm - speed,
            sustainable = speed < c_comm,
        )
    )
end

# ==============================================================================
# 4. Tables.jl & Base.show Support
# ==============================================================================

Tables.istable(::Type{<:CommunityEcoEvoTrajectory}) = true
Tables.columnaccess(::Type{<:CommunityEcoEvoTrajectory}) = true
Tables.rowaccess(::Type{<:CommunityEcoEvoTrajectory}) = false

function Tables.columns(tr::CommunityEcoEvoTrajectory)
    S = length(tr.species_names)
    col_names = Symbol[:t, :theta, :R]
    col_vals = Vector{Vector{Float64}}([copy(tr.t), copy(tr.theta), copy(tr.R)])
    for i in 1:S
        nm = tr.species_names[i]
        push!(col_names, Symbol(:x_, nm))
        push!(col_vals, copy(@view tr.x[:, i]))
        push!(col_names, Symbol(:z_, nm))
        push!(col_vals, copy(@view tr.z[:, i]))
        push!(col_names, Symbol(:lag_, nm))
        push!(col_vals, copy(@view tr.lag[:, i]))
    end
    return NamedTuple{Tuple(col_names)}(Tuple(col_vals))
end

function Base.show(io::IO, ::MIME"text/plain", m::CommunityEcoEvoModel)
    nms = join((string(s.name) for s in m.species), ", ")
    return print(
        io, "CommunityEcoEvoModel(", length(m.species), " species [", nms,
        "], v=", round(m.optimum_speed; sigdigits = 4),
        ", R_inflow=", round(m.pool.inflow + m.pool.habitat_boost * m.pool.habitat_effort; sigdigits = 4),
        ", coupled=", m.pool.coupled, ")"
    )
end

function Base.show(io::IO, ::MIME"text/plain", tr::CommunityEcoEvoTrajectory)
    println(
        io, "CommunityEcoEvoTrajectory(", length(tr.t), " steps, t=[",
        tr.t[1], ", ", tr.t[end], "], R_final=", round(tr.final_pool; sigdigits = 4), ")"
    )
    for (i, nm) in enumerate(tr.species_names)
        print(
            io, "  ", nm, ": x_final=", round(tr.final_abundances[i]; sigdigits = 4),
            " (min=", round(tr.min_abundances[i]; sigdigits = 4),
            ", lag_final=", round(tr.lag[end, i]; sigdigits = 4), ")"
        )
        i < length(tr.species_names) && println(io)
    end
    return nothing
end
