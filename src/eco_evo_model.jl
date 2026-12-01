# Coupled eco-evolutionary moving-optimum model and pluggable resilience evaluation
# (Section 5.1 of effective_population_size_and_resilience.md; Burger & Lynch 1995;
# Gomulkiewicz & Holt 1995).

# ==============================================================================
# 1. Optimum trajectory and selection-variance closures (type-stable functors)
# ==============================================================================

"""
    LinearOptimum(theta0=0.0, speed=0.1)

Linearly moving phenotypic optimum ``\\theta(t) = \\theta_0 + c t``.
"""
struct LinearOptimum
    theta0::Float64
    speed::Float64
    LinearOptimum(theta0::Real=0.0, speed::Real=0.1) = new(Float64(theta0), Float64(speed))
end

(opt::LinearOptimum)(t::Real) = opt.theta0 + opt.speed * Float64(t)

"""
    ZeroSelectionVariance()

Placeholder selection-variance closure ``\\mathcal{S}_A(t) = 0`` (pure mutation–drift
balance on ``V_A``).
"""
struct ZeroSelectionVariance end

(::ZeroSelectionVariance)(::Float64, ::Float64, ::Float64, ::Float64) = 0.0

"""
    BulmerSelectionVariance(; strength=1.0)

Phenomenological stabilising-selection additive-variance erosion closure
``\\mathcal{S}_A(t) = -\\text{strength} \\cdot V_A^2 / (2 (\\omega^2 + V_A + V_E))``.
"""
struct BulmerSelectionVariance
    strength::Float64
    function BulmerSelectionVariance(; strength::Real=1.0)
        return new(_check_nonnegative(strength, :strength))
    end
end

function (bs::BulmerSelectionVariance)(V_A::Float64, V_E::Float64, omega2::Float64,
                                       ::Float64)
    return -bs.strength * (V_A * V_A) / (2.0 * (omega2 + V_A + V_E))
end

# ==============================================================================
# 2. EcoEvoMovingOptimumModel
# ==============================================================================

"""
    EcoEvoMovingOptimumModel(; r_max=0.35, omega2=4.0, V_E=0.5, V_M=0.005,
                             carrying_capacity=Inf, optimum_speed=0.1, theta0=0.0,
                             optimum_fn=nothing, N0=200.0, z0=0.0, V_A0=0.5,
                             ne_definition=ProportionalEffectiveSize(0.2),
                             selection_variance_fn=ZeroSelectionVariance(),
                             lethal_equivalents=0.0, env_sd=0.0, ploidy=2,
                             tspan=(0.0, 100.0), action_cost=0.0)

Coupled eco-evolutionary moving-optimum model integrating census abundance ``N(t)``,
mean phenotype ``\\bar{z}(t)``, additive genetic variance ``V_A(t)``, inbreeding ``F(t)``,
and a pluggable `EcologicalInterfaces.AbstractEffectiveSizeDefinition` closure ``N_e(t)``:

```math
\\frac{dN}{dt} = N \\left[ r_{\\max}\\!\\left(1 - \\frac{N}{K}\\right)
  - \\frac{(\\bar{z} - \\theta(t))^2 + V_A + V_E}{2 \\omega^2} - B F \\right],
```
```math
\\frac{d\\bar{z}}{dt} = \\frac{V_A}{\\omega^2}(\\theta(t) - \\bar{z}),
\\qquad
\\frac{dV_A}{dt} = V_M - \\frac{V_A}{\\text{ploidy} \\cdot N_e(t)} + \\mathcal{S}_A(t),
\\qquad
\\frac{dF}{dt} = \\frac{1 - F}{\\text{ploidy} \\cdot N_e(t)}.
```

Setting `carrying_capacity = Inf` (default) recovers the density-independent Malthusian
benchmark of Section 5.1; finite `carrying_capacity` adds logistic (ODE) or Beverton–Holt
(stochastic finite-`N`) demographic regulation.
"""
struct EcoEvoMovingOptimumModel{D<:AbstractEffectiveSizeDefinition,F,S}
    r_max::Float64
    omega2::Float64
    V_E::Float64
    V_M::Float64
    carrying_capacity::Float64
    optimum_speed::Float64
    theta0::Float64
    optimum_fn::F
    N0::Float64
    z0::Float64
    V_A0::Float64
    F0::Float64
    ne_definition::D
    selection_variance_fn::S
    lethal_equivalents::Float64
    env_sd::Float64
    ploidy::Int
    tspan::Tuple{Float64,Float64}
    action_cost::Float64
end

function EcoEvoMovingOptimumModel(; r_max::Real=0.35, omega2::Real=4.0, V_E::Real=0.5,
                                  V_M::Real=0.005, carrying_capacity::Real=Inf,
                                  optimum_speed::Real=0.1, theta0::Real=0.0,
                                  optimum_fn=nothing, N0::Real=200.0, z0::Real=0.0,
                                  V_A0::Real=0.5, F0::Real=0.0,
                                  ne_definition::D=ProportionalEffectiveSize(0.2),
                                  selection_variance_fn::S=ZeroSelectionVariance(),
                                  lethal_equivalents::Real=0.0, env_sd::Real=0.0,
                                  ploidy::Integer=2,
                                  tspan::Tuple{Real,Real}=(0.0, 100.0),
                                  action_cost::Real=0.0) where {D<:AbstractEffectiveSizeDefinition,
                                                                S}
    rm = Float64(r_max)
    isfinite(rm) || throw(EffectiveSizeDomainError(:r_max, r_max, "must be finite"))
    w2 = _check_positive(omega2, :omega2)
    ve = _check_nonnegative(V_E, :V_E)
    vm = _check_nonnegative(V_M, :V_M)
    K = Float64(carrying_capacity)
    (K > 0.0 && !isnan(K)) ||
        throw(EffectiveSizeDomainError(:carrying_capacity, carrying_capacity,
                                       "must be positive (or Inf)"))
    c = Float64(optimum_speed)
    isfinite(c) ||
        throw(EffectiveSizeDomainError(:optimum_speed, optimum_speed, "must be finite"))
    th0 = Float64(theta0)
    isfinite(th0) || throw(EffectiveSizeDomainError(:theta0, theta0, "must be finite"))
    opt = optimum_fn === nothing ? LinearOptimum(th0, c) : optimum_fn
    n0 = _check_nonnegative(N0, :N0)
    zb0 = Float64(z0)
    isfinite(zb0) || throw(EffectiveSizeDomainError(:z0, z0, "must be finite"))
    va0 = _check_nonnegative(V_A0, :V_A0)
    f0 = _check_probability(F0, :F0; strict_upper=true)
    B = _check_nonnegative(lethal_equivalents, :lethal_equivalents)
    esd = _check_nonnegative(env_sd, :env_sd)
    p = _check_ploidy(ploidy)
    t0, t1 = Float64(tspan[1]), Float64(tspan[2])
    (isfinite(t0) && isfinite(t1) && t1 > t0) ||
        throw(EffectiveSizeDomainError(:tspan, tspan, "must satisfy t0 < t1 and be finite"))
    ac = _check_nonnegative(action_cost, :action_cost)
    return EcoEvoMovingOptimumModel{D,typeof(opt),S}(rm, w2, ve, vm, K, c, th0, opt, n0,
                                                     zb0, va0, f0, ne_definition,
                                                     selection_variance_fn, B, esd, p,
                                                     (t0, t1), ac)
end

function _eval_model_ne(def::ProportionalEffectiveSize, N::Float64, ploidy::Int)
    est = effective_size(def, max(0.0, N); ploidy)
    return est.value
end

function _eval_model_ne(def::TemporalHarmonicEffectiveSize, N::Float64, ploidy::Int)
    return _eval_model_ne(def.inner, N, ploidy)
end

function _eval_model_ne(def::AbstractEffectiveSizeDefinition, N::Float64, ploidy::Int)
    if applicable(effective_size, def, N)
        est = effective_size(def, max(0.0, N); ploidy)
        return est isa EffectiveSizeEstimate ? est.value : Float64(est)
    end
    return max(0.0, N)
end

# ==============================================================================
# 3. Analytical Steady-State Benchmarks
# ==============================================================================

"""
    steady_state_lag(model::EcoEvoMovingOptimumModel; V_A=model.V_A0) -> Float64

Deterministic steady-state phenotypic lag ``L^* = c \\omega^2 / V_A`` for a linearly moving
optimum ``\\theta(t) = \\theta_0 + c t`` with constant additive genetic variance `V_A`.
"""
function steady_state_lag(model::EcoEvoMovingOptimumModel; V_A::Real=model.V_A0)
    va = _check_nonnegative(V_A, :V_A)
    model.optimum_speed == 0.0 && return 0.0
    va == 0.0 && return sign(model.optimum_speed) * Inf
    return model.optimum_speed * model.omega2 / va
end

"""
    long_term_growth_rate(model::EcoEvoMovingOptimumModel; V_A=model.V_A0) -> Float64

Approximate steady-state exponential growth rate under a linearly moving optimum:

```math
r^* = r_{\\max} - \\frac{V_A + V_E}{2 \\omega^2} - \\frac{c^2 \\omega^2}{2 V_A^2}.
```
"""
function long_term_growth_rate(model::EcoEvoMovingOptimumModel; V_A::Real=model.V_A0)
    va = _check_nonnegative(V_A, :V_A)
    vp = va + model.V_E
    load = vp / (2.0 * model.omega2)
    model.optimum_speed == 0.0 && return model.r_max - load
    va == 0.0 && return -Inf
    lag_cost = (model.optimum_speed^2 * model.omega2) / (2.0 * va * va)
    return model.r_max - load - lag_cost
end

"""
    critical_speed(model::EcoEvoMovingOptimumModel; V_A=model.V_A0) -> Float64

Deterministic critical speed of environmental optimum shift for `model`:

```math
|c_{\\text{crit}}| = \\frac{V_A}{\\omega^2} \\sqrt{\\max(0, 2 r_{\\max} \\omega^2 - V_P)},
```

with ``V_P = V_A + V_E``.
"""
function critical_speed(model::EcoEvoMovingOptimumModel; V_A::Real=model.V_A0)
    va = _check_nonnegative(V_A, :V_A)
    vp = va + model.V_E
    disc = 2.0 * model.r_max * model.omega2 - vp
    return disc > 0.0 ? (va / model.omega2) * sqrt(disc) : 0.0
end

# ==============================================================================
# 4. Deterministic Continuous-Time RK4 Integrator
# ==============================================================================

"""
    EcoEvoTrajectory

Deterministic continuous-time trajectory returned by [`simulate_eco_evo`](@ref).
"""
struct EcoEvoTrajectory{M<:EcoEvoMovingOptimumModel}
    t::Vector{Float64}
    N::Vector{Float64}
    z_bar::Vector{Float64}
    theta::Vector{Float64}
    lag::Vector{Float64}
    V_A::Vector{Float64}
    V_P::Vector{Float64}
    F::Vector{Float64}
    N_e::Vector{Float64}
    growth_rate::Vector{Float64}
    min_abundance::Float64
    final_abundance::Float64
    recovery_debt::Float64
    time_to_recovery::Float64
    model::M
end

function _eco_evo_rhs(model::EcoEvoMovingOptimumModel, t::Float64, N::Float64, z::Float64,
                      va::Float64, F::Float64)
    Nc = max(0.0, N)
    vac = max(0.0, va)
    Fc = clamp(F, 0.0, 1.0)
    th = Float64(model.optimum_fn(t))
    lag = th - z
    vp = vac + model.V_E
    dd = isinf(model.carrying_capacity) ? 1.0 : (1.0 - Nc / model.carrying_capacity)
    r_inst = model.r_max * dd - (lag * lag + vp) / (2.0 * model.omega2) -
             model.lethal_equivalents * Fc
    dN = Nc > 0.0 ? Nc * r_inst : 0.0
    dz = (vac / model.omega2) * lag
    ne = _eval_model_ne(model.ne_definition, Nc, model.ploidy)
    drift_rate = (isfinite(ne) && ne > 1e-9) ? (1.0 / (model.ploidy * ne)) :
                 (isinf(ne) ? 0.0 : 1.0)
    sa = Float64(model.selection_variance_fn(vac, model.V_E, model.omega2, lag))
    dva = model.V_M - vac * drift_rate + sa
    if vac <= 0.0 && dva < 0.0
        dva = 0.0
    end
    dF = (1.0 - Fc) * drift_rate
    return dN, dz, dva, dF, r_inst, ne, th
end

function _trapezoidal_debt(t::Vector{Float64}, y::Vector{Float64}, ref::Float64)
    debt = 0.0
    @inbounds for i in 1:(length(t) - 1)
        d0 = max(0.0, ref - y[i])
        d1 = max(0.0, ref - y[i + 1])
        debt += 0.5 * (d0 + d1) * (t[i + 1] - t[i])
    end
    return debt
end

function _compute_recovery_time(t::AbstractVector{<:Real}, y::AbstractVector{<:Real},
                                dip_threshold::Float64, rec_threshold::Float64)
    dipped = false
    for i in eachindex(t)
        if !dipped && y[i] < dip_threshold
            dipped = true
        elseif dipped && y[i] >= rec_threshold
            return Float64(t[i] - t[1])
        end
    end
    return dipped ? Inf : 0.0
end

"""
    simulate_eco_evo(model::EcoEvoMovingOptimumModel; dt=0.1, tspan=model.tspan,
                     baseline=model.N0, dip_fraction=0.95,
                     recovery_threshold=model.N0) -> EcoEvoTrajectory

Integrate the coupled eco-evolutionary moving-optimum ODEs of `model` via 4th-order
Runge–Kutta with step size `dt`, returning abundance, phenotype, lag, additive genetic
variance, inbreeding, effective population size, and recovery-debt trajectories.
"""
function simulate_eco_evo(model::EcoEvoMovingOptimumModel; dt::Real=0.1,
                          tspan::Tuple{Real,Real}=model.tspan, baseline::Real=model.N0,
                          dip_fraction::Real=0.95, recovery_threshold::Real=model.N0)
    h_req = _check_positive(dt, :dt)
    t0, t1 = Float64(tspan[1]), Float64(tspan[2])
    t1 > t0 || throw(EffectiveSizeDomainError(:tspan, tspan, "must satisfy t0 < t1"))
    n_steps = max(1, ceil(Int, (t1 - t0) / h_req))
    h = (t1 - t0) / n_steps

    ts = Vector{Float64}(undef, n_steps + 1)
    Ns = Vector{Float64}(undef, n_steps + 1)
    zs = Vector{Float64}(undef, n_steps + 1)
    ths = Vector{Float64}(undef, n_steps + 1)
    lags = Vector{Float64}(undef, n_steps + 1)
    vas = Vector{Float64}(undef, n_steps + 1)
    vps = Vector{Float64}(undef, n_steps + 1)
    Fs = Vector{Float64}(undef, n_steps + 1)
    nes = Vector{Float64}(undef, n_steps + 1)
    grs = Vector{Float64}(undef, n_steps + 1)

    N = model.N0
    z = model.z0
    va = model.V_A0
    F = model.F0

    for step in 0:n_steps
        t = t0 + step * h
        _, _, _, _, r_inst, ne, th = _eco_evo_rhs(model, t, N, z, va, F)
        idx = step + 1
        ts[idx] = t
        Ns[idx] = N
        zs[idx] = z
        ths[idx] = th
        lags[idx] = th - z
        vas[idx] = va
        vps[idx] = va + model.V_E
        Fs[idx] = F
        nes[idx] = ne
        grs[idx] = r_inst

        step == n_steps && break

        k1N, k1z, k1v, k1F, _, _, _ = _eco_evo_rhs(model, t, N, z, va, F)
        k2N, k2z, k2v, k2F, _, _, _ = _eco_evo_rhs(model, t + 0.5 * h,
                                                   max(0.0, N + 0.5 * h * k1N),
                                                   z + 0.5 * h * k1z,
                                                   max(0.0, va + 0.5 * h * k1v),
                                                   clamp(F + 0.5 * h * k1F, 0.0, 1.0))
        k3N, k3z, k3v, k3F, _, _, _ = _eco_evo_rhs(model, t + 0.5 * h,
                                                   max(0.0, N + 0.5 * h * k2N),
                                                   z + 0.5 * h * k2z,
                                                   max(0.0, va + 0.5 * h * k2v),
                                                   clamp(F + 0.5 * h * k2F, 0.0, 1.0))
        k4N, k4z, k4v, k4F, _, _, _ = _eco_evo_rhs(model, t + h, max(0.0, N + h * k3N),
                                                   z + h * k3z, max(0.0, va + h * k3v),
                                                   clamp(F + h * k3F, 0.0, 1.0))

        N = max(0.0, N + (h / 6.0) * (k1N + 2.0 * k2N + 2.0 * k3N + k4N))
        z = z + (h / 6.0) * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)
        va = max(0.0, va + (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v))
        F = clamp(F + (h / 6.0) * (k1F + 2.0 * k2F + 2.0 * k3F + k4F), 0.0, 1.0)
    end

    debt = _trapezoidal_debt(ts, Ns, Float64(baseline))
    t_rec = _compute_recovery_time(ts, Ns,
                                   Float64(dip_fraction) * Float64(recovery_threshold),
                                   Float64(recovery_threshold))
    return EcoEvoTrajectory(ts, Ns, zs, ths, lags, vas, vps, Fs, nes, grs, minimum(Ns),
                            Ns[end], debt, t_rec, model)
end

# ==============================================================================
# 5. Finite-N Stochastic Birth-Death / Wright-Fisher Simulator & Counterfactual
# ==============================================================================

"""
    StochasticRescueResult

Result of [`simulate_stochastic_rescue`](@ref), comparing finite-population stochastic
eco-evolutionary replicates against a matched Common Random Numbers non-evolving
counterfactual (`V_A = 0` for selection response, matched initial genetic load).

# Key Fields
- `persistence_prob`: fraction of evolving replicates remaining strictly above
  `extinction_threshold` through `horizon`.
- `counterfactual_persistence_prob`: matched non-evolving persistence probability.
- `evolutionary_rescue_prob`: fraction of paired replicates that persisted when evolving
  but went quasi-extinct in the matched non-evolving counterfactual.
- `net_rescue_benefit`: `persistence_prob - counterfactual_persistence_prob`.
- `mean_min_abundance`, `counterfactual_mean_min_abundance`: mean minimum abundance reached.
- `mean_time_to_recovery`: mean recovery time among dipped replicates that recovered
  (`NaN` if no replicate dipped and recovered).
- `mean_recovery_debt`, `counterfactual_recovery_debt`: cumulative demographic loss
  relative to `baseline`.
"""
struct StochasticRescueResult{M<:EcoEvoMovingOptimumModel}
    times::Vector{Int}
    persistence_prob::Float64
    counterfactual_persistence_prob::Float64
    evolutionary_rescue_prob::Float64
    net_rescue_benefit::Float64
    mean_abundance::Vector{Float64}
    counterfactual_mean_abundance::Vector{Float64}
    mean_lag::Vector{Float64}
    mean_V_A::Vector{Float64}
    mean_N_e::Vector{Float64}
    mean_F::Vector{Float64}
    mean_min_abundance::Float64
    counterfactual_mean_min_abundance::Float64
    mean_time_to_recovery::Float64
    mean_recovery_debt::Float64
    counterfactual_recovery_debt::Float64
    n_reps::Int
    horizon::Int
    extinction_threshold::Float64
    model::M
end

@inline function _safe_poisson_draw(rng::AbstractRNG, lam::Float64)
    lam <= 0.0 && return 0
    if lam > 1.0e8
        return max(0, round(Int, lam + sqrt(lam) * randn(rng)))
    end
    return rand(rng, Poisson(lam))
end

function _run_stochastic_eco_evo_pass(model::EcoEvoMovingOptimumModel, H::Int, R::Int,
                                      ext_thresh::Float64, ref_N::Float64,
                                      dip_thresh::Float64, rec_thresh::Float64,
                                      base_seed::UInt64, evolving::Bool,
                                      variance_drift::Bool)
    persisted = falses(R)
    N_sum = zeros(Float64, H + 1)
    lag_sum = zeros(Float64, H + 1)
    va_sum = zeros(Float64, H + 1)
    ne_sum = zeros(Float64, H + 1)
    F_sum = zeros(Float64, H + 1)
    surv_cnt = zeros(Int, H + 1)
    min_ab_sum = 0.0
    debt_sum = 0.0
    rec_times = Float64[]

    n0_int = max(0, round(Int, model.N0))
    K = model.carrying_capacity
    w2 = model.omega2
    ve = model.V_E
    vp_fixed = model.V_A0 + ve
    p = model.ploidy
    t0 = model.tspan[1]

    @inbounds for rep in 1:R
        env_rng = Xoshiro(hash((base_seed, rep, UInt64(0x9e3779b97f4a7c15))))
        demo_rng = Xoshiro(hash((base_seed, rep, UInt64(0xbf58476d1ce4e5b9))))
        gen_rng = Xoshiro(hash((base_seed, rep, UInt64(0x94d049bb133111eb))))

        N = Float64(n0_int)
        z = model.z0
        va = evolving ? model.V_A0 : 0.0
        F = model.F0
        th0 = Float64(model.optimum_fn(t0))

        ever_extinct = N <= ext_thresh
        min_ab = N
        dipped = N < dip_thresh
        recovered_t = -1.0
        prev_def = max(0.0, ref_N - N)
        rep_debt = 0.0

        N_sum[1] += N
        if N > 0.0
            ne0 = _eval_model_ne(model.ne_definition, N, p)
            lag_sum[1] += abs(th0 - z)
            va_sum[1] += va
            ne_sum[1] += isfinite(ne0) ? ne0 : N
            F_sum[1] += F
            surv_cnt[1] += 1
        end

        for step in 1:H
            eps_env = randn(env_rng)
            z_drift_std = randn(gen_rng)
            th = Float64(model.optimum_fn(t0 + Float64(step)))

            if N <= 0.0
                curr_def = ref_N
                rep_debt += 0.5 * (prev_def + curr_def)
                prev_def = curr_def
                continue
            end

            lag = th - z
            vp = evolving ? (va + ve) : vp_fixed
            r_eff = model.r_max - (lag * lag + vp) / (2.0 * w2) -
                    model.lethal_equivalents * F + model.env_sd * eps_env
            lam = exp(clamp(r_eff, -40.0, 10.0))

            # Beverton-Holt finite-carrying-capacity demographic regulation
            exp_next = if isinf(K) || lam <= 1.0
                N * lam
            else
                (lam * N) / (1.0 + (lam - 1.0) * (N / K))
            end

            N_next = Float64(_safe_poisson_draw(demo_rng, exp_next))
            N_sum[step + 1] += N_next
            if N_next < min_ab
                min_ab = N_next
            end
            if N_next <= ext_thresh
                ever_extinct = true
            end
            if !dipped && N_next < dip_thresh
                dipped = true
            elseif dipped && recovered_t < 0.0 && N_next >= rec_thresh
                recovered_t = Float64(step)
            end
            curr_def = max(0.0, ref_N - N_next)
            rep_debt += 0.5 * (prev_def + curr_def)
            prev_def = curr_def

            if N_next > 0.0
                ne_t = max(1.0, _eval_model_ne(model.ne_definition, N_next, p))
                if evolving
                    # Quantitative-genetic response + finite-Ne Wright-Fisher mean drift
                    if va > 0.0
                        z += (va / (w2 + vp)) * lag
                        if isfinite(ne_t)
                            z += sqrt(va / ne_t) * z_drift_std
                        end
                    end
                    drift_ret = isfinite(ne_t) ? max(0.0, 1.0 - 1.0 / (p * ne_t)) : 1.0
                    sa = Float64(model.selection_variance_fn(va, ve, w2, lag))
                    va_exp = max(0.0, va * drift_ret + model.V_M + sa)
                    if variance_drift && va_exp > 0.0 && isfinite(ne_t)
                        # Wright-Fisher chi-squared variance fluctuation with exact mean va_exp
                        shape = max(2.0, 0.5 * p * ne_t)
                        va = rand(gen_rng, Gamma(shape, va_exp / shape))
                    else
                        va = va_exp
                    end
                end
                if isfinite(ne_t)
                    F = clamp(F + (1.0 - F) / (p * ne_t), 0.0, 1.0)
                end

                lag_sum[step + 1] += abs(th - z)
                va_sum[step + 1] += va
                ne_sum[step + 1] += isfinite(ne_t) ? ne_t : N_next
                F_sum[step + 1] += F
                surv_cnt[step + 1] += 1
            end
            N = N_next
        end

        persisted[rep] = !ever_extinct
        min_ab_sum += min_ab
        debt_sum += rep_debt
        if recovered_t >= 0.0
            push!(rec_times, recovered_t)
        end
    end

    mean_ab = N_sum ./ R
    mean_lag = Vector{Float64}(undef, H + 1)
    mean_va = Vector{Float64}(undef, H + 1)
    mean_ne = Vector{Float64}(undef, H + 1)
    mean_F = Vector{Float64}(undef, H + 1)
    @inbounds for i in 1:(H + 1)
        c = surv_cnt[i]
        if c > 0
            mean_lag[i] = lag_sum[i] / c
            mean_va[i] = va_sum[i] / c
            mean_ne[i] = ne_sum[i] / c
            mean_F[i] = F_sum[i] / c
        else
            mean_lag[i] = NaN
            mean_va[i] = NaN
            mean_ne[i] = NaN
            mean_F[i] = NaN
        end
    end

    mean_t_rec = isempty(rec_times) ? NaN : mean(rec_times)
    return (; persisted, mean_ab, mean_lag, mean_va, mean_ne, mean_F,
            mean_min_ab=min_ab_sum / R, mean_debt=debt_sum / R, mean_t_rec)
end

"""
    simulate_stochastic_rescue(model::EcoEvoMovingOptimumModel; n_reps=200,
                               horizon=nothing, extinction_threshold=1.0,
                               baseline=model.N0, dip_fraction=0.8,
                               recovery_threshold=nothing, variance_drift=true,
                               rng=Xoshiro(1)) -> StochasticRescueResult

Run `n_reps` finite-population stochastic birth–death / Wright–Fisher replicates of `model`
paired via Common Random Numbers with a matched non-evolving counterfactual (`V_A = 0` for
evolutionary response, identical baseline variance load `V_P0 = V_A0 + V_E`).

Reports persistence probability, counterfactual persistence probability, attributable
evolutionary rescue probability (replicates rescued from counterfactual extinction),
minimum abundance, time to recovery, and cumulative demographic loss (recovery debt).
"""
function simulate_stochastic_rescue(model::EcoEvoMovingOptimumModel; n_reps::Integer=200,
                                    horizon::Union{Nothing,Integer}=nothing,
                                    extinction_threshold::Real=1.0,
                                    baseline::Real=model.N0, dip_fraction::Real=0.8,
                                    recovery_threshold::Union{Nothing,Real}=nothing,
                                    variance_drift::Bool=true, rng::AbstractRNG=Xoshiro(1))
    R = Int(n_reps)
    R >= 1 || throw(EffectiveSizeDomainError(:n_reps, n_reps, "must be >= 1"))
    H = horizon === nothing ? max(1, round(Int, model.tspan[2] - model.tspan[1])) :
        Int(horizon)
    H >= 1 || throw(EffectiveSizeDomainError(:horizon, H, "must be >= 1"))
    ext_th = _check_nonnegative(extinction_threshold, :extinction_threshold)
    ref_N = _check_nonnegative(baseline, :baseline)
    dip_f = _check_probability(dip_fraction, :dip_fraction; strict_lower=true)
    rec_th = recovery_threshold === nothing ? ref_N :
             _check_nonnegative(recovery_threshold, :recovery_threshold)
    dip_th = dip_f * rec_th

    base_seed = rand(rng, UInt64)
    evo = _run_stochastic_eco_evo_pass(model, H, R, ext_th, ref_N, dip_th, rec_th,
                                       base_seed, true, variance_drift)
    cf = _run_stochastic_eco_evo_pass(model, H, R, ext_th, ref_N, dip_th, rec_th,
                                      base_seed, false, false)

    p_evo = count(evo.persisted) / R
    p_cf = count(cf.persisted) / R
    p_rescue = count(i -> evo.persisted[i] && !cf.persisted[i], 1:R) / R
    net_benefit = p_evo - p_cf

    return StochasticRescueResult(collect(0:H), p_evo, p_cf, p_rescue, net_benefit,
                                  evo.mean_ab, cf.mean_ab, evo.mean_lag, evo.mean_va,
                                  evo.mean_ne, evo.mean_F, evo.mean_min_ab, cf.mean_min_ab,
                                  evo.mean_t_rec, evo.mean_debt, cf.mean_debt, R, H, ext_th,
                                  model)
end

# ==============================================================================
# 6. EcologicalInterfaces.evaluate_resilience & effective_size on EcoEvo types
# ==============================================================================

function EcologicalInterfaces.evaluate_resilience(def::CriticalSpeedResilience,
                                                  model::EcoEvoMovingOptimumModel)
    vp = model.V_A0 + model.V_E
    base = evaluate_resilience(def,
                               (; r_max=model.r_max, omega2=model.omega2, V_P=vp,
                                V_A=model.V_A0))
    c_crit = base.value
    speed = abs(model.optimum_speed)
    return ResilienceEstimate(c_crit, def, :critical_speed;
                              metadata=(; optimum_speed=model.optimum_speed,
                                        speed_margin=c_crit - speed,
                                        sustainable=speed < c_crit,
                                        steady_lag=steady_state_lag(model),
                                        long_term_growth_rate=long_term_growth_rate(model),
                                        heritability=vp > 0.0 ? model.V_A0 / vp : NaN))
end

function EcologicalInterfaces.evaluate_resilience(def::PersistenceResilience,
                                                  model::EcoEvoMovingOptimumModel;
                                                  n_reps::Integer=200,
                                                  rng::AbstractRNG=Xoshiro(1))
    H = max(1, round(Int, def.horizon))
    res = simulate_stochastic_rescue(model; n_reps, horizon=H,
                                     extinction_threshold=def.threshold, rng)
    return ResilienceEstimate(res.persistence_prob, def, :persistence_probability;
                              horizon=Float64(H),
                              counterfactual=res.counterfactual_persistence_prob,
                              metadata=(; net_rescue_benefit=res.net_rescue_benefit,
                                        evolutionary_rescue_prob=res.evolutionary_rescue_prob,
                                        critical_speed=critical_speed(model),
                                        mean_min_abundance=res.mean_min_abundance,
                                        mean_final_abundance=res.mean_abundance[end],
                                        n_reps=res.n_reps))
end

function EcologicalInterfaces.evaluate_resilience(def::EvolutionaryRescueResilience,
                                                  model::EcoEvoMovingOptimumModel;
                                                  n_reps::Integer=200,
                                                  rng::AbstractRNG=Xoshiro(1))
    H = max(1, round(Int, def.horizon))
    res = simulate_stochastic_rescue(model; n_reps, horizon=H,
                                     extinction_threshold=def.threshold, rng)
    return ResilienceEstimate(res.persistence_prob, def, :evolutionary_rescue_probability;
                              horizon=Float64(H),
                              counterfactual=res.counterfactual_persistence_prob,
                              metadata=(;
                                        evolutionary_rescue_prob=res.evolutionary_rescue_prob,
                                        net_rescue_benefit=res.net_rescue_benefit,
                                        critical_speed=critical_speed(model),
                                        mean_min_abundance=res.mean_min_abundance,
                                        mean_time_to_recovery=res.mean_time_to_recovery,
                                        mean_recovery_debt=res.mean_recovery_debt,
                                        counterfactual_recovery_debt=res.counterfactual_recovery_debt,
                                        n_reps=res.n_reps))
end

function EcologicalInterfaces.evaluate_resilience(def::RecoveryDebtResilience,
                                                  traj::EcoEvoTrajectory;
                                                  baseline::Real=traj.model.N0)
    ref = _check_nonnegative(baseline, :baseline)
    t_end = def.horizon === nothing ? traj.t[end] :
            min(traj.t[end], traj.t[1] + def.horizon)
    idx = findall(ti -> ti <= t_end + 1e-12, traj.t)
    length(idx) >= 2 || (idx = [1, 2])
    ts = traj.t[idx]
    Ns = traj.N[idx]
    debt = _trapezoidal_debt(ts, Ns, ref)
    dur = ts[end] - ts[1]
    val = def.normalized ? (dur * ref > 0.0 ? debt / (dur * ref) : 0.0) : debt
    return ResilienceEstimate(val, def, :recovery_debt; horizon=dur,
                              metadata=(; absolute_debt=debt, normalized=def.normalized,
                                        reference_abundance=ref,
                                        min_abundance=minimum(Ns),
                                        final_abundance=Ns[end]))
end

function EcologicalInterfaces.evaluate_resilience(def::RecoveryDebtResilience,
                                                  res::StochasticRescueResult;
                                                  baseline::Real=res.model.N0)
    ref = _check_nonnegative(baseline, :baseline)
    H = def.horizon === nothing ? res.horizon :
        min(res.horizon, max(1, round(Int, def.horizon)))
    ts = Float64.(res.times[1:(H + 1)])
    debt_e = _trapezoidal_debt(ts, res.mean_abundance[1:(H + 1)], ref)
    debt_cf = _trapezoidal_debt(ts, res.counterfactual_mean_abundance[1:(H + 1)], ref)
    denom = Float64(H) * ref
    val_e = def.normalized ? (denom > 0.0 ? debt_e / denom : 0.0) : debt_e
    val_cf = def.normalized ? (denom > 0.0 ? debt_cf / denom : 0.0) : debt_cf
    return ResilienceEstimate(val_e, def, :recovery_debt; horizon=Float64(H),
                              counterfactual=val_cf,
                              metadata=(; debt_saved=val_cf - val_e,
                                        normalized=def.normalized,
                                        reference_abundance=ref))
end

function EcologicalInterfaces.evaluate_resilience(def::RecoveryDebtResilience,
                                                  model::EcoEvoMovingOptimumModel;
                                                  baseline::Real=model.N0,
                                                  stochastic::Bool=false,
                                                  n_reps::Integer=200, dt::Real=0.1,
                                                  rng::AbstractRNG=Xoshiro(1))
    if stochastic
        H = def.horizon === nothing ? max(1, round(Int, model.tspan[2] - model.tspan[1])) :
            max(1, round(Int, def.horizon))
        res = simulate_stochastic_rescue(model; n_reps, horizon=H, baseline, rng)
        return evaluate_resilience(def, res; baseline)
    end
    tspan_use = def.horizon === nothing ? model.tspan :
                (model.tspan[1], model.tspan[1] + def.horizon)
    traj = simulate_eco_evo(model; dt, tspan=tspan_use, baseline)
    return evaluate_resilience(def, traj; baseline)
end

function EcologicalInterfaces.effective_size(def::AdditiveVarianceEffectiveSize,
                                             traj::EcoEvoTrajectory; scope::Symbol=:local)
    va0 = traj.V_A[1]
    va1 = traj.V_A[end]
    dur = traj.t[end] - traj.t[1]
    p = traj.model.ploidy
    if !(va0 > 0.0 && va1 >= 0.0 && dur > 0.0)
        return EffectiveSizeEstimate(NaN, NaN, def; scope, timescale=:multi_generation,
                                     source=:estimated, ploidy=p,
                                     notes="initial V_A is zero or trajectory duration is non-positive")
    end
    per_gen_ret = (va1 / va0)^(1.0 / dur)
    if per_gen_ret > 1.0
        return EffectiveSizeEstimate(NaN, per_gen_ret, def; scope,
                                     timescale=:multi_generation, source=:estimated,
                                     ploidy=p,
                                     notes="additive variance increased over trajectory")
    elseif per_gen_ret == 1.0
        return EffectiveSizeEstimate(Inf, 1.0, def; scope, timescale=:multi_generation,
                                     source=:estimated, ploidy=p,
                                     notes="zero net loss of additive variance")
    end
    ne = 1.0 / (p * (1.0 - per_gen_ret))
    return EffectiveSizeEstimate(ne, per_gen_ret, def; scope, timescale=:multi_generation,
                                 source=:estimated, ploidy=p,
                                 notes="trajectory additive-variance effective size")
end

function EcologicalInterfaces.effective_size(def::TemporalHarmonicEffectiveSize,
                                             traj::EcoEvoTrajectory; scope::Symbol=:local)
    nes = Float64[x for x in traj.N_e if isfinite(x) && x > 0.0]
    isempty(nes) &&
        return EffectiveSizeEstimate(NaN, NaN, def; scope, timescale=:multi_generation,
                                     source=:estimated, ploidy=traj.model.ploidy,
                                     notes="no finite positive Ne observations in trajectory")
    return cumulative_effective_size(nes; exact=def.exact, ploidy=traj.model.ploidy,
                                     definition=def, scope, source=:estimated)
end

function EcologicalInterfaces.effective_size(def::InbreedingEffectiveSize,
                                             traj::EcoEvoTrajectory; scope::Symbol=:local)
    dur = traj.t[end] - traj.t[1]
    p = traj.model.ploidy
    F0, F1 = traj.F[1], traj.F[end]
    if F0 >= 1.0 || dur <= 0.0
        return EffectiveSizeEstimate(NaN, NaN, def; scope, timescale=:multi_generation,
                                     source=:estimated, ploidy=p,
                                     notes="initial F == 1 or non-positive duration")
    end
    per_gen_ret = ((1.0 - F1) / (1.0 - F0))^(1.0 / dur)
    if per_gen_ret >= 1.0
        return EffectiveSizeEstimate(Inf, 1.0, def; scope, timescale=:multi_generation,
                                     source=:estimated, ploidy=p,
                                     notes="zero inbreeding increment over trajectory")
    end
    return EffectiveSizeEstimate(1.0 / (p * (1.0 - per_gen_ret)), per_gen_ret, def; scope,
                                 timescale=:multi_generation, source=:estimated, ploidy=p,
                                 notes="trajectory inbreeding effective size")
end
