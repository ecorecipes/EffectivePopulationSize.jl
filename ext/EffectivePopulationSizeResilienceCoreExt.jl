"""
    EffectivePopulationSizeResilienceCoreExt

Weak-dependency extension bridging `EffectivePopulationSize.jl` and `ResilienceCore.jl`:
computes `ResilienceCore` recovery debt, resistance, recovery rate, recovery time,
continuous-time Jacobian linearisation, transient reactivity, amplification, stochastic
invariability, and provenance ledgers on eco-evolutionary moving-optimum models and
trajectories.
"""
module EffectivePopulationSizeResilienceCoreExt

using EffectivePopulationSize: EcoEvoMovingOptimumModel, EcoEvoTrajectory,
                               ProportionalEffectiveSize, StochasticRescueResult,
                               critical_speed, simulate_eco_evo, steady_state_lag
using ResilienceCore: ResilienceCore, ContinuousJacobian, DerivationEvent, ModelLedger,
                      RecoveryTrajectory, derivation_events, derivation_ledger, isstable,
                      jacobian_profile, linearise, max_amplification, reactivity,
                      recovery_debt, recovery_rate, recovery_time, resilience,
                      resistance_index, stochastic_invariability

function _to_recovery_trajectory(traj::EcoEvoTrajectory;
                                 baseline::Union{Nothing,Real}=nothing)
    ref = baseline === nothing ? traj.model.N0 : Float64(baseline)
    return RecoveryTrajectory(traj.t, traj.N, ref)
end

function _to_recovery_trajectory(res::StochasticRescueResult;
                                 baseline::Union{Nothing,Real}=nothing)
    ref = baseline === nothing ? res.model.N0 : Float64(baseline)
    return RecoveryTrajectory(Float64.(res.times), res.mean_abundance, ref)
end

function ResilienceCore.recovery_debt(traj::EcoEvoTrajectory;
                                      baseline::Union{Nothing,Real}=nothing,
                                      method::Symbol=:trapezoidal, clamp_deficit::Bool=true)
    return recovery_debt(_to_recovery_trajectory(traj; baseline); method, clamp_deficit)
end

function ResilienceCore.recovery_debt(res::StochasticRescueResult;
                                      baseline::Union{Nothing,Real}=nothing,
                                      method::Symbol=:trapezoidal, clamp_deficit::Bool=true)
    return recovery_debt(_to_recovery_trajectory(res; baseline); method, clamp_deficit)
end

function _eco_evo_recovery_profile(traj::EcoEvoTrajectory;
                                   baseline::Union{Nothing,Real}=nothing,
                                   method::Symbol=:trapezoidal, clamp_deficit::Bool=true,
                                   tol::Real=0.05, sustained::Bool=false)
    rt = _to_recovery_trajectory(traj; baseline)
    rd = recovery_debt(rt; method, clamp_deficit)
    res_idx = resistance_index(rt; method=:ratio, at=:minimum)
    res_ow = resistance_index(rt; method=:orwin_wardle, at=:minimum)
    rec_rate = recovery_rate(rt; method=:exponential)
    rec_time = recovery_time(rt; tol, sustained)
    return (; recovery_debt=rd, resistance_ratio=res_idx, resistance_orwin_wardle=res_ow,
            recovery_rate=rec_rate, recovery_time=rec_time, trajectory=rt)
end

function _eco_evo_recovery_profile(res::StochasticRescueResult;
                                   baseline::Union{Nothing,Real}=nothing,
                                   method::Symbol=:trapezoidal, clamp_deficit::Bool=true,
                                   tol::Real=0.05, sustained::Bool=false)
    rt = _to_recovery_trajectory(res; baseline)
    rt_cf = RecoveryTrajectory(Float64.(res.times), res.counterfactual_mean_abundance,
                               rt.baseline)
    rd = recovery_debt(rt; method, clamp_deficit)
    rd_cf = recovery_debt(rt_cf; method, clamp_deficit)
    res_idx = resistance_index(rt; method=:ratio, at=:minimum)
    res_ow = resistance_index(rt; method=:orwin_wardle, at=:minimum)
    rec_rate = recovery_rate(rt; method=:exponential)
    rec_time = recovery_time(rt; tol, sustained)
    return (; recovery_debt=rd, counterfactual_recovery_debt=rd_cf,
            debt_saved=rd_cf.absolute - rd.absolute, resistance_ratio=res_idx,
            resistance_orwin_wardle=res_ow, recovery_rate=rec_rate,
            recovery_time=rec_time, trajectory=rt)
end

# Analytical Jacobian of the autonomous tracking system (N, L = theta - z_bar, V_A)
# around a simulated quasi-stationary state.
function _eco_evo_state_jacobian(m::EcoEvoMovingOptimumModel, N_eq::Float64, L_eq::Float64,
                                 VA_eq::Float64)
    w2 = m.omega2
    p = m.ploidy
    eps_va = max(1e-6, 1e-5 * max(1.0, VA_eq))
    sa_p = Float64(m.selection_variance_fn(VA_eq + eps_va, m.V_E, w2, L_eq))
    sa_m = Float64(m.selection_variance_fn(max(0.0, VA_eq - eps_va), m.V_E, w2, L_eq))
    dsa_dva = (sa_p - sa_m) / ((VA_eq + eps_va) - max(0.0, VA_eq - eps_va))

    if isinf(m.carrying_capacity)
        # 2x2 tracking subsystem (L, V_A) at reference abundance N_eq
        ne = m.ne_definition isa ProportionalEffectiveSize ?
             max(1.0, m.ne_definition.rho * max(1.0, N_eq)) : max(1.0, N_eq)
        J2 = [-VA_eq / w2 -L_eq / w2;
              0.0 -1.0 / (p * ne) + dsa_dva]
        return J2, [L_eq, VA_eq]
    end

    K = m.carrying_capacity
    ne = m.ne_definition isa ProportionalEffectiveSize ?
         max(1.0, m.ne_definition.rho * max(1.0, N_eq)) : max(1.0, N_eq)
    dne_dN = m.ne_definition isa ProportionalEffectiveSize ? m.ne_definition.rho : 0.0

    # dN/dt = N * [r_max * (1 - N/K) - (L^2 + V_A + V_E)/(2*w2)]
    r_net = m.r_max * (1.0 - N_eq / K) - (L_eq * L_eq + VA_eq + m.V_E) / (2.0 * w2)
    J11 = r_net - m.r_max * (N_eq / K)
    J12 = -N_eq * L_eq / w2
    J13 = -N_eq / (2.0 * w2)
    J21 = 0.0
    J22 = -VA_eq / w2
    J23 = -L_eq / w2
    J31 = VA_eq * dne_dN / (p * ne * ne)
    J32 = 0.0
    J33 = -1.0 / (p * ne) + dsa_dva

    J3 = [J11 J12 J13;
          J21 J22 J23;
          J31 J32 J33]
    return J3, [N_eq, L_eq, VA_eq]
end

function ResilienceCore.linearise(model::EcoEvoMovingOptimumModel; dt::Real=0.1)
    traj = simulate_eco_evo(model; dt)
    N_eq = max(1e-6, traj.N[end])
    L_eq = traj.lag[end]
    VA_eq = max(1e-6, traj.V_A[end])
    J, eq = _eco_evo_state_jacobian(model, N_eq, L_eq, VA_eq)
    return ContinuousJacobian(J, eq)
end

function _eco_evo_jacobian_profile(model::EcoEvoMovingOptimumModel; dt::Real=0.1)
    op = ResilienceCore.linearise(model; dt)
    stable = isstable(op)
    r_inf = resilience(op)
    r0 = reactivity(op)
    amax, tmax = max_amplification(op; dt=Float64(dt))
    inv_val = stable ? stochastic_invariability(op) : NaN
    full_prof = stable ? jacobian_profile(op; dt=Float64(dt)) : nothing
    return (; is_stable=stable, resilience=r_inf, reactivity=r0,
            stochastic_invariability=inv_val, max_amplification=amax, tmax,
            jacobian_profile=full_prof, continuous_jacobian=op)
end

# Provenance ledgers
function ResilienceCore.derivation_events(traj::EcoEvoTrajectory;
                                          model_name::Symbol=:eco_evo_moving_optimum)
    return DerivationEvent[DerivationEvent(:derive, model_name;
                                           inputs=Symbol[:eco_evo_moving_optimum_model],
                                           witness=Dict{Symbol,Any}(:n_steps =>
                                                                        length(traj.t),
                                                                    :t_end => traj.t[end],
                                                                    :final_abundance =>
                                                                        traj.final_abundance,
                                                                    :min_abundance =>
                                                                        traj.min_abundance,
                                                                    :recovery_debt =>
                                                                        traj.recovery_debt,
                                                                    :critical_speed =>
                                                                        critical_speed(traj.model)),
                                           verification=:checked_runtime,
                                           note="Coupled eco-evolutionary moving-optimum RK4 integration ($(length(traj.t)) points)")]
end

function ResilienceCore.derivation_events(res::StochasticRescueResult;
                                          model_name::Symbol=:stochastic_evolutionary_rescue)
    return DerivationEvent[DerivationEvent(:derive, model_name;
                                           inputs=Symbol[:eco_evo_moving_optimum_model],
                                           witness=Dict{Symbol,Any}(:n_reps => res.n_reps,
                                                                    :horizon => res.horizon,
                                                                    :persistence_prob =>
                                                                        res.persistence_prob,
                                                                    :counterfactual_persistence_prob =>
                                                                        res.counterfactual_persistence_prob,
                                                                    :evolutionary_rescue_prob =>
                                                                        res.evolutionary_rescue_prob,
                                                                    :mean_recovery_debt =>
                                                                        res.mean_recovery_debt),
                                           verification=:checked_runtime,
                                           note="Finite-N stochastic birth-death/Wright-Fisher rescue simulation ($(res.n_reps) paired CRN replicates)")]
end

const _ECO_EVO_LEDGER_TYPES = Union{EcoEvoTrajectory,StochasticRescueResult}

function ResilienceCore.derivation_ledger(res::_ECO_EVO_LEDGER_TYPES;
                                          model_name::Symbol=nameof(typeof(res)))
    evs = derivation_events(res; model_name)
    meta = Dict{Symbol,Any}(:result_type => nameof(typeof(res)),
                            :package => :EffectivePopulationSize)
    return ModelLedger(model_name, evs, meta)
end

end # module EffectivePopulationSizeResilienceCoreExt
