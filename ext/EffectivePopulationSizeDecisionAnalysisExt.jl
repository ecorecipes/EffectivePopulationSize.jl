"""
    EffectivePopulationSizeDecisionAnalysisExt

Weak-dependency extension bridging `EffectivePopulationSize.jl` and `DecisionAnalysis.jl`:
provides `EcoEvoConservationUtility <: EcologicalInterfaces.AbstractUtility`,
`eco_evo_utility`, `eco_evo_decision_problem`, and `eco_evo_evpi` operating over the
`EcologicalInterfaces` verbs (`with_parameters`, `apply_action`, `simulate`, `outcome`)
implemented for `EcoEvoMovingOptimumModel`.
"""
module EffectivePopulationSizeDecisionAnalysisExt

using DecisionAnalysis: DecisionAnalysis, DecisionProblem, MaxExpectedUtility, SampleBelief,
    decide, evpi, first_choice, outcomes, payoff_table
using EcologicalInterfaces: AbstractUtility
using EffectivePopulationSize: EcoEvoMovingOptimumModel, EffectiveSizeDomainError

"""
    EcoEvoConservationUtility <: EcologicalInterfaces.AbstractUtility

Typed eco-evolutionary conservation utility mapping an [`EcoEvoMovingOptimumModel`](@ref)
simulation outcome `NamedTuple` to a scalar payoff for `DecisionAnalysis.jl`.

Construct via [`eco_evo_utility`](@ref). Supports single-metric objectives (`:persisted`,
`:final_abundance`, `:min_abundance`, `:final_V_A`, `:critical_speed`, `:rescue_benefit`,
or negated `:recovery_debt`), `:net_benefit` (`benefit_weight * o[benefit_key] - cost_weight * o.cost`),
`:weighted` linear combinations, and `:custom` callables.
"""
struct EcoEvoConservationUtility{F} <: AbstractUtility
    metric::Symbol
    weights::Union{Nothing, Vector{Pair{Symbol, Float64}}}
    fn::F
    scale::Float64
    benefit_key::Symbol
    benefit_weight::Float64
    cost_weight::Float64
end

function (u::EcoEvoConservationUtility)(o::NamedTuple)
    if u.metric === :custom
        return u.scale * Float64(u.fn(o))
    elseif u.metric === :weighted
        acc = 0.0
        for (k, w) in u.weights
            haskey(o, k) ||
                throw(
                EffectiveSizeDomainError(
                    :outcome, k,
                    "outcome tuple missing required metric :$k (available: $(keys(o)))"
                )
            )
            acc += w * Float64(o[k])
        end
        return u.scale * acc
    elseif u.metric === :net_benefit
        haskey(o, u.benefit_key) ||
            throw(
            EffectiveSizeDomainError(
                :outcome, u.benefit_key,
                "outcome tuple missing benefit metric :$(u.benefit_key)"
            )
        )
        cost_val = haskey(o, :cost) ? Float64(o.cost) : 0.0
        return u.scale * (
            u.benefit_weight * Float64(o[u.benefit_key]) -
                u.cost_weight * cost_val
        )
    elseif u.metric === :recovery_debt
        haskey(o, :recovery_debt) ||
            throw(
            EffectiveSizeDomainError(
                :outcome, :recovery_debt,
                "outcome tuple missing :recovery_debt"
            )
        )
        return -u.scale * Float64(o.recovery_debt)
    else
        haskey(o, u.metric) ||
            throw(
            EffectiveSizeDomainError(
                :outcome, u.metric,
                "outcome tuple missing metric :$(u.metric) (available: $(keys(o)))"
            )
        )
        return u.scale * Float64(o[u.metric])
    end
end

function Base.show(io::IO, u::EcoEvoConservationUtility)
    print(io, "EcoEvoConservationUtility(:", u.metric)
    u.scale == 1.0 || print(io, ", scale=", u.scale)
    print(io, ")")
    return nothing
end

function _eco_evo_utility(
        metric::Symbol = :persisted; weights = nothing, fn = nothing,
        scale::Real = 1.0, benefit_key::Symbol = :persisted,
        benefit_weight::Real = 1.0, cost_weight::Real = 0.0
    )
    sc = Float64(scale)
    (isfinite(sc) && sc > 0.0) ||
        throw(
        EffectiveSizeDomainError(
            :scale, scale,
            "utility scale must be finite and > 0"
        )
    )
    bw = Float64(benefit_weight)
    cw = Float64(cost_weight)
    isfinite(bw) ||
        throw(EffectiveSizeDomainError(:benefit_weight, benefit_weight, "must be finite"))
    (isfinite(cw) && cw >= 0.0) ||
        throw(
        EffectiveSizeDomainError(
            :cost_weight, cost_weight,
            "cost_weight must be finite and >= 0"
        )
    )
    if metric === :custom
        fn === nothing &&
            throw(ArgumentError("metric = :custom requires keyword argument `fn`"))
        return EcoEvoConservationUtility(:custom, nothing, fn, sc, benefit_key, bw, cw)
    elseif metric === :weighted
        weights === nothing &&
            throw(ArgumentError("metric = :weighted requires keyword argument `weights`"))
        pairs_vec = Pair{Symbol, Float64}[]
        for (k, v) in pairs(weights)
            fv = Float64(v)
            isfinite(fv) ||
                throw(EffectiveSizeDomainError(:weights, v, "weights must be finite"))
            push!(pairs_vec, Symbol(k) => fv)
        end
        isempty(pairs_vec) &&
            throw(ArgumentError("weights must contain at least one metric => weight pair"))
        return EcoEvoConservationUtility(
            :weighted, pairs_vec, nothing, sc, benefit_key, bw,
            cw
        )
    else
        return EcoEvoConservationUtility(metric, nothing, nothing, sc, benefit_key, bw, cw)
    end
end

function _normalize_actions(actions)
    if actions isa AbstractVector{<:Pair}
        return [Symbol(first(p)) => last(p) for p in actions]
    elseif actions isa NamedTuple
        return [Symbol(k) => v for (k, v) in pairs(actions)]
    elseif actions isa AbstractDict
        return [Symbol(k) => v for (k, v) in pairs(actions)]
    else
        return [Symbol(a) => a for a in actions]
    end
end

function _build_belief(draws)
    if draws === nothing
        return SampleBelief([(;)])
    elseif draws isa SampleBelief
        return draws
    else
        return SampleBelief(draws)
    end
end

function _eco_evo_decision_problem(
        model::EcoEvoMovingOptimumModel, actions; draws = nothing,
        utility::AbstractUtility = _eco_evo_utility(:persisted),
        replicates::Integer = 1, seed::Integer = 1, baseline = nothing,
        feasible = nothing
    )
    act_pairs = _normalize_actions(actions)
    belief = _build_belief(draws)
    tbl = outcomes(
        model, act_pairs, belief; replicates = Int(replicates), seed = Int(seed),
        on_error = :throw
    )
    payoff = payoff_table(tbl, utility)
    base_sym = baseline === nothing ? first(payoff.actions) : Symbol(baseline)
    return DecisionProblem(payoff, SampleBelief(tbl); feasible, baseline = base_sym)
end

function _eco_evo_evpi(
        model::EcoEvoMovingOptimumModel, actions; draws,
        utility::AbstractUtility = _eco_evo_utility(:persisted),
        replicates::Integer = 1, seed::Integer = 1, baseline = nothing,
        feasible = nothing
    )
    dp = _eco_evo_decision_problem(
        model, actions; draws, utility, replicates, seed,
        baseline, feasible
    )
    dec = decide(dp, MaxExpectedUtility())
    val_evpi = evpi(dp)
    return (;
        decision_problem = dp, decision = dec, optimal_action = first_choice(dec),
        evpi = val_evpi,
    )
end

end # module EffectivePopulationSizeDecisionAnalysisExt
