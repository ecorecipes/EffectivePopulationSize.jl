```@meta
CurrentModule = EffectivePopulationSize
```

# EffectivePopulationSize.jl

`EffectivePopulationSize.jl` provides a lightweight, MIT-licensed computational core for pluggable Effective Population Size (``N_e``) estimation, temporal bottleneck and metapopulation analysis, multivariate quantitative-genetic adaptive potential, and coupled eco-evolutionary moving-optimum resilience modelling across the `ecorecipes` Julia ecosystem.

## Design Principles

1. **Explicit operational definitions**: variance (``N_{e,V}``), inbreeding (``N_{e,I}``), linkage disequilibrium, demographic, eigenvalue (``N_{e,\lambda}``), coalescent (``N_{e,C}``), mutation (``N_{e,\mu}``), and additive-variance (``N_{e,AV}``) effective sizes are represented as distinct `AbstractEffectiveSizeDefinition` types dispatched via `EcologicalInterfaces.effective_size`.
2. **Provenance on every estimate**: every `EffectiveSizeEstimate` records `scope` (`:local`, `:deme`, `:global`, `:metapopulation`), `timescale` (`:contemporary`, `:historical`, `:multi_generation`), `source` (`:estimated`, `:analytical`, `:imposed`), `ploidy`, signed `retention_rate`, and edge-case `notes`.
3. **Resilience endpoints grounded in persistence and recovery**: coupled eco-evolutionary simulations evaluate persistence probability, attributable evolutionary rescue against a matched Common Random Numbers non-evolving counterfactual, critical speed of environmental change, and cumulative recovery debt rather than maximising ``N_e`` in isolation.
4. **Ecosystem bridges**: six lightweight weak-dependency extensions link `EffectivePopulationSize.jl` cleanly to `MatrixProjectionModels.jl`, `IntegralProjectionModels.jl`, `PopulationViability.jl`, `EcologicalMonitoring.jl`, `ResilienceCore.jl`, and `DecisionAnalysis.jl` with zero export clashes.

## Contents

```@contents
Pages = ["guide.md",
         "tutorials/01_pluggable_ne_estimators.md",
         "tutorials/02_bottlenecks_and_metapopulation_ne.md",
         "tutorials/03_adaptive_potential_and_evolutionary_rescue.md",
         "api.md"]
Depth = 2
```
