# Changelog

## Unreleased

### Fixed
- **EffectivePopulationSize-001**: Corrected the swapped sexes in Wright's (1933) haplodiploid / X-linked effective population size formula in `haplodiploid_ne` and both `effective_size(::HaplodiploidEffectiveSize, ...)` methods from `9 N_f N_m / (4 N_f + 2 N_m)` to `9 N_f N_m / (4 N_m + 2 N_f)` (i.e. `1 / N_e = 4 / (9 N_f) + 2 / (9 N_m)`). Female bottlenecks reduce haplodiploid `N_e` twice as strongly as male bottlenecks.
