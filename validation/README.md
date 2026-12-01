# Cross-Language R and Analytic Validation Suite for `EffectivePopulationSize.jl`

`EffectivePopulationSize.jl` cross-validates its population-genetic estimators,
bottleneck and metapopulation effective sizes, multivariate quantitative-genetic metrics,
overlapping-generation matrix-projection demography, and coupled moving-optimum
eco-evolutionary ODE trajectories against CRAN R packages (`popbio 2.8`, `deSolve 1.42`)
and independent R / analytical reference implementations.

## Numerical Agreement Summary

Recorded on macOS (arm64) with R `4.6.0` (`popbio 2.8`, `deSolve 1.42`, `jsonlite`) and
Julia `1.13.4` (`EffectivePopulationSize.jl v0.1.0`, `MatrixProjectionModels.jl v0.2.1`).
Reported discrepancies use the combined absolute/relative metric
$|x_{\text{Julia}} - x_{\text{R}}| / \max(1, |x_{\text{R}}|)$ across all scalar, vector,
and matrix outputs in each benchmark (29/29 test groups passing):

| Reference | Benchmark | Max Diff | Tolerance |
|:--|:--|--:|--:|
| R `popbio 2.8` | MPM eigenanalysis, $R_0$, and $T$ (Killer whale, Brault & Caswell 1993) | `1.42e-14` | `1.0e-12` |
| Independent R | Hill–Caswell–Waples cohort $N_e$, $T_{\text{cohort}}$, $T_{\text{BL}}$, $V_k$ (Killer whale) | `1.99e-13` | `1.0e-12` |
| R `popbio 2.8` | MPM eigenanalysis, $R_0$, and $T$ (3-stage Lefkovitch, skewed sex/variance) | `4.44e-15` | `1.0e-12` |
| Independent R | Hill–Caswell–Waples cohort $N_e$, $T_{\text{cohort}}$, $T_{\text{BL}}$, $V_k$ (3-stage Lefkovitch) | `1.99e-13` | `1.0e-12` |
| Analytic | Felsenstein–Hill constant-survival iteroparous $N_e = N / (1 + s)$ | `0.0` | `1.0e-12` |
| R `deSolve 1.42` | Coupled eco-evo ODE (constant $V_A$, $K = \infty$; RK4 `dt=0.05` vs. `radau`) | `4.49e-10` | `1.0e-7` |
| Analytic | Section 5.1 steady-state lag $L^*$, growth rate $r^*$, and critical speed $c_{\text{crit}}$ | `2.22e-16` | `1.0e-12` |
| R `deSolve 1.42` | Coupled eco-evo ODE (finite $K$, $N_e = \rho N$, Bulmer selection, inbreeding $B = 0.25$) | `2.61e-10` | `1.0e-7` |
| Independent R | Temporal $N_{e,V}$: Waples Plan I/II $F_c$, $F_k$, Jorde–Ryman $F_s$ (linear + exact drift) & $\chi^2$ CIs | `3.69e-13` | `1.0e-12` |
| Independent R | Burrows' composite $\hat{r}^2$ LD $N_e$ (6 regimes: random/monogamy, $S \ge 30$ & $S < 30$, linked, jackknife/parametric CIs) | `4.26e-14` | `1.0e-12` |
| Independent R | Wright–Malécot tabular pedigree kinship $K$, individual $F_i$, $\Delta F$, and $N_{e,I}$ | `3.55e-15` | `1.0e-12` |
| Independent R | VanRaden (2008) Method 1 GRM and individual genomic inbreeding (with missing dosages) | `4.88e-15` | `1.0e-12` |
| Independent R | SFS Watterson $\hat{\theta}_W$, Tajima $\hat{\pi}$ & $D$, Fu & Li $D^*/F^*/D$, and historical $N_{e,C}$/$N_{e,\mu}$ (unfolded & folded) | `6.11e-16` | `1.0e-12` |
| Independent R | Exact $Q_T$ bottleneck recurrence, harmonic mean, relative error, and calendar-time retention | `2.13e-14` | `1.0e-12` |
| Independent R | Hössjer–Laikre–Ryman (2016) IBD transition matrix, eigenvalue $N_e$, $F_{ST}$, and Whitlock–Barton (1997) $N_e$ (island & source–sink) | `2.73e-13` | `1.0e-12` |
| Independent R | Hansen–Houle (2008) evolvability, conditional evolvability (full-rank & singular PSD), autonomy, Lande response, $N_{e,AV}$, and directional $N_{e,\mathrm{adapt}}(E)$ | `6.67e-14` | `1.0e-12` |

## Reproducing the Validation Suite

1. Generate the R reference benchmark file (`validation/reference_results.json`):

```sh
Rscript validation/validate_ne.R
```

2. Run the Julia cross-validation assertions and summary table:

```sh
julia +1.13 --project=validation -e 'using Pkg; Pkg.instantiate()'
julia +1.13 --project=validation validation/run_validation.jl
```

`Pkg.test()` remains pure Julia and requires neither R nor external binaries.
