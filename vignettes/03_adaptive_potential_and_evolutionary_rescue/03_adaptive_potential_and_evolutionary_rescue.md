# Multivariate adaptive potential and evolutionary rescue
Simon Frost

- [From neutral diversity to adaptive capacity and
  persistence](#from-neutral-diversity-to-adaptive-capacity-and-persistence)
- [1. Lande response and Hansen–Houle evolvability
  metrics](#1-lande-response-and-hansenhoule-evolvability-metrics)
- [2. Equal $\operatorname{tr}(\mathbf{G})$, contrasting orientation
  relative to
  selection](#2-equal-operatornametrmathbfg-contrasting-orientation-relative-to-selection)
- [3. Exploratory directional $N_{e,\mathrm{adapt}}(E)$, edge cases, and
  bootstrap
  CIs](#3-exploratory-directional-n_emathrmadapte-edge-cases-and-bootstrap-cis)
- [4. Coupled moving-optimum eco-evolutionary dynamics and extinction
  feedback](#4-coupled-moving-optimum-eco-evolutionary-dynamics-and-extinction-feedback)
- [5. Stochastic evolutionary rescue vs. CRN non-evolving
  counterfactual](#5-stochastic-evolutionary-rescue-vs-crn-non-evolving-counterfactual)
- [Next steps](#next-steps)

## From neutral diversity to adaptive capacity and persistence

**Question:** Can a small population evolve fast enough to survive a
changing climate, and which conservation actions actually prevent
extinction?

Neutral effective population size ($N_e$) tells us how fast genetic
variation is lost to drift, but by itself it does not tell us whether
heritable variation is aligned with environmental selection or whether
adaptation can keep pace before demographic collapse.

**Key terms used in this tutorial:**

- **Genetic covariance matrix ($\mathbf{G}$)**: a symmetric matrix whose
  diagonal entries give heritable additive genetic variances of traits
  and whose off-diagonal entries measure genetic correlations that can
  help or hinder joint evolution.
- **Conditional evolvability ($c(\boldsymbol{\beta})$)** (Hansen & Houle
  2008): the heritable capacity of a trait combination to respond along
  selection gradient $\boldsymbol{\beta}$ when all genetically
  correlated orthogonal traits are held fixed by stabilising selection.
- **Bulmer effect**: the temporary reduction in additive genetic
  variance $V_A$ caused by negative linkage disequilibrium built up
  under stabilising selection.
- **Common Random Numbers (CRN)**: running two competing scenarios (here
  an evolving population and a non-evolving counterfactual with
  $V_A = 0$) with identical random shocks so differences isolate the
  true effect of evolution without extra Monte Carlo noise.
- **Critical speed ($c_{\text{crit}}$)**: the maximum rate of
  environmental optimum shift a population can track in deterministic
  equilibrium at its initial genetic variance $V_{A0}$ before lag load
  exceeds intrinsic growth $r_{\max}$.
- **Recovery debt**: the cumulative shortfall in population abundance
  below a reference level integrated over the assessment horizon.

A resilience-centred modelling workflow therefore distinguishes:

1.  **Standing directional adaptive potential**: Lande’s (1979) response
    $\Delta\bar{\mathbf{z}} = \mathbf{G}\boldsymbol{\beta}$, Hansen &
    Houle’s (2008) evolvability, conditional evolvability, and autonomy,
    and environment-specific adaptive variance
    $A(E) = \boldsymbol{\beta}(E)^\top \mathbf{G}(E) \boldsymbol{\beta}(E)$.
2.  **Retention of adaptive variation**: trace-based $N_{e,AV}$ and an
    exploratory proposed directional variance-retention measure
    $N_{e,\mathrm{adapt}}(E)$, reported alongside the signed retention
    ratio and bootstrap uncertainty.
3.  **Coupled eco-evolutionary persistence and evolutionary rescue**:
    integrating abundance $N(t)$, mean phenotype $\bar{z}(t)$, additive
    genetic variance $V_A(t)$, and inbreeding $F(t)$ under a moving
    optimum $\theta(t)$, and evaluating rescue against a matched Common
    Random Numbers (CRN) non-evolving counterfactual (`V_A = 0`).

``` julia
using EffectivePopulationSize
using LinearAlgebra: eigen, tr
using Plots
using Random: Xoshiro
include(joinpath("..", "_common.jl"))
```

## 1. Lande response and Hansen–Houle evolvability metrics

Consider three quantitative traits relevant to climate resilience —
thermal tolerance, drought tolerance, and reproductive phenology — with
a correlated positive-semidefinite additive genetic covariance matrix
$\mathbf{G}(E)$ and selection gradient $\boldsymbol{\beta}(E)$ under
warming:

``` julia
G_climate = [1.40  0.55 -0.25;
             0.55  0.90  0.30;
            -0.25  0.30  0.70]
beta_warm = [1.0, -0.5, 0.6]

spec_clim = GeneticCovarianceSpec(G_climate, beta_warm;
                                  trait_names=[:thermal, :drought, :phenology],
                                  environment=:warming)

dz = lande_response(spec_clim)
A_E = adaptive_variance(spec_clim)
e_val = evolvability(spec_clim)
c_val = conditional_evolvability(spec_clim)
a_val = autonomy(spec_clim)
i_val = integration(spec_clim)
r_val = respondability(spec_clim)
e_bar = mean_evolvability(spec_clim)
align = g_matrix_orientation(spec_clim)

md_table(["Quantitative-genetic metric", "Value", "Interpretation"],
         [["Adaptive variance `A(E) = beta' G beta`", A_E,
           "First-order log-fitness improvement along beta"],
          ["Unconstrained evolvability `e(beta)`", e_val,
           "Additive variance per unit selection gradient"],
          ["Conditional evolvability `c(beta)`", c_val,
           "Evolvability with orthogonal traits stabilised"],
          ["Autonomy `a(beta) = c / e`", a_val,
           "Fraction of evolvability unconstrained by correlations"],
          ["Integration `i(beta) = 1 - a`", i_val,
           "Constraint imposed by genetic covariances"],
          ["Respondability `r(beta)`", r_val,
           "Magnitude `norm(G beta) / norm(beta)` of response"],
          ["Mean evolvability `tr(G) / k`", e_bar,
           "Average evolvability across random directions"],
          ["Leading-axis alignment `cos(g_max, beta)`", align,
           "Alignment with genetic line of least resistance"],
          ["Lande response `Delta z_bar`", string(round.(dz; digits=3)),
           "`[thermal, drought, phenology]` shift per generation"]];
         digits=4)
```

| Quantitative-genetic metric | Value | Interpretation |
|:---|---:|---:|
| Adaptive variance `A(E) = beta' G beta` | 0.847 | First-order log-fitness improvement along beta |
| Unconstrained evolvability `e(beta)` | 0.5261 | Additive variance per unit selection gradient |
| Conditional evolvability `c(beta)` | 0.2747 | Evolvability with orthogonal traits stabilised |
| Autonomy `a(beta) = c / e` | 0.5222 | Fraction of evolvability unconstrained by correlations |
| Integration `i(beta) = 1 - a` | 0.4778 | Constraint imposed by genetic covariances |
| Respondability `r(beta)` | 0.7996 | Magnitude `norm(G beta) / norm(beta)` of response |
| Mean evolvability `tr(G) / k` | 1.0 | Average evolvability across random directions |
| Leading-axis alignment `cos(g_max, beta)` | 0.4369 | Alignment with genetic line of least resistance |
| Lande response `Delta z_bar` | \[0.975, 0.28, 0.02\] | `[thermal, drought, phenology]` shift per generation |

Notice the canonical Hansen–Houle ordering
$0 \le c(\boldsymbol{\beta}) \le e(\boldsymbol{\beta}) \le r(\boldsymbol{\beta})$
and $a(\boldsymbol{\beta}) + i(\boldsymbol{\beta}) = 1$: because warming
selection acts antagonistically to the positive genetic covariance
between thermal and drought tolerance, genetic integration substantially
reduces conditional evolvability below unconstrained evolvability.

## 2. Equal $\operatorname{tr}(\mathbf{G})$, contrasting orientation relative to selection

Two populations can possess identical total additive genetic variance
$\operatorname{tr}(\mathbf{G})$ (and identical average evolvability
$\bar{e}$) yet vastly different short-term adaptive capacity $A(E)$ in a
given environment $E$, simply because their genetic covariance ellipses
are oriented differently relative to $\boldsymbol{\beta}(E)$.

``` julia
R_rot(theta) = [cos(theta) -sin(theta); sin(theta) cos(theta)]
G_base = [1.8 0.0; 0.0 0.2]
beta_env = [1.0, 0.0]

orientations = [
    ("Aligned (0 deg)", 0.0),
    ("Oblique (45 deg)", pi / 4),
    ("Orthogonal (90 deg)", pi / 2),
]

ori_specs = [(lbl, GeneticCovarianceSpec(R_rot(th) * G_base * R_rot(th)', beta_env;
                                         environment=:warming))
             for (lbl, th) in orientations]

ori_rows = [
    [lbl, tr(sp.G), adaptive_variance(sp), evolvability(sp),
     conditional_evolvability(sp), autonomy(sp), g_matrix_orientation(sp),
     string(round.(lande_response(sp); digits=3))]
    for (lbl, sp) in ori_specs
]
md_table(["Population orientation", "`tr(G)`", "`A(E)`", "`e(beta)`", "`c(beta)`",
          "Autonomy", "Alignment", "Lande `Delta z`"],
         ori_rows; digits=3)
```

| Population orientation | `tr(G)` | `A(E)` | `e(beta)` | `c(beta)` | Autonomy | Alignment | Lande `Delta z` |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Aligned (0 deg) | 2.0 | 1.8 | 1.8 | 1.8 | 1.0 | 1.0 | \[1.8, 0.0\] |
| Oblique (45 deg) | 2.0 | 1.0 | 1.0 | 0.36 | 0.36 | 0.707 | \[1.0, 0.8\] |
| Orthogonal (90 deg) | 2.0 | 0.2 | 0.2 | 0.2 | 1.0 | 0.0 | \[0.2, 0.0\] |

All three populations have identical
$\operatorname{tr}(\mathbf{G}) = 2.0$, yet the aligned population
achieves nine times the adaptive variance ($A(E) = 1.8$ versus $0.2$)
and nine times the direct response along trait 1 compared with the
orthogonal population. In the oblique population, genetic covariance
also deflects the response vector off-axis into trait 2 (`[1.0, 0.8]`).

``` julia
phi = range(0, 2pi; length=120)
circle = [cos.(phi)'; sin.(phi)']
cols = [:forestgreen, :darkorange, :firebrick]

p_ell = plot(; aspect_ratio=:equal, xlims=(-1.6, 2.1), ylims=(-1.5, 1.5),
             xlabel="Trait 1 (selected axis)", ylabel="Trait 2 (correlated trait)",
             title="Equal tr(G) = 2.0: covariance ellipses and Lande responses")
for ((lbl, sp), col) in zip(ori_specs, cols)
    F = eigen(sp.G)
    axes_mat = F.vectors .* sqrt.(max.(0.0, F.values))'
    ell = axes_mat * circle
    plot!(p_ell, ell[1, :], ell[2, :]; label=lbl, color=col)
    r_vec = lande_response(sp)
    plot!(p_ell, [0.0, r_vec[1]], [0.0, r_vec[2]]; arrow=true, color=col,
          linestyle=:dash, label="")
end
plot!(p_ell, [0.0, 1.0], [0.0, 0.0]; arrow=true, color=:black, linewidth=3,
      label="Selection gradient beta(E)")
png_figure(p_ell)
```

![](03_adaptive_potential_and_evolutionary_rescue_files/figure-commonmark/cell-5-output-1.png)

## 3. Exploratory directional $N_{e,\mathrm{adapt}}(E)$, edge cases, and bootstrap CIs

An exploratory proposed extension (distinct from established
population-genetics standards) defines a directional variance-retention
effective size holding the environment $E$ and gradient
$\boldsymbol{\beta}(E)$ fixed across a neutral drift transition:

$$
N_{e,\mathrm{adapt}}(E) = \frac{A(E)}{2\left[A(E) - \mathbb{E}_{\mathrm{drift}}\!\left(A'(E)\right)\right]}.
$$

If drift shrinks $\mathbf{G}$ by a scalar factor,
$N_{e,\mathrm{adapt}}(E)$ collapses to trace-based $N_{e,AV}$ and adds
no directional information. Directional divergence arises only under
anisotropic mechanisms (for example, heterogeneous locus architectures
or substructure). Furthermore, three edge cases must be handled
explicitly rather than forcing a positive scalar:

- **$A(E) = 0$**: no standing variance along $\boldsymbol{\beta}(E)$
  $\implies$ `value = NaN`, `retention_rate = NaN`.
- **Zero drift loss** ($\mathbb{E}[A'(E)] = A(E)$): `value = Inf`,
  `retention_rate = 1.0`.
- **Expected variance increase** ($\mathbb{E}[A'(E)] > A(E)$): positive
  drift-loss effective size is inappropriate $\implies$ `value = NaN`
  while preserving the signed `retention_rate > 1`.

``` julia
G_a = ori_specs[1][2].G # [1.8 0.0; 0.0 0.2]
def_dir = DirectionalAdaptiveEffectiveSize(beta_env)

# 1. Isotropic scalar shrinkage (Ne = 50 -> retention = 0.99)
G_iso = 0.99 .* G_a
est_dir_iso = directional_adaptive_ne(G_a, G_iso, beta_env)
est_av_iso = additive_variance_ne(G_a, G_iso)

# 2. Anisotropic drift: selected axis decays 10x faster than orthogonal trait
G_aniso = [1.8 * (1.0 - 1.0 / 40.0) 0.0; 0.0 0.2 * (1.0 - 1.0 / 400.0)]
est_dir_aniso = directional_adaptive_ne(G_a, G_aniso, beta_env)
est_av_aniso = additive_variance_ne(G_a, G_aniso)

# 3. Edge cases: A(E)=0, zero drift, and variance increase
G_sing = [1.0 0.0; 0.0 0.0]
est_zero_A = directional_adaptive_ne(G_sing, G_sing, [0.0, 1.0])
est_no_drift = directional_adaptive_ne(G_a, G_a, beta_env)
est_increase = directional_adaptive_ne(G_a, 1.04 .* G_a, beta_env)

edge_rows = [
    ["Isotropic shrinkage (0.99 G)", est_dir_iso.value, est_dir_iso.retention_rate,
     est_av_iso.value],
    ["Anisotropic drift (fast loss on trait 1)", est_dir_aniso.value,
     est_dir_aniso.retention_rate, est_av_aniso.value],
    ["Edge case: A(E) = 0 (singular G)", est_zero_A.value, est_zero_A.retention_rate, NaN],
    ["Edge case: zero drift loss", est_no_drift.value, est_no_drift.retention_rate, Inf],
    ["Edge case: variance increase (1.04 G)", est_increase.value,
     est_increase.retention_rate, NaN],
]
md_table(["Transition case", "Directional N_{e,adapt}(E)", "Signed retention A'/A",
          "Total N_{e,AV}"], edge_rows; digits=4)
```

| Transition case | Directional N\_{e,adapt}(E) | Signed retention A’/A | Total N\_{e,AV} |
|:---|---:|---:|---:|
| Isotropic shrinkage (0.99 G) | 50.0 | 0.99 | 50.0 |
| Anisotropic drift (fast loss on trait 1) | 20.0 | 0.975 | 21.978 |
| Edge case: A(E) = 0 (singular G) | NaN | NaN | NaN |
| Edge case: zero drift loss | Inf | 1.0 | Inf |
| Edge case: variance increase (1.04 G) | NaN | 1.04 | NaN |

In empirical or simulation workflows, `adaptive_potential_summary`
reports $A(E)$, the signed retention ratio, and nonparametric bootstrap
confidence intervals across neutral post-drift replicates
(`drift_replicates`) together:

``` julia
rng_qg = Xoshiro(321)
# 80 anisotropic Monte Carlo neutral drift replicates
reps_mc = [
    begin
        f1 = clamp(1.0 - 1.0 / 60.0 + 0.008 * randn(rng_qg), 0.1, 1.2)
        f2 = clamp(1.0 - 1.0 / 300.0 + 0.005 * randn(rng_qg), 0.1, 1.2)
        [1.8 * f1 0.0; 0.0 0.2 * f2]
    end
    for _ in 1:80
]
spec_reps = GeneticCovarianceSpec(G_a, beta_env; environment=:heatwave,
                                  drift_replicates=reps_mc)
summ = adaptive_potential_summary(spec_reps; n_boot=1000, conf=0.95, rng=Xoshiro(19))

md_table(["Bootstrap summary (80 neutral replicates)", "Point estimate",
          "95% bootstrap lower", "95% bootstrap upper"],
         [["Standing adaptive variance A(E)", summ.adaptive_variance, nothing, nothing],
          ["Directional retention E[A'(E)] / A(E)", summ.retention_rate,
           summ.retention_ci[1], summ.retention_ci[2]],
          ["Exploratory directional N_{e,adapt}(E)", summ.ne_adapt.value,
           summ.ne_adapt_ci.lower, summ.ne_adapt_ci.upper],
          ["Total trace-based N_{e,AV}", summ.ne_av.value,
           summ.ne_av_ci.lower, summ.ne_av_ci.upper]];
         digits=4)
```

| Bootstrap summary (80 neutral replicates) | Point estimate | 95% bootstrap lower | 95% bootstrap upper |
|:---|---:|---:|---:|
| Standing adaptive variance A(E) | 1.8 | \- | \- |
| Directional retention E\[A’(E)\] / A(E) | 0.9826 | 0.9807 | 0.9845 |
| Exploratory directional N\_{e,adapt}(E) | 28.6909 | 25.8434 | 32.2715 |
| Total trace-based N\_{e,AV} | 31.1861 | 28.106 | 34.956 |

## 4. Coupled moving-optimum eco-evolutionary dynamics and extinction feedback

We now couple quantitative-genetic evolution to population growth under
a linearly moving environmental optimum $\theta(t) = \theta_0 + c t$
(`EcoEvoMovingOptimumModel`):

$$
\frac{dN}{dt} = N\left[r_{\max}\!\left(1 - \frac{N}{K}\right) - \frac{(\bar{z} - \theta(t))^2 + V_A + V_E}{2\omega^2} - B F\right],
\qquad
\frac{d\bar{z}}{dt} = \frac{V_A}{\omega^2 + V_P}(\theta(t) - \bar{z}),
$$

$$
\frac{dV_A}{dt} = V_M - \frac{V_A}{2 N_e(t)} + \mathcal{S}_A(t),
\qquad
\frac{dF}{dt} = \frac{1 - F}{2 N_e(t)}.
$$

With phenotypic variance $V_P = V_A + V_E$, both the deterministic ODE
and the discrete-time stochastic simulator use the same Gaussian-fitness
selection response $V_A / (\omega^2 + V_P)$ (Lande 1979; Bürger & Lynch
1995). Under constant $V_A$ ($K = \infty$, $N_e = \infty$, $V_M = 0$,
$B = 0$), `simulate_eco_evo` converges smoothly to the analytical
steady-state phenotypic lag $L^* = c(\omega^2 + V_P) / V_A$, long-term
growth rate $r^*$, and deterministic critical speed
$|c_{\text{crit}}| = \frac{V_A}{\omega^2 + V_P}\sqrt{2 r_{\max}\omega^2 - V_P}$.
Adding finite carrying capacity $K = 250$, proportional drift closure
$N_e(t) = 0.25 N(t)$, Bulmer stabilising-selection variance erosion, and
inbreeding depression ($B = 1.2$) then shows why the initial baseline
$c_{\text{crit}}(V_{A0})$ is an upper bound rather than a guarantee once
$V_A(t)$ erodes and inbreeding $F(t)$ builds up.

``` julia
# Benchmark: constant V_A, K = Inf
m_bench = EcoEvoMovingOptimumModel(; r_max=0.35, omega2=4.0, V_E=0.5, V_M=0.0,
                                   carrying_capacity=Inf, optimum_speed=0.10,
                                   N0=100.0, V_A0=0.5,
                                   ne_definition=FixedEffectiveSize(Inf),
                                   tspan=(0.0, 100.0))
tr_bench = simulate_eco_evo(m_bench; dt=0.05)
cs_bench = evaluate_resilience(CriticalSpeedResilience(), m_bench)

# Coupled finite-K models under moderate (c=0.14) vs. rapid (c=0.25) warming,
# contrasting zero vs. Bulmer selection variance and inbreeding depression
m_slow = EcoEvoMovingOptimumModel(; r_max=0.45, omega2=4.0, V_E=0.4, V_M=0.012,
                                  carrying_capacity=250.0, optimum_speed=0.14,
                                  N0=120.0, V_A0=0.6,
                                  ne_definition=ProportionalEffectiveSize(0.25),
                                  tspan=(0.0, 70.0))
m_bulmer = EcoEvoMovingOptimumModel(; r_max=0.45, omega2=4.0, V_E=0.4, V_M=0.012,
                                    carrying_capacity=250.0, optimum_speed=0.14,
                                    N0=120.0, V_A0=0.6,
                                    ne_definition=ProportionalEffectiveSize(0.25),
                                    selection_variance_fn=BulmerSelectionVariance(;
                                                                                  strength=0.25),
                                    lethal_equivalents=1.2, tspan=(0.0, 70.0))
m_fast = with_parameters(m_slow, (; optimum_speed=0.26))

tr_slow = simulate_eco_evo(m_slow; dt=0.05)
tr_bulmer = simulate_eco_evo(m_bulmer; dt=0.05)
tr_fast = simulate_eco_evo(m_fast; dt=0.05)

md_table(["Deterministic regime", "Speed c", "Initial c_crit", "Terminal c_crit",
          "Terminal lag", "Terminal N", "Terminal V_A", "Recovery debt"],
         [["Analytic benchmark (K=Inf, V_A const)", m_bench.optimum_speed, cs_bench.value,
           critical_speed(m_bench; V_A=tr_bench.V_A[end]), tr_bench.lag[end],
           tr_bench.final_abundance, tr_bench.V_A[end], tr_bench.recovery_debt],
          ["Coupled moderate warming (c=0.14)", m_slow.optimum_speed, critical_speed(m_slow),
           critical_speed(m_slow; V_A=tr_slow.V_A[end]), tr_slow.lag[end],
           tr_slow.final_abundance, tr_slow.V_A[end], tr_slow.recovery_debt],
          ["Coupled + Bulmer + inbreeding (B=1.2)", m_bulmer.optimum_speed,
           critical_speed(m_bulmer), critical_speed(m_bulmer; V_A=tr_bulmer.V_A[end]),
           tr_bulmer.lag[end], tr_bulmer.final_abundance, tr_bulmer.V_A[end],
           tr_bulmer.recovery_debt],
          ["Coupled rapid warming (c=0.26)", m_fast.optimum_speed, critical_speed(m_fast),
           critical_speed(m_fast; V_A=tr_fast.V_A[end]), tr_fast.lag[end],
           tr_fast.final_abundance, tr_fast.V_A[end], tr_fast.recovery_debt]];
         digits=3)
```

| Deterministic regime | Speed c | Initial c_crit | Terminal c_crit | Terminal lag | Terminal N | Terminal V_A | Recovery debt |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Analytic benchmark (K=Inf, V_A const) | 0.1 | 0.134 | 0.134 | 1.0 | 1.4361429833e7 | 0.5 | 0.0 |
| Coupled moderate warming (c=0.14) | 0.14 | 0.193 | 0.195 | 1.137 | 91.555 | 0.608 | 1077.391 |
| Coupled + Bulmer + inbreeding (B=1.2) | 0.14 | 0.193 | 0.005 | 7.55 | 0.0 | 0.012 | 6738.771 |
| Coupled rapid warming (c=0.26) | 0.26 | 0.193 | 0.005 | 13.302 | 0.0 | 0.012 | 6704.291 |

Notice the crucial distinction between the initial analytical threshold
and the realised coupled dynamics: `critical_speed(model)` evaluates the
constant-$V_A$, zero-inbreeding formula at initial $V_{A0} = 0.6$,
giving $c_{\text{crit}} =$ 0.193. Without Bulmer erosion or inbreeding
load, `c = 0.14` stays safely below that threshold and persists at
$N \approx$ 91.6. Once Bulmer variance erosion and inbreeding depression
($B = 1.2$) are active, however, $V_A(t)$ shrinks from `0.6` to 0.012
(driving the instantaneous critical speed down to 0.005) while
inbreeding load erodes growth, causing collapse even at `c = 0.14`.

``` julia
p1 = plot(tr_slow.t, tr_slow.N; label="Moderate (c=0.14)", color=:forestgreen,
          xlabel="Generation", ylabel="Census N(t)", title="Abundance")
plot!(p1, tr_bulmer.t, tr_bulmer.N; label="+ Bulmer & B=1.2", color=:darkorange)
plot!(p1, tr_fast.t, tr_fast.N; label="Rapid (c=0.26)", color=:crimson)

p2 = plot(tr_slow.t, tr_slow.lag; label="", color=:forestgreen,
          xlabel="Generation", ylabel="Lag theta(t) - z_bar(t)", title="Phenotypic lag")
plot!(p2, tr_bulmer.t, tr_bulmer.lag; label="", color=:darkorange)
plot!(p2, tr_fast.t, tr_fast.lag; label="", color=:crimson)

p3 = plot(tr_slow.t, tr_slow.V_A; label="", color=:forestgreen,
          xlabel="Generation", ylabel="Additive variance V_A(t)", title="Adaptive variance")
plot!(p3, tr_bulmer.t, tr_bulmer.V_A; label="", color=:darkorange)
plot!(p3, tr_fast.t, tr_fast.V_A; label="", color=:crimson)

p4 = plot(tr_slow.t, tr_slow.F; label="", color=:forestgreen,
          xlabel="Generation", ylabel="Inbreeding F(t)", title="Inbreeding accumulation")
plot!(p4, tr_bulmer.t, tr_bulmer.F; label="", color=:darkorange)
plot!(p4, tr_fast.t, tr_fast.F; label="", color=:crimson)

png_figure(plot(p1, p2, p3, p4; layout=(2, 2), size=(840, 560)))
```

![](03_adaptive_potential_and_evolutionary_rescue_files/figure-commonmark/cell-9-output-1.png)

## 5. Stochastic evolutionary rescue vs. CRN non-evolving counterfactual

Deterministic ODEs cannot estimate genuine extinction probability in
finite populations. `simulate_stochastic_rescue` runs
discrete-generation individual-level birth–death and Wright–Fisher
variance-drift replicates paired via Common Random Numbers (CRN) against
an identical non-evolving counterfactual (`V_A = 0` for evolutionary
response, matched initial variance load $V_{P0} = V_{A0} + V_E$). This
isolates *attributable evolutionary rescue*: replicates that persist
solely because heritable adaptation tracks the shifting optimum.

``` julia
m_rescue = EcoEvoMovingOptimumModel(; r_max=0.45, omega2=4.0, V_E=0.4, V_M=0.012,
                                    carrying_capacity=250.0, optimum_speed=0.18,
                                    N0=120.0, V_A0=0.6,
                                    ne_definition=ProportionalEffectiveSize(0.30),
                                    env_sd=0.08, tspan=(0.0, 60.0))

sres = simulate_stochastic_rescue(m_rescue; n_reps=250, horizon=60,
                                  extinction_threshold=1.0, rng=Xoshiro(42))

# Evaluate all four pluggable EcologicalInterfaces resilience endpoints
cs_est = evaluate_resilience(CriticalSpeedResilience(), m_rescue)
pers_est = evaluate_resilience(PersistenceResilience(; horizon=60.0, threshold=1.0),
                               m_rescue; n_reps=250, rng=Xoshiro(42))
er_est = evaluate_resilience(EvolutionaryRescueResilience(; horizon=60.0, threshold=1.0),
                             m_rescue; n_reps=250, rng=Xoshiro(42))
rd_est = evaluate_resilience(RecoveryDebtResilience(; horizon=60.0, normalized=true),
                             sres)

md_table(["Pluggable resilience endpoint", "Evolving", "Non-evolving counterfactual",
          "Key diagnostic"],
         [["CriticalSpeedResilience", cs_est.value, 0.0,
           "sustainable = $(cs_est.metadata.sustainable)"],
          ["PersistenceResilience (H = 60)", pers_est.value, pers_est.counterfactual,
           "net benefit = $(round(pers_est.metadata.net_rescue_benefit; digits=3))"],
          ["EvolutionaryRescueResilience (H = 60)", er_est.value, er_est.counterfactual,
           "attributable rescue = $(round(er_est.metadata.evolutionary_rescue_prob; digits=3))"],
          ["RecoveryDebtResilience (normalised)", rd_est.value, rd_est.counterfactual,
           "debt saved = $(round(rd_est.metadata.debt_saved; digits=3))"]];
         digits=3)
```

| Pluggable resilience endpoint | Evolving | Non-evolving counterfactual | Key diagnostic |
|:---|---:|---:|---:|
| CriticalSpeedResilience | 0.193 | 0.0 | sustainable = true |
| PersistenceResilience (H = 60) | 0.676 | 0.0 | net benefit = 0.676 |
| EvolutionaryRescueResilience (H = 60) | 0.676 | 0.0 | attributable rescue = 0.676 |
| RecoveryDebtResilience (normalised) | 0.0 | 0.764 | debt saved = 0.764 |

At `c = 0.18`, the aligned deterministic critical speed is 0.193
(`sustainable = true`, just above `0.18`), and evolution lifts
60-generation persistence from 0.0 (non-evolving counterfactual) to
0.676 — though roughly 32.0% of evolving replicates still go extinct
from finite-population drift and environmental noise because `c = 0.18`
lies close to the threshold.

``` julia
p_crn = plot(sres.times, sres.mean_abundance; label="Evolving (V_A0 = 0.6)",
             color=:forestgreen, xlabel="Generation", ylabel="Mean census abundance N(t)",
             title="Stochastic evolutionary rescue vs. CRN counterfactual (c = 0.18)")
plot!(p_crn, sres.times, sres.counterfactual_mean_abundance;
      label="Non-evolving counterfactual (V_A = 0)", linestyle=:dash, color=:crimson)

speeds = [0.06, 0.10, 0.14, 0.18, 0.22, 0.26, 0.30]
p_evo_s = Float64[]
p_cf_s = Float64[]
p_resc_s = Float64[]
for spd in speeds
    r_s = simulate_stochastic_rescue(with_parameters(m_rescue, (; optimum_speed=spd));
                                     n_reps=150, horizon=60, rng=Xoshiro(99))
    push!(p_evo_s, r_s.persistence_prob)
    push!(p_cf_s, r_s.counterfactual_persistence_prob)
    push!(p_resc_s, r_s.evolutionary_rescue_prob)
end

p_spd = plot(speeds, p_evo_s; marker=:circle, color=:forestgreen,
             label="Evolving persistence", xlabel="Optimum shift speed c",
             ylabel="Probability (H = 60 gen)", title="Persistence & rescue across warming rates",
             ylims=(-0.02, 1.05))
plot!(p_spd, speeds, p_cf_s; marker=:square, linestyle=:dash, color=:crimson,
      label="Counterfactual persistence")
plot!(p_spd, speeds, p_resc_s; marker=:utriangle, linestyle=:dot, color=:navy,
      label="Attributable rescue")
vline!(p_spd, [critical_speed(m_rescue)]; linestyle=:dashdot, color=:grey,
       label="Deterministic c_crit")

png_figure(plot(p_crn, p_spd; layout=(1, 2), size=(860, 370)))
```

![](03_adaptive_potential_and_evolutionary_rescue_files/figure-commonmark/cell-11-output-1.png)

Finally, because `EcoEvoMovingOptimumModel` implements `apply_action`,
we can directly compare typed conservation interventions under stressful
warming ($c = 0.20$) in terms of persistence probability, evolutionary
rescue, and normalised recovery debt — keeping the decision endpoint
firmly anchored in persistence and recovery rather than maximising $N_e$
in isolation:

``` julia
m_stress = with_parameters(m_rescue, (; optimum_speed=0.20, N0=100.0, F0=0.05,
                                      lethal_equivalents=0.5))

actions = [
    ("No intervention", no_intervention),
    ("Habitat enhancement (`+r_max`, `1.5x K`)",
     HabitatEnhancement(; r_max_delta=0.10, K_multiplier=1.5, cost=12.0)),
    ("Assisted gene flow (`+V_A`, `-50% F_0`)",
     AssistedGeneFlowAction(; V_A_boost=0.35, F_reduction=0.5, N0_boost=15.0, cost=15.0)),
    ("Corridor connectivity (`1.8x rho`, `+V_M`)",
     CorridorConnectivityAction(; rho_multiplier=1.8, V_M_boost=0.012, cost=10.0)),
]

act_rows = []
for (lbl, act) in actions
    m_a = apply_action(m_stress, act)
    r_a = simulate_stochastic_rescue(m_a; n_reps=200, horizon=60, rng=Xoshiro(123))
    rd_a = evaluate_resilience(RecoveryDebtResilience(; horizon=60.0, normalized=true), r_a)
    push!(act_rows, [lbl, critical_speed(m_a), r_a.persistence_prob,
                     r_a.evolutionary_rescue_prob, rd_a.value, m_a.action_cost])
end
md_table(["Management action (`c = 0.20`, `N_0 = 100`)", "`c_crit`", "`P(persist)`",
          "`P(rescue)`", "Normalised debt", "Action cost"], act_rows; digits=3)
```

| Management action (`c = 0.20`, `N_0 = 100`) | `c_crit` | `P(persist)` | `P(rescue)` | Normalised debt | Action cost |
|:---|---:|---:|---:|---:|---:|
| No intervention | 0.193 | 0.05 | 0.05 | 0.463 | 0.0 |
| Habitat enhancement (`+r_max`, `1.5x K`) | 0.221 | 0.66 | 0.66 | 0.0 | 12.0 |
| Assisted gene flow (`+V_A`, `-50% F_0`) | 0.266 | 0.19 | 0.19 | 0.318 | 15.0 |
| Corridor connectivity (`1.8x rho`, `+V_M`) | 0.193 | 0.58 | 0.58 | 0.093 | 10.0 |

Notice the important trade-off revealed by evaluating every action on
stochastic persistence rather than initial $c_{\text{crit}}$ alone:
assisted gene flow produces the highest initial deterministic critical
speed ($c_{\text{crit}} =$ 0.266) by injecting a one-time pulse of
$V_{A0}$ and cutting initial inbreeding $F_0$ in half, yet it achieves
the lowest 60-generation stochastic persistence among the three active
interventions (0.19, compared with 0.66 for habitat enhancement and 0.58
for corridor connectivity). Because a single $V_{A0}$ pulse increases
immediate standing variance load $V_P / (2\omega^2)$ and is subsequently
eroded by drift in a small population ($K = 250$), sustained demographic
buffering (higher $r_{\max}$ and $K$ under habitat enhancement) or
ongoing replenishment of effective size and mutational input (higher
$\rho$ and $V_M$ under corridor connectivity) outperforms a one-off
genetic injection over 60 generations.

## Next steps

- Return to [Pluggable effective population size estimators and
  provenance](../01_pluggable_ne_estimators/01_pluggable_ne_estimators.md)
  or [Bottlenecks, spatial structure, and overlapping-generation
  effective
  size](../02_bottlenecks_and_metapopulation_ne/02_bottlenecks_and_metapopulation_ne.md)
  to connect empirical $N_e$ estimates and life-history models directly
  into these eco-evolutionary resilience endpoints.
