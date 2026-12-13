# Bottlenecks, spatial structure, and overlapping-generation effective size
Simon Frost

- [Beyond constant, panmictic, discrete
  generations](#beyond-constant-panmictic-discrete-generations)
- [1. Idealised neutral variance-retention benchmark
  table](#1-idealised-neutral-variance-retention-benchmark-table)
- [2. Exact $Q_T$ bottleneck recurrence vs. harmonic mean and calendar
  time](#2-exact-q_t-bottleneck-recurrence-vs-harmonic-mean-and-calendar-time)
- [3. Spatial structure: local vs. global eigenvalue $N_e$ and
  source–sink
  asymmetry](#3-spatial-structure-local-vs-global-eigenvalue-n_e-and-sourcesink-asymmetry)
- [4. Overlapping-generation demographic $N_e$ via
  `MatrixProjectionModels`](#4-overlapping-generation-demographic-n_e-via-matrixprojectionmodels)
- [Next steps](#next-steps)

## Beyond constant, panmictic, discrete generations

**Question:** How quickly does a population lose genetic diversity when
its numbers pass through a bottleneck, split across connected habitat
patches, or span overlapping generations?

Real conservation populations break all three idealised Wright–Fisher
assumptions: abundance dips through bottlenecks, individuals live in
subdivided patches linked by unequal dispersal, and long-lived species
breed across multiple ages or stages.

**Key terms used in this tutorial:**

- **Cumulative neutral variance retention ($Q_T$)**: the fraction of
  initial neutral additive genetic variance (or heterozygosity) expected
  to remain after $T$ generations of drift,
  $Q_T = \prod_t (1 - 1 / (2 N_e(t)))$.
- **Reproductive values ($v_i$)**: the long-term relative genetic
  contribution of each patch (or age/stage class) to future generations,
  given by the left eigenvector $v^\top M = v^\top$ of the backward
  migration matrix $M$.
- **Eigenvalue effective size ($N_{e,\lambda}$)**: the asymptotic global
  effective size of a subdivided population set by the leading non-unit
  eigenvalue $\lambda_{\max}$ of its non-identity-by-descent transition
  matrix (Hössjer, Laikre & Ryman 2016).
- **Quasi-stationary $F_{ST}$**: the equilibrium proportion of total
  genetic variance found *between* subpopulations rather than within
  them ($1 - H_S / H_T$) as the metapopulation drifts.
- **Cohort lifetime reproductive success (LRS)**: the total number of
  offspring produced over an individual’s entire life in a stage- or
  age-structured life cycle, whose mean and variance ($V_k$) determine
  overlapping-generation demographic $N_e$.

This tutorial shows how `EffectivePopulationSize.jl` analyses each
departure:

1.  Exact multi-generation neutral variance retention $Q_T$ versus the
    classical harmonic-mean approximation and calendar-time generation
    scaling (`bottleneck_ne`, `bottleneck_calendar_retention`).
2.  Local versus global Hössjer–Laikre–Ryman (2016) transition-matrix
    `eigenvalue_ne` and Whitlock–Barton (1997) `metapopulation_ne` on
    island, isolated, and asymmetric source–sink topologies.
3.  Exact overlapping-generation cohort demographic $N_e$ via the
    `MatrixProjectionModels.jl` weak-dependency bridge
    (`EffectivePopulationSizeMPMExt`: `demographic_ne_from_mpm` and
    `DemographicEffectiveSize`).

``` julia
using EffectivePopulationSize
using LinearAlgebra: I
using MatrixProjectionModels: MPMProblem, MatrixProjectionModel
using Plots
include(joinpath("..", "_common.jl"))
```

## 1. Idealised neutral variance-retention benchmark table

Under a simplified neutral additive model with fixed allelic effects,
random mating, and no mutation, migration, or selection, expected
additive genetic variance decays geometrically with constant diploid
effective size $N_e$ as:

$$
\frac{V_A(T)}{V_A(0)} = \left(1 - \frac{1}{2 N_e}\right)^T.
$$

Reproducing the classic 100- and 500-generation reference table via
`bottleneck_calendar_retention` highlights how steeply drift erodes
standing variation when $N_e \lesssim 100$:

``` julia
ref_nes = [50, 100, 500, 1000]
rows_sec31 = [
    [ne,
     "$(round(100 * bottleneck_calendar_retention(ne, 100.0).retention; sigdigits=3))%",
     "$(round(100 * bottleneck_calendar_retention(ne, 500.0).retention; sigdigits=3))%",
     round(100 * bottleneck_calendar_retention(ne, 100.0).inbreeding_increase; sigdigits=3)]
    for ne in ref_nes
]
md_table(["Effective size N_e", "Remaining variance (100 gen)",
          "Remaining variance (500 gen)", "Inbreeding gain Delta F (100 gen, %)"],
         rows_sec31; digits=3)
```

| Effective size N_e | Remaining variance (100 gen) | Remaining variance (500 gen) | Inbreeding gain Delta F (100 gen, %) |
|:---|---:|---:|---:|
| 50 | 36.6% | 0.657% | 63.4 |
| 100 | 60.6% | 8.16% | 39.4 |
| 500 | 90.5% | 60.6% | 9.52 |
| 1000 | 95.1% | 77.9% | 4.88 |

These values are theoretical neutral expectations, not forecasts for a
real population where mutation, selection, migration, and linkage
disequilibrium operate concurrently.

``` julia
ts_gen = 0:5:500
p_decay = plot(; xlabel="Elapsed generations T",
               ylabel="Retained neutral variance V_A(T) / V_A(0)",
               title="Idealised neutral variance retention across constant N_e",
               ylims=(0, 1.02))
for ne in ref_nes
    q = [bottleneck_calendar_retention(ne, Float64(t)).retention for t in ts_gen]
    plot!(p_decay, ts_gen, q; label="N_e = $ne")
end
png_figure(p_decay)
```

![](02_bottlenecks_and_metapopulation_ne_files/figure-commonmark/cell-4-output-1.png)

## 2. Exact $Q_T$ bottleneck recurrence vs. harmonic mean and calendar time

For a time-varying per-generation effective size trajectory
$N_e(0), \dots, N_e(T-1)$ under independent neutral drift increments,
cumulative variance retention is

$$
Q_T = \prod_{t=0}^{T-1}\left(1 - \frac{1}{2 N_e(t)}\right), \qquad
N_e^{(T)} = \frac{1}{2\left(1 - Q_T^{1/T}\right)}.
$$

When every $N_e(t)$ is large, $N_e^{(T)}$ is closely approximated by the
harmonic mean $\left(\frac{1}{T} \sum_t N_e(t)^{-1}\right)^{-1}$. During
short, severe bottlenecks, however, the Taylor approximation
$\ln(1 - x) \approx -x$ underestimates single-generation drift loss,
causing the harmonic mean to overestimate the true equivalent effective
size.

``` julia
scenarios = [
    ("Constant N_e = 500", fill(500.0, 20)),
    ("Moderate dip (N_e = 50 for 2 gen)", vcat(fill(500.0, 4), [50.0, 50.0], fill(500.0, 14))),
    ("Severe bottleneck (N_e = 5 for 2 gen)", vcat(fill(500.0, 4), [5.0, 5.0], fill(500.0, 14))),
    ("Extreme founder event (N_e = 2 for 2 gen)", vcat(fill(500.0, 4), [2.0, 2.0], fill(500.0, 14))),
]

bot_results = [(name, bottleneck_ne(seq; generation_length=4.0)) for (name, seq) in scenarios]
bot_rows = [
    [name, r.arithmetic_mean, r.exact_estimate.value, r.harmonic_estimate.value,
     100.0 * r.relative_harmonic_error, 100.0 * r.cumulative_retention]
    for (name, r) in bot_results
]
md_table(["Scenario (T = 20 gen)", "Arithmetic mean", "Exact N_e^(T)",
          "Harmonic mean", "Harmonic bias (%)", "Q_20 retained (%)"],
         bot_rows; digits=2)
```

| Scenario (T = 20 gen) | Arithmetic mean | Exact N_e^(T) | Harmonic mean | Harmonic bias (%) | Q_20 retained (%) |
|:---|---:|---:|---:|---:|---:|
| Constant N_e = 500 | 500 | 500 | 500 | 0 | 98.02 |
| Moderate dip (N_e = 50 for 2 gen) | 455 | 262.65 | 263.16 | 0.19 | 96.26 |
| Severe bottleneck (N_e = 5 for 2 gen) | 450.5 | 43.97 | 45.87 | 4.32 | 79.55 |
| Extreme founder event (N_e = 2 for 2 gen) | 450.2 | 17.1 | 19.31 | 12.87 | 55.25 |

Even when 18 of 20 generations have $N_e = 500$ (arithmetic mean
$> 450$), a two-generation bottleneck of $N_e = 2$ collapses the exact
equivalent size to $N_e^{(20)} \approx 17.1$ and causes the harmonic
mean to overestimate $N_e^{(20)}$ by nearly 13%.

``` julia
p_bot = plot(; xlabel="Generation t", ylabel="Cumulative neutral retention Q_t",
             title="Impact of two-generation bottlenecks amidst N_e = 500",
             ylims=(0.45, 1.02))
for (name, r) in bot_results
    plot!(p_bot, 0:r.total_generations, r.retention_trajectory; label=name)
end
png_figure(p_bot)
```

![](02_bottlenecks_and_metapopulation_ne_files/figure-commonmark/cell-6-output-1.png)

Generation length $G$ converts generational drift onto calendar time:
over 100 calendar years, a constant effective size of $N_e = 50$ implies
radically different genetic erosion for an annual plant ($G = 1$ yr), a
medium-lived vertebrate ($G = 5$ yr), and a long-lived cetacean
($G = 27.85$ yr):

``` julia
life_histories = [("Annual herb (G = 1 yr)", 1.0),
                  ("Medium-lived mammal (G = 5 yr)", 5.0),
                  ("Long-lived turtle (G = 15 yr)", 15.0),
                  ("Killer whale (G = 27.85 yr)", 27.85)]
cal_rows = []
for (lbl, G) in life_histories
    c = bottleneck_calendar_retention(50.0, 100.0; generation_length=G)
    push!(cal_rows, [lbl, c.generations, 100.0 * c.retention,
                     100.0 * c.inbreeding_increase, 100.0 * c.annual_decay_rate])
end
md_table(["Life history (N_e = 50, 100 calendar years)", "Elapsed generations",
          "Retained variance (%)", "Inbreeding gain (%)", "Annual decay (%/yr)"],
         cal_rows; digits=3)
```

| Life history (N_e = 50, 100 calendar years) | Elapsed generations | Retained variance (%) | Inbreeding gain (%) | Annual decay (%/yr) |
|:---|---:|---:|---:|---:|
| Annual herb (G = 1 yr) | 100.0 | 36.603 | 63.397 | 1.0 |
| Medium-lived mammal (G = 5 yr) | 20.0 | 81.791 | 18.209 | 0.201 |
| Long-lived turtle (G = 15 yr) | 6.667 | 93.519 | 6.481 | 0.067 |
| Killer whale (G = 27.85 yr) | 3.591 | 96.456 | 3.544 | 0.036 |

## 3. Spatial structure: local vs. global eigenvalue $N_e$ and source–sink asymmetry

In a geographically subdivided population, a single global effective
size can obscure local genetic erosion and vice versa.
`StructuredPopulationSpec` defines deme census sizes $N_i$, a
row-stochastic backward migration matrix $M$, and local deme effective
sizes $N_{e,i}$. `ibd_transition_matrix` constructs the exact
$d(d+1)/2 \times d(d+1)/2$ non-IBD transition matrix whose leading
eigenvalue $\lambda_{\max}$ yields the Hössjer, Laikre & Ryman (2016)
asymptotic global eigenvalue effective size
$N_{e,\lambda} = 1 / [2(1 - \lambda_{\max})]$. `metapopulation_ne` pairs
this exact global size with local-scope `eigenvalue_ne`,
quasi-stationary $F_{ST} = 1 - H_S / H_T$, deme reproductive values
$v^\top M = v^\top$, Whitlock & Barton’s (1997) strong-migration closure
$N_{e,\mathrm{WB}} = (\sum_i v_i^2 / N_{e,i})^{-1}$, and
Wright–Maruyama’s $(\sum_i N_{e,i}) / (1 - F_{ST})$.

``` julia
# Four 3-deme metapopulation topologies
M_pan = [0.50 0.25 0.25;
         0.25 0.50 0.25;
         0.25 0.25 0.50]
M_weak = [0.98 0.01 0.01;
          0.01 0.98 0.01;
          0.01 0.01 0.98]
M_iso = Matrix{Float64}(I, 3, 3)
# Asymmetric source-sink: deme 1 is a small source (N=25, Ne=20) feeding large sinks (N=150, 200)
M_ss = [0.95 0.03 0.02;
        0.22 0.73 0.05;
        0.18 0.07 0.75]

topos = [
    ("Symmetric island (strong m = 0.25)",
     StructuredPopulationSpec([100.0, 100.0, 100.0], M_pan)),
    ("Symmetric island (weak m = 0.01)",
     StructuredPopulationSpec([100.0, 100.0, 100.0], M_weak)),
    ("Isolated demes (m = 0)",
     StructuredPopulationSpec([100.0, 100.0, 100.0], M_iso)),
    ("Asymmetric source-sink (N = [25, 150, 200])",
     StructuredPopulationSpec([25.0, 150.0, 200.0], M_ss; local_ne=[20.0, 90.0, 120.0])),
]

mp_rows = []
for (name, sp) in topos
    mp = metapopulation_ne(sp)
    push!(mp_rows, [name, sum(sp.local_ne), mp.local_eigenvalue_ne.value,
                    mp.global_eigenvalue_ne.value, mp.whitlock_barton_ne,
                    mp.wright_island_ne, mp.fst])
end
md_table(["Topology", "Sum local N_e", "Local scope N_e", "Global HLR N_{e,lambda}",
          "Whitlock-Barton N_e", "Wright-Maruyama N_e", "Quasi-stat F_ST"],
         mp_rows; digits=2)
```

| Topology | Sum local N_e | Local scope N_e | Global HLR N\_{e,lambda} | Whitlock-Barton N_e | Wright-Maruyama N_e | Quasi-stat F_ST |
|:---|---:|---:|---:|---:|---:|---:|
| Symmetric island (strong m = 0.25) | 300 | 100 | 300.07 | 300 | 300.07 | 0 |
| Symmetric island (weak m = 0.01) | 300 | 100 | 316.36 | 300 | 316.36 | 0.05 |
| Isolated demes (m = 0) | 300 | 100 | Inf | 300 | Inf | 1 |
| Asymmetric source-sink (N = \[25, 150, 200\]) | 230 | 81.82 | 31.69 | 30.9 | 230.97 | 0 |

Notice the striking contrast between the symmetric island and
source–sink topologies:

- Under **weak symmetric island migration** ($m = 0.01$ per neighbour,
  total immigration $2m = 0.02$), between-deme differentiation
  ($F_{ST} \approx 0.05$) inflates global asymptotic
  $N_{e,\lambda} \approx 316.4 > \sum N_{e,i} = 300$, even though every
  local deme still experiences drift at rate $N_{e,\text{local}} = 100$.
- Under **complete isolation** ($m = 0$), global
  $N_{e,\lambda} = \infty$ because alternate alleles can fix in separate
  demes, masking severe within-deme drift ($N_{e,\text{local}} = 100$).
- Under **asymmetric source–sink dispersal**, the small source deme
  carries dominant reproductive value, pulling the global asymptotic
  $N_{e,\lambda}$ and Whitlock–Barton $N_e$ dramatically *below* the sum
  of local effective sizes ($\sum N_{e,i} = 230$).

``` julia
m_grid = 10 .^ range(-3.5, -0.6; length=30)
ne_glob_grid = Float64[]
ne_loc_grid = Float64[]
fst_grid = Float64[]
for m in m_grid
    M = [1.0 - 2m m m; m 1.0 - 2m m; m m 1.0 - 2m]
    mp = metapopulation_ne(StructuredPopulationSpec([100.0, 100.0, 100.0], M))
    push!(ne_glob_grid, mp.global_eigenvalue_ne.value)
    push!(ne_loc_grid, mp.local_eigenvalue_ne.value)
    push!(fst_grid, mp.fst)
end

p_m1 = plot(m_grid, ne_glob_grid; xscale=:log10, yscale=:log10,
            label="Global HLR N_{e,lambda}", color=:navy,
            xlabel="Pairwise backward migration rate m", ylabel="Effective size (log scale)",
            title="Symmetric 3-deme island: global vs. local N_e")
plot!(p_m1, m_grid, ne_loc_grid; linestyle=:dash, color=:darkorange,
      label="Local scope N_e (100)")
hline!(p_m1, [300.0]; linestyle=:dot, color=:grey, label="Sum of deme sizes (300)")

p_m2 = plot(m_grid, fst_grid; xscale=:log10, label="Quasi-stationary F_ST",
            color=:firebrick, xlabel="Pairwise backward migration rate m",
            ylabel="F_ST", title="Genetic differentiation across migration rates",
            ylims=(0, 1))
png_figure(plot(p_m1, p_m2; layout=(1, 2), size=(820, 360)))
```

![](02_bottlenecks_and_metapopulation_ne_files/figure-commonmark/cell-9-output-1.png)

We can also verify explicit scope provenance on the
`EigenvalueEffectiveSize` pluggable dispatch:

``` julia
sp_ss = topos[4][2]
est_glob = effective_size(EigenvalueEffectiveSize(), sp_ss; scope=:global)
est_loc = effective_size(EigenvalueEffectiveSize(), sp_ss; scope=:local)
md_table(["Dispatch call", "Value", "Retention rate", "Scope", "Timescale", "Source"],
         [["`effective_size(EigenvalueEffectiveSize(), sp_ss; scope=:global)`",
           est_glob.value, est_glob.retention_rate, est_glob.scope,
           est_glob.timescale, est_glob.source],
          ["`effective_size(EigenvalueEffectiveSize(), sp_ss; scope=:local)`",
           est_loc.value, est_loc.retention_rate, est_loc.scope,
           est_loc.timescale, est_loc.source]];
         digits=4)
```

| Dispatch call | Value | Retention rate | Scope | Timescale | Source |
|:---|---:|---:|---:|---:|---:|
| `effective_size(EigenvalueEffectiveSize(), sp_ss; scope=:global)` | 31.6852 | 0.9842 | `global` | `multi_generation` | `analytical` |
| `effective_size(EigenvalueEffectiveSize(), sp_ss; scope=:local)` | 81.8182 | 0.9939 | `local` | `multi_generation` | `analytical` |

## 4. Overlapping-generation demographic $N_e$ via `MatrixProjectionModels`

When `MatrixProjectionModels.jl` is loaded,
`EffectivePopulationSizeMPMExt` activates `demographic_ne_from_mpm` and
extends `effective_size(::DemographicEffectiveSize, mpm; N)` to compute
exact Markov-chain cohort lifetime reproductive success (LRS) moments
(Caswell 2011), cohort generation time $T_{\text{cohort}}$,
Bienvenu–Legendre generation time $T_{\text{BL}}$, lifetime gametic
variance $V_k$, and Hill (1972) / Waples, Do & Chopelet (2011)
demographic effective population size.

We compare four life histories scaled to total census size $N = 250$:

1.  **Semelparous annual** ($U = [0], F = [1]$): exact benchmark
    $T_{\text{cohort}} = 1$, $V_k = 2$, $N_e / N = 1$.
2.  **Constant-survival iteroparous** ($U = [0.6], F = [0.4]$): exact
    Felsenstein (1971) / Hill (1972) benchmark
    $N_e / N = 1 / (1 + s) = 0.625$.
3.  **Three-stage Lefkovitch vertebrate** (juvenile, subadult, adult),
    evaluated under both balanced and skewed breeding parameters.
4.  **Resident killer whale (*Orcinus orca*)** (Brault & Caswell 1993):
    four-stage matrix including a long post-reproductive stage
    (`yearling`, `juvenile`, `mature`, `postreprod`).

``` julia
mpm_semel = MatrixProjectionModel(reshape([0.0], 1, 1), reshape([1.0], 1, 1))
mpm_iter = MatrixProjectionModel(reshape([0.6], 1, 1), reshape([0.4], 1, 1))

U_lef = [0.1 0.0 0.0;
         0.4 0.5 0.0;
         0.0 0.3 0.7]
F_lef = [0.0 0.5 2.0;
         0.0 0.0 0.0;
         0.0 0.0 0.0]
mpm_lef = MatrixProjectionModel(U_lef, F_lef)

# Brault & Caswell (1993) resident killer whale (yearling, juvenile, mature, postreprod)
U_whale = [0.0000 0.0000 0.0000 0.0000;
           0.9775 0.9111 0.0000 0.0000;
           0.0000 0.0736 0.9534 0.0000;
           0.0000 0.0000 0.0452 0.9804]
F_whale = [0.0000 0.0043 0.1132 0.0000;
           0.0000 0.0000 0.0000 0.0000;
           0.0000 0.0000 0.0000 0.0000;
           0.0000 0.0000 0.0000 0.0000]
mpm_whale = MatrixProjectionModel(U_whale, F_whale)

N_ref = 250.0
r_semel = demographic_ne_from_mpm(mpm_semel; N=N_ref)
r_iter = demographic_ne_from_mpm(mpm_iter; N=N_ref)
r_lef_bal = demographic_ne_from_mpm(mpm_lef; N=N_ref)
r_lef_skew = demographic_ne_from_mpm(mpm_lef; N=N_ref, sex_ratio=0.35,
                                     offspring_variance_ratio=2.2)
r_whale = demographic_ne_from_mpm(mpm_whale; N=N_ref)

# Confirm identical pluggable dispatch on MPMProblem
prob_whale = MPMProblem(mpm_whale, fill(N_ref / 4, 4), (0, 50))
est_whale_ei = effective_size(DemographicEffectiveSize(), prob_whale)

mpm_rows = [
    ["Semelparous annual", r_semel.lambda, r_semel.R0, r_semel.T_cohort,
     r_semel.V_k, r_semel.ne, r_semel.ne_nc_ratio],
    ["Constant-survival iteroparous (s=0.6)", r_iter.lambda, r_iter.R0, r_iter.T_cohort,
     r_iter.V_k, r_iter.ne, r_iter.ne_nc_ratio],
    ["3-stage Lefkovitch (balanced)", r_lef_bal.lambda, r_lef_bal.R0, r_lef_bal.T_cohort,
     r_lef_bal.V_k, r_lef_bal.ne, r_lef_bal.ne_nc_ratio],
    ["3-stage Lefkovitch (skewed sex/var)", r_lef_skew.lambda, r_lef_skew.R0,
     r_lef_skew.T_cohort, r_lef_skew.V_k, r_lef_skew.ne, r_lef_skew.ne_nc_ratio],
    ["Resident killer whale (Brault & Caswell)", r_whale.lambda, r_whale.R0,
     r_whale.T_cohort, r_whale.V_k, est_whale_ei.value, r_whale.ne_nc_ratio],
]
md_table(["Life history (N = 250)", "lambda", "R_0", "T_cohort", "V_k",
          "Demographic N_e", "N_e / N"], mpm_rows; digits=3)
```

| Life history (N = 250) | lambda | R_0 | T_cohort | V_k | Demographic N_e | N_e / N |
|:---|---:|---:|---:|---:|---:|---:|
| Semelparous annual | 1.0 | 1.0 | 1.0 | 2.0 | 250.0 | 1.0 |
| Constant-survival iteroparous (s=0.6) | 1.0 | 1.0 | 2.5 | 4.4 | 156.25 | 0.625 |
| 3-stage Lefkovitch (balanced) | 1.168 | 2.222 | 5.778 | 17.74 | 157.596 | 0.63 |
| 3-stage Lefkovitch (skewed sex/var) | 1.168 | 2.222 | 5.778 | 20.14 | 127.866 | 0.511 |
| Resident killer whale (Brault & Caswell) | 1.025 | 2.013 | 33.204 | 7.399 | 133.934 | 0.536 |

Sweeping annual survival $s$ in the stationary iteroparous benchmark
($U = [s]$, $F = [1 - s]$) confirms exact agreement with
Felsenstein–Hill’s closed-form curve $N_e / N = 1 / (1 + s)$, while
plotting the killer whale and skewed Lefkovitch ratios shows how stage
structure and reproductive skew depress $N_e / N$ toward $0.5$:

``` julia
s_grid = range(0.0, 0.95; length=40)
ratio_mpm = [demographic_ne_from_mpm(MatrixProjectionModel(reshape([s], 1, 1),
                                                           reshape([1.0 - s], 1, 1));
                                     N=100.0).ne_nc_ratio for s in s_grid]
ratio_ana = [1.0 / (1.0 + s) for s in s_grid]

p_mpm = plot(s_grid, ratio_mpm; label="MPM Markov cohort N_e / N",
             color=:steelblue, xlabel="Annual survival probability s",
             ylabel="Demographic ratio N_e / N",
             title="Overlapping-generation N_e / N vs. survival", ylims=(0, 1.05))
plot!(p_mpm, s_grid, ratio_ana; linestyle=:dash, color=:darkorange,
      label="Felsenstein-Hill exact 1 / (1 + s)")
hline!(p_mpm, [r_whale.ne_nc_ratio]; linestyle=:dot, color=:purple,
       label="Killer whale (N_e / N = $(round(r_whale.ne_nc_ratio; digits=2)))")
hline!(p_mpm, [r_lef_skew.ne_nc_ratio]; linestyle=:dashdot, color=:crimson,
       label="Skewed 3-stage Lefkovitch ($(round(r_lef_skew.ne_nc_ratio; digits=2)))")
png_figure(p_mpm)
```

![](02_bottlenecks_and_metapopulation_ne_files/figure-commonmark/cell-12-output-1.png)

## Next steps

- Return to [Pluggable effective population size estimators and
  provenance](../01_pluggable_ne_estimators/01_pluggable_ne_estimators.md)
  to compare empirical genetic estimators and provenance tags.
- Continue to [Multivariate adaptive potential and evolutionary
  rescue](../03_adaptive_potential_and_evolutionary_rescue/03_adaptive_potential_and_evolutionary_rescue.md)
  to examine multivariate quantitative-genetic evolvability, directional
  variance retention, and coupled moving-optimum evolutionary rescue.
