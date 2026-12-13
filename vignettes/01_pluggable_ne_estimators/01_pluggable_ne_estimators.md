# Pluggable effective population size estimators and provenance
Simon Frost

- [Why effective population size is not a single
  number](#why-effective-population-size-is-not-a-single-number)
- [1. Neutral Wright–Fisher
  calibration](#1-neutral-wrightfisher-calibration)
- [2. Contemporary variance ($N_{e,V}$) and linkage disequilibrium
  ($N_{e,\mathrm{LD}}$)](#2-contemporary-variance-n_ev-and-linkage-disequilibrium-n_emathrmld)
- [3. Inbreeding effective size ($N_{e,I}$): pedigree, GRM, and
  demographic
  departures](#3-inbreeding-effective-size-n_ei-pedigree-grm-and-demographic-departures)
- [4. Historical coalescent ($N_{e,C}$) and mutation ($N_{e,\mu}$)
  effective
  sizes](#4-historical-coalescent-n_ec-and-mutation-n_emu-effective-sizes)
- [5. Provenance audit and sampling-design
  planning](#5-provenance-audit-and-sampling-design-planning)
- [Next steps](#next-steps)

## Why effective population size is not a single number

**Question:** If you have genetic samples from a wild population, which
effective population size ($N_e$) should you report, and what does each
estimator tell a conservation manager?

In plain terms, $N_e$ is the size of an idealised population that would
lose genetic diversity at the same rate as your real population. Because
drift, inbreeding, linkage, and long-term evolutionary history operate
on different timescales, $N_e$ is not a single number (Charlesworth
2009; Wang, Santiago & Caballero 2016). All definitions agree in a
constant, randomly mating Wright–Fisher population, but they diverge
whenever population size fluctuates, sex ratios or family sizes are
skewed, generations overlap, or historical demography differs from
contemporary drift.

**Key terms used in this tutorial:**

- **Plan I / Plan II sampling** (Waples 1989): two ways of sampling a
  population over time. In *Plan I*, individuals are sampled
  non-destructively before reproduction (so sampling noise cancels if
  the whole population is censused); in *Plan II*, sampling is
  destructive or drawn from an effectively infinite gamete pool before
  reproduction.
- **Linkage disequilibrium (LD) and Burrows’ composite $r^2$**:
  non-random association of alleles at different unlinked loci created
  by finite breeding size. Burrows’ composite $\hat{r}^2$ estimates this
  association from unphased diploid genotypes without needing to know
  gametic phase.
- **Identity by descent (IBD) and Genomic Relationship Matrix (GRM)**:
  two gene copies are IBD when inherited from the same recent ancestor;
  a GRM (VanRaden 2008) estimates pairwise relatedness and individual
  inbreeding ($F$) directly from genome-wide marker genotypes referenced
  to a base population’s allele frequencies.
- **Site-frequency spectrum (SFS)**: the distribution of allele counts
  (singletons, doubletons, intermediate-frequency variants) across
  segregating sites in a sample of chromosomes, reflecting long-term
  coalescent history over $\sim 4 N_e$ generations.

`EffectivePopulationSize.jl` represents each operational definition as a
subtype of `EcologicalInterfaces.AbstractEffectiveSizeDefinition` and
dispatches them through `effective_size(definition, data)`, returning a
provenance-annotated `EffectiveSizeEstimate` recording `scope`,
`timescale`, `source`, `ploidy`, and `notes`. Below we calibrate each
estimator against a neutral Wright–Fisher simulation and compare
contemporary, multi-generation, and historical estimates side by side.

``` julia
using Distributions: Binomial
using EffectivePopulationSize
using Plots
using Random: Xoshiro
using Statistics: mean, var
include(joinpath("..", "_common.jl"))
```

## 1. Neutral Wright–Fisher calibration

Before applying estimators to complex demographies, we verify that an
ideal diploid Wright–Fisher population of constant size $N = 60$ across
$L = 300$ unlinked biallelic loci matches the two fundamental neutral
benchmarks:

1.  One-generation allele-frequency increment variance
    $\operatorname{Var}(\Delta p \mid p_0) = p_0(1 - p_0) / (2 N)$.
2.  Expected heterozygosity retention over $T$ generations,
    $H_T / H_0 = (1 - 1 / (2 N))^T$.

``` julia
function simulate_wright_fisher(rng, N::Int, n_loci::Int, n_gen::Int; p0::Float64=0.45)
    a1 = Matrix{Int8}(undef, N, n_loci)
    a2 = Matrix{Int8}(undef, N, n_loci)
    for j in 1:n_loci, i in 1:N
        a1[i, j] = rand(rng) < p0 ? Int8(1) : Int8(0)
        a2[i, j] = rand(rng) < p0 ? Int8(1) : Int8(0)
    end
    geno_0 = Int8.(a1 .+ a2)
    freqs = Vector{Vector{Float64}}(undef, n_gen + 1)
    het = Vector{Float64}(undef, n_gen + 1)
    freqs[1] = Float64[(sum(a1[:, j]) + sum(a2[:, j])) / (2.0 * N) for j in 1:n_loci]
    het[1] = mean(2.0 .* freqs[1] .* (1.0 .- freqs[1]))

    b1 = similar(a1)
    b2 = similar(a2)
    for g in 1:n_gen
        for i in 1:N
            p1 = rand(rng, 1:N)
            p2 = rand(rng, 1:N)
            @inbounds for j in 1:n_loci
                b1[i, j] = rand(rng, Bool) ? a1[p1, j] : a2[p1, j]
                b2[i, j] = rand(rng, Bool) ? a1[p2, j] : a2[p2, j]
            end
        end
        a1, b1 = b1, a1
        a2, b2 = b2, a2
        freqs[g + 1] = Float64[(sum(a1[:, j]) + sum(a2[:, j])) / (2.0 * N) for j in 1:n_loci]
        het[g + 1] = mean(2.0 .* freqs[g + 1] .* (1.0 .- freqs[g + 1]))
    end
    geno_T = Int8.(a1 .+ a2)
    return (; freqs, het, geno_0, geno_T)
end

rng = Xoshiro(2026)
N_true = 60
n_loci = 300
T_gen = 10
wf = simulate_wright_fisher(rng, N_true, n_loci, T_gen; p0=0.45)

emp_var_1 = var(wf.freqs[2] .- wf.freqs[1])
theo_var_1 = mean(wf.freqs[1] .* (1.0 .- wf.freqs[1])) / (2.0 * N_true)
emp_het_ratio = wf.het[end] / wf.het[1]
theo_het_ratio = (1.0 - 1.0 / (2.0 * N_true))^T_gen

md_table(["Calibration quantity", "Simulated", "Analytic Wright-Fisher"],
         [["One-generation `Var(Delta p)`", emp_var_1, theo_var_1],
          ["Heterozygosity retention `H_10 / H_0`", emp_het_ratio, theo_het_ratio],
          ["Ideal Wright-Fisher `N_e`", N_true, wright_fisher_ne(N_true).value]];
         digits=5)
```

| Calibration quantity                  | Simulated | Analytic Wright-Fisher |
|:--------------------------------------|----------:|-----------------------:|
| One-generation `Var(Delta p)`         |   0.00196 |                0.00204 |
| Heterozygosity retention `H_10 / H_0` |   0.91945 |                0.91972 |
| Ideal Wright-Fisher `N_e`             |        60 |                   60.0 |

``` julia
gens = 0:T_gen
theo_curve = [(1.0 - 1.0 / (2.0 * N_true))^g for g in gens]
p_wf = plot(gens, wf.het ./ wf.het[1]; label="Simulated (L = $n_loci loci)",
            marker=:circle, markersize=4, color=:steelblue,
            xlabel="Generation", ylabel="Relative heterozygosity H_t / H_0",
            title="Neutral Wright-Fisher calibration (N = $N_true)")
plot!(p_wf, gens, theo_curve; label="Analytic (1 - 1 / 2N)^t",
      linestyle=:dash, color=:darkorange)
png_figure(p_wf)
```

![](01_pluggable_ne_estimators_files/figure-commonmark/cell-4-output-1.png)

## 2. Contemporary variance ($N_{e,V}$) and linkage disequilibrium ($N_{e,\mathrm{LD}}$)

We draw realistic finite samples from generation 0 and generation 10
under both Waples (1989) sampling designs:

- **Plan II** (`sampling_plan = 2`): $S_0 = S_t = 80$ diploids sampled
  destructively or from an effectively infinite gamete pool before
  reproduction.
- **Plan I** (`sampling_plan = 1`, `census_size = 60`): complete
  non-destructive census before reproduction, where sampling noise
  cancels exactly.

On the paired temporal frequencies we compare Nei & Tajima’s (1981)
$F_c$, Pollak’s (1983) $F_k$, and Jorde & Ryman’s (2007) unbiased $F_s$,
together with the finite-generation exact drift inversion
(`exact_drift = true`). On the final generation’s single-sample diploid
genotypes (`GenotypeMatrix`) we estimate contemporary breeding size
using Hill (1981) / Waples (2006) / Waples & Do (2008) Burrows’
composite $\hat{r}^2$ via `ld_ne` and
`LinkageDisequilibriumEffectiveSize`.

``` julia
S0, St = 80, 80
x_p2 = [rand(rng, Binomial(2 * S0, wf.freqs[1][j])) / (2.0 * S0) for j in 1:n_loci]
y_p2 = [rand(rng, Binomial(2 * St, wf.freqs[end][j])) / (2.0 * St) for j in 1:n_loci]

samp_p2 = TemporalAlleleSample(x_p2, y_p2, S0, St, T_gen; sampling_plan=2)
samp_p1 = TemporalAlleleSample(wf.freqs[1], wf.freqs[end], N_true, N_true, T_gen;
                               sampling_plan=1, census_size=N_true)

res_jr_p2 = temporal_ne(samp_p2; method=:jorde_ryman)
res_jr_ex = temporal_ne(samp_p2; method=:jorde_ryman, exact_drift=true)
res_nt_p2 = temporal_ne(samp_p2; method=:nei_tajima)
res_pk_p2 = temporal_ne(samp_p2; method=:pollak)
res_jr_p1 = temporal_ne(samp_p1; method=:jorde_ryman)

# Pluggable EcologicalInterfaces dispatch yields the identical EffectiveSizeEstimate
est_var_ei = effective_size(VarianceEffectiveSize(), samp_p2; method=:jorde_ryman)

# Single-sample LD N_e on 60 loci from the final generation
gm_T = GenotypeMatrix(wf.geno_T[:, 1:60])
res_ld_rand = ld_ne(gm_T; p_crit=0.02, mating_system=:random, ci_method=:jackknife)
res_ld_param = ld_ne(gm_T; p_crit=0.02, mating_system=:random, ci_method=:parametric)
res_ld_mono = ld_ne(gm_T; p_crit=0.02, mating_system=:monogamy, ci_method=:jackknife)
est_ld_ei = effective_size(LinkageDisequilibriumEffectiveSize(; p_crit=0.02), gm_T)

rows_contemp = [
    ["Temporal Plan II Jorde-Ryman F_s", res_jr_p2.estimate.value, res_jr_p2.ci.lower,
     res_jr_p2.ci.upper, res_jr_p2.ci.method],
    ["Temporal Plan II Jorde-Ryman (exact drift)", res_jr_ex.estimate.value,
     res_jr_ex.ci.lower, res_jr_ex.ci.upper, res_jr_ex.ci.method],
    ["Temporal Plan II Nei-Tajima F_c", res_nt_p2.estimate.value, res_nt_p2.ci.lower,
     res_nt_p2.ci.upper, res_nt_p2.ci.method],
    ["Temporal Plan II Pollak F_k", res_pk_p2.estimate.value, res_pk_p2.ci.lower,
     res_pk_p2.ci.upper, res_pk_p2.ci.method],
    ["Temporal Plan I complete census F_s", res_jr_p1.estimate.value, res_jr_p1.ci.lower,
     res_jr_p1.ci.upper, res_jr_p1.ci.method],
    ["Single-sample LD (random, jackknife)", res_ld_rand.estimate.value,
     res_ld_rand.ci.lower, res_ld_rand.ci.upper, res_ld_rand.ci.method],
    ["Single-sample LD (random, parametric)", res_ld_param.estimate.value,
     res_ld_param.ci.lower, res_ld_param.ci.upper, res_ld_param.ci.method],
    ["Single-sample LD (monogamy, jackknife)", res_ld_mono.estimate.value,
     res_ld_mono.ci.lower, res_ld_mono.ci.upper, res_ld_mono.ci.method],
]
md_table(["Estimator", "N_e", "95% CI lower", "95% CI upper", "CI method"],
         rows_contemp; digits=2)
```

| Estimator | N_e | 95% CI lower | 95% CI upper | CI method |
|:---|---:|---:|---:|---:|
| Temporal Plan II Jorde-Ryman F_s | 69.66 | 57.45 | 83.63 | `chi_squared` |
| Temporal Plan II Jorde-Ryman (exact drift) | 67.38 | 57.45 | 83.63 | `chi_squared` |
| Temporal Plan II Nei-Tajima F_c | 66.54 | 54.92 | 79.81 | `chi_squared` |
| Temporal Plan II Pollak F_k | 61.52 | 50.87 | 73.63 | `chi_squared` |
| Temporal Plan I complete census F_s | 70.54 | 59.7 | 82.26 | `chi_squared` |
| Single-sample LD (random, jackknife) | 65.1 | 42.94 | 129.83 | `jackknife` |
| Single-sample LD (random, parametric) | 65.1 | 48.98 | 91.91 | `parametric` |
| Single-sample LD (monogamy, jackknife) | 131.72 | 87.44 | 261.13 | `jackknife` |

Notice two instructive patterns:

- All temporal Plan I/II estimators recover the true Wright–Fisher size
  $N = 60$ within their 95% confidence intervals; the exact
  multi-generation drift inversion shifts the point estimate slightly
  downward relative to the linearised formula because
  $1 - (1 - 1/(2N))^T < T/(2N)$ (while `ne_ci` uses the same linearised
  CI bounds).
- Under lifetime `:monogamy`, expected disequilibrium per parent pair is
  doubled relative to random mating, so specifying the wrong mating
  system roughly doubles the inferred LD effective size. Furthermore,
  the locus-level jackknife CI (Jones et al. 2016) accounts for overlap
  among locus pairs and is appropriately wider than the naive parametric
  chi-squared interval.

``` julia
labels = ["Plan II F_s", "Plan II F_c", "Plan II F_k", "Plan I F_s",
          "LD random (JK)", "LD random (param)"]
ests = [res_jr_p2.estimate.value, res_nt_p2.estimate.value, res_pk_p2.estimate.value,
        res_jr_p1.estimate.value, res_ld_rand.estimate.value, res_ld_param.estimate.value]
lows = [res_jr_p2.ci.lower, res_nt_p2.ci.lower, res_pk_p2.ci.lower,
        res_jr_p1.ci.lower, res_ld_rand.ci.lower, res_ld_param.ci.lower]
highs = [min(160.0, res_jr_p2.ci.upper), min(160.0, res_nt_p2.ci.upper),
         min(160.0, res_pk_p2.ci.upper), min(160.0, res_jr_p1.ci.upper),
         min(160.0, res_ld_rand.ci.upper), min(160.0, res_ld_param.ci.upper)]

y_pos = collect(1:length(labels))
p_ci = scatter(ests, y_pos; xerror=(ests .- lows, highs .- ests),
               yticks=(y_pos, labels), marker=:circle, markersize=5,
               color=:navy, label="Point estimate & 95% CI",
               xlabel="Estimated effective population size (N_e)",
               title="Contemporary temporal and LD N_e calibration",
               xlims=(20, 150))
vline!(p_ci, [N_true]; linestyle=:dash, color=:crimson, label="True Wright-Fisher N = $N_true")
png_figure(p_ci)
```

![](01_pluggable_ne_estimators_files/figure-commonmark/cell-6-output-1.png)

## 3. Inbreeding effective size ($N_{e,I}$): pedigree, GRM, and demographic departures

Inbreeding effective size measures the per-generation increase in
identity by descent, $\Delta F = (F_{t+1} - F_t) / (1 - F_t)$, with
$N_{e,I} = 1 / (2 \Delta F)$. We illustrate both exact Wright–Malécot
tabular pedigree inference (`PedigreeData`) and genomic relatedness
(`vanraden_grm` / `GenomicRelationshipMatrix`) on our simulated
population.

``` julia
# 5-generation captive pedigree (4 founders -> 4 breeding pairs per generation)
rng_ped = Xoshiro(77)
ids = collect(1:44)
sires = zeros(Int, 44)
dams = zeros(Int, 44)
# Founders: 1..4 (males 1, 2; females 3, 4); generations 1..5 have 8 offspring each
gen_starts = [1, 5, 13, 21, 29, 37]
for g in 1:5
    prev_m = gen_starts[g]:(gen_starts[g] + (g == 1 ? 1 : 3))
    prev_f = (gen_starts[g] + (g == 1 ? 2 : 4)):(gen_starts[g + 1] - 1)
    for k in 0:7
        idx = gen_starts[g + 1] + k
        sires[idx] = rand(rng_ped, prev_m)
        dams[idx] = rand(rng_ped, prev_f)
    end
end

ped = PedigreeData(ids, sires, dams)
K_ped = pedigree_kinship(ped)
F_ped = pedigree_inbreeding(ped)
est_inb_ped = effective_size(InbreedingEffectiveSize(), ped)

# Genomic relatedness N_{e,I} across the 10-generation Wright-Fisher simulation
# using founder allele frequencies as the reference base population
p_base = wf.freqs[1]
gm_0 = GenotypeMatrix(wf.geno_0)
gm_end = GenotypeMatrix(wf.geno_T)
grm_0 = GenomicRelationshipMatrix(vanraden_grm(gm_0; allele_freqs=p_base))
grm_end = GenomicRelationshipMatrix(vanraden_grm(gm_end; allele_freqs=p_base))
est_inb_grm = effective_size(InbreedingEffectiveSize(), grm_0, grm_end; generations=T_gen)

mean_F_by_gen = [mean(F_ped[ped.generation .== g]) for g in 0:5]
md_table(["Inbreeding metric", "Value", "Interpretation"],
         [["Pedigree mean F (gen 0 -> gen 5)",
           "$(round(mean_F_by_gen[1]; digits=3)) -> $(round(mean_F_by_gen[end]; digits=3))",
           "Wright-Malecot tabular inbreeding"],
          ["Pedigree per-generation Delta F", inbreeding_rate(ped),
           "Equivalent generational IBD rate"],
          ["Pedigree N_{e,I}", est_inb_ped.value, "Small captive colony (4 founders)"],
          ["WF VanRaden GRM mean F (gen 0 -> gen 10)",
           "$(round(mean(genomic_inbreeding(grm_0)); digits=3)) -> $(round(mean(genomic_inbreeding(grm_end)); digits=3))",
           "Referenced to founder allele frequencies"],
          ["WF VanRaden GRM N_{e,I}", est_inb_grm.value,
           "Genomic IBD estimate (300 loci, 10 gen; true N = $N_true)"]];
         digits=4)
```

| Inbreeding metric | Value | Interpretation |
|:---|---:|---:|
| Pedigree mean F (gen 0 -\> gen 5) | 0.0 -\> 0.214 | Wright-Malecot tabular inbreeding |
| Pedigree per-generation Delta F | 0.0471 | Equivalent generational IBD rate |
| Pedigree N\_{e,I} | 10.6147 | Small captive colony (4 founders) |
| WF VanRaden GRM mean F (gen 0 -\> gen 10) | -0.013 -\> 0.046 | Referenced to founder allele frequencies |
| WF VanRaden GRM N\_{e,I} | 83.0844 | Genomic IBD estimate (300 loci, 10 gen; true N = 60) |

Classical analytical demographic corrections further clarify why
$N_{e,I}$ and $N_{e,V}$ diverge whenever census size changes or
reproductive success is unequal across sexes:

``` julia
est_sex = sex_ratio_ne(45, 15) # N = 60 total, 3:1 female bias
# Declining population (mean gametes k_bar = 1.4, overdispersed V_k = 3.5):
est_cd_inb = family_size_variance_ne(60, 1.4, 3.5; type=:inbreeding)
est_cd_var = family_size_variance_ne(60, 1.4, 3.5; type=:variance)
est_cd_sep = crow_denniston_ne(45, 15, 2.0, 2.8, 2.0, 6.0; type=:inbreeding)

md_table(["Analytical correction (N = 60)", "Definition", "`N_e`", "`N_e / N`"],
         [["Ideal Wright-Fisher", "`VarianceEffectiveSize`", wright_fisher_ne(60).value, 1.0],
          ["Skewed sex ratio (45 F, 15 M)", "`InbreedingEffectiveSize`", est_sex.value,
           est_sex.value / 60],
          ["Declining population (`k_bar=1.4`, `V_k=3.5`)", "`InbreedingEffectiveSize`",
           est_cd_inb.value, est_cd_inb.value / 60],
          ["Declining population (`k_bar=1.4`, `V_k=3.5`)", "`VarianceEffectiveSize`",
           est_cd_var.value, est_cd_var.value / 60],
          ["Separate-sexes Crow-Denniston (harem skew)", "`InbreedingEffectiveSize`",
           est_cd_sep.value, est_cd_sep.value / 60]];
         digits=2)
```

| Analytical correction (N = 60) | Definition | `N_e` | `N_e / N` |
|:---|---:|---:|---:|
| Ideal Wright-Fisher | `VarianceEffectiveSize` | 60 | 1 |
| Skewed sex ratio (45 F, 15 M) | `InbreedingEffectiveSize` | 45 | 0.75 |
| Declining population (`k_bar=1.4`, `V_k=3.5`) | `InbreedingEffectiveSize` | 28.62 | 0.48 |
| Declining population (`k_bar=1.4`, `V_k=3.5`) | `VarianceEffectiveSize` | 24 | 0.4 |
| Separate-sexes Crow-Denniston (harem skew) | `InbreedingEffectiveSize` | 24.26 | 0.4 |

In the declining population ($\bar{k} = 1.4 < 2$), $N_{e,I}$ reflects
the larger parental generation whereas $N_{e,V}$ reflects the smaller
offspring cohort, immediately illustrating why a single scalar $N_e$
cannot represent both inbreeding and drift simultaneously.

## 4. Historical coalescent ($N_{e,C}$) and mutation ($N_{e,\mu}$) effective sizes

Genome-wide site-frequency spectra (SFS) integrate demographic history
over $\sim 4 N_e$ generations rather than measuring contemporary drift.
We compare three unfolded 20-chromosome SFS datasets over $L = 10^5$
callable sites ($\mu = 1.5 \times 10^{-8}$ per site per generation):
neutral equilibrium ($\xi_i \propto 1/i$), a recent expansion (excess
singletons, Tajima’s $D < 0$), and a recent bottleneck (excess
intermediate-frequency variants, Tajima’s $D > 0$).

``` julia
n_chr = 20
L_sites = 100_000.0
mu_rate = 1.5e-8

# 1. Neutral equilibrium (exact Watterson harmonic spectrum scaled to theta = 0.002)
theta_eq = 0.002 * L_sites
counts_eq = [theta_eq / i for i in 1:(n_chr - 1)]

# 2. Recent expansion: strong excess of rare derived alleles
counts_exp = [counts_eq[i] * (i == 1 ? 2.6 : i == 2 ? 1.5 : 0.75) for i in 1:(n_chr - 1)]

# 3. Recent bottleneck: loss of rare alleles, retention of intermediate variants
counts_bot = [counts_eq[i] * (i <= 2 ? 0.30 : (6 <= i <= 14 ? 1.65 : 0.85))
              for i in 1:(n_chr - 1)]

sfs_eq = SiteFrequencySpectrum(counts_eq, n_chr; sequence_length=L_sites)
sfs_exp = SiteFrequencySpectrum(counts_exp, n_chr; sequence_length=L_sites)
sfs_bot = SiteFrequencySpectrum(counts_bot, n_chr; sequence_length=L_sites)

sum_eq = sfs_summary(sfs_eq; mutation_rate=mu_rate)
sum_exp = sfs_summary(sfs_exp; mutation_rate=mu_rate)
sum_bot = sfs_summary(sfs_bot; mutation_rate=mu_rate)

md_table(["Demographic history", "`theta_W`", "`pi`", "Tajima D", "Fu-Li `D*`",
          "`N_{e,C}` (pi)", "`N_{e,mu}` (`theta_W`)"],
         [["Neutral equilibrium", sum_eq.theta_watterson, sum_eq.pi_diversity,
           sum_eq.tajima_d, sum_eq.fu_li_d_star, sum_eq.coalescent_ne.value,
           sum_eq.mutation_ne.value],
          ["Recent expansion", sum_exp.theta_watterson, sum_exp.pi_diversity,
           sum_exp.tajima_d, sum_exp.fu_li_d_star, sum_exp.coalescent_ne.value,
           sum_exp.mutation_ne.value],
          ["Recent bottleneck", sum_bot.theta_watterson, sum_bot.pi_diversity,
           sum_bot.tajima_d, sum_bot.fu_li_d_star, sum_bot.coalescent_ne.value,
           sum_bot.mutation_ne.value]];
         digits=5)
```

| Demographic history | `theta_W` | `pi` | Tajima D | Fu-Li `D*` | `N_{e,C}` (pi) | `N_{e,mu}` (`theta_W`) |
|:---|---:|---:|---:|---:|---:|---:|
| Neutral equilibrium | 0.002 | 0.002 | 0.0 | -0.0 | 33333.33333 | 33333.33333 |
| Recent expansion | 0.00275 | 0.00201 | -1.12869 | -1.50438 | 33535.08772 | 45905.32954 |
| Recent bottleneck | 0.00167 | 0.00224 | 1.43146 | 1.11211 | 37394.73684 | 27859.63449 |

``` julia
bins = 1:(n_chr - 1)
p_sfs = plot(bins, counts_eq ./ sum(counts_eq); label="Neutral equilibrium (D = 0)",
             marker=:circle, color=:black, xlabel="Derived allele count i (n = 20)",
             ylabel="Proportion of segregating sites",
             title="Unfolded site-frequency spectrum under contrasting histories")
plot!(p_sfs, bins, counts_exp ./ sum(counts_exp); label="Recent expansion (D < 0)",
      marker=:utriangle, color=:forestgreen)
plot!(p_sfs, bins, counts_bot ./ sum(counts_bot); label="Recent bottleneck (D > 0)",
      marker=:square, color=:firebrick)
png_figure(p_sfs)
```

![](01_pluggable_ne_estimators_files/figure-commonmark/cell-10-output-1.png)

Notice how Tajima’s $D$ separates the two historical effective sizes
directly: under recent expansion, rare variants inflate Watterson’s
$\hat{\theta}_W$ relative to $\hat{\pi}$ so $N_{e,\mu} > N_{e,C}$; after
a recent bottleneck, rare alleles are preferentially lost so
$N_{e,C} > N_{e,\mu}$. Both historical estimates operate on
$\sim 10^4$-generation coalescent timescales and must never be conflated
with contemporary breeding or drift size.

## 5. Provenance audit and sampling-design planning

Every `EffectiveSizeEstimate` carries explicit provenance metadata so
downstream viability or resilience pipelines can check whether an
estimate matches the scope and timescale of the question being asked:

``` julia
est_coal = effective_size(CoalescentEffectiveSize(; mutation_rate=mu_rate), sfs_bot)
est_mut = effective_size(MutationEffectiveSize(; mutation_rate=mu_rate), sfs_bot)
est_fix = effective_size(FixedEffectiveSize(50.0), 100.0)

estimates = [
    ("Temporal Jorde-Ryman F_s", est_var_ei),
    ("Single-sample LD (random)", est_ld_ei),
    ("Pedigree Wright-Malecot", est_inb_ped),
    ("VanRaden GRM temporal", est_inb_grm),
    ("SFS pairwise diversity", est_coal),
    ("SFS Watterson theta_W", est_mut),
    ("Imposed scenario baseline", est_fix),
]

prov_rows = [
    [lbl, string(nameof(typeof(e.definition))), e.value, e.retention_rate,
     e.scope, e.timescale, e.source, e.ploidy]
    for (lbl, e) in estimates
]
md_table(["Estimate", "Definition", "Value", "Retention", "Scope", "Timescale",
          "Source", "Ploidy"], prov_rows; digits=4)
```

| Estimate | Definition | Value | Retention | Scope | Timescale | Source | Ploidy |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Temporal Jorde-Ryman F_s | VarianceEffectiveSize | 69.6611 | 0.9928 | `local` | `contemporary` | `estimated` | 2 |
| Single-sample LD (random) | LinkageDisequilibriumEffectiveSize | 65.0995 | 0.9923 | `local` | `contemporary` | `estimated` | 2 |
| Pedigree Wright-Malecot | InbreedingEffectiveSize | 10.6147 | 0.9529 | `local` | `multi_generation` | `estimated` | 2 |
| VanRaden GRM temporal | InbreedingEffectiveSize | 83.0844 | 0.994 | `local` | `multi_generation` | `estimated` | 2 |
| SFS pairwise diversity | CoalescentEffectiveSize | 37394.7368 | 1.0 | `global` | `historical` | `estimated` | 2 |
| SFS Watterson theta_W | MutationEffectiveSize | 27859.6345 | 1.0 | `global` | `historical` | `estimated` | 2 |
| Imposed scenario baseline | FixedEffectiveSize | 50.0 | 0.99 | `local` | `contemporary` | `imposed` | 2 |

Finally, `required_genetic_sample_size` translates a target precision
(`target_cv` on $1 / N_e$) into concrete field sampling requirements for
monitoring designs:

``` julia
plan_rows = []
for ne_t in (50.0, 150.0, 500.0)
    req_t = required_genetic_sample_size(ne_t; method=:temporal, target_cv=0.25,
                                         n_loci=100, generations=5.0)
    req_ld = required_genetic_sample_size(ne_t; method=:ld, target_cv=0.25, n_loci=100)
    push!(plan_rows, [ne_t, req_t.sample_size, req_t.achieved_cv,
                      req_ld.sample_size, req_ld.achieved_cv])
end
md_table(["Target N_e", "Temporal S (100 loci, t=5)", "Temporal CV",
          "LD S (100 loci)", "LD CV"], plan_rows; digits=3)
```

| Target N_e | Temporal S (100 loci, t=5) | Temporal CV | LD S (100 loci) | LD CV |
|:-----------|---------------------------:|------------:|----------------:|------:|
| 50.0       |                       27.0 |       0.246 |            16.0 | 0.249 |
| 150.0      |                       79.0 |       0.249 |            43.0 | 0.246 |
| 500.0      |                      261.0 |        0.25 |           135.0 | 0.249 |

As $N_e$ grows from 50 to 500, the drift signal scales as $1/N_e$, so
achieving a 25% relative precision requires sharply larger sample sizes
— underscoring why contemporary $N_e$ estimates in large populations
routinely yield infinite upper confidence limits unless hundreds of
individuals and loci are sampled.

## Next steps

- Continue to [Bottlenecks, spatial structure, and
  overlapping-generation effective
  size](../02_bottlenecks_and_metapopulation_ne/02_bottlenecks_and_metapopulation_ne.md)
  to examine multi-generation variance retention $Q_T$, spatially
  subdivided populations, and stage-structured life histories.
- Continue to [Multivariate adaptive potential and evolutionary
  rescue](../03_adaptive_potential_and_evolutionary_rescue/03_adaptive_potential_and_evolutionary_rescue.md)
  to link quantitative genetic covariance matrices and moving-optimum
  dynamics to persistence and recovery endpoints.
