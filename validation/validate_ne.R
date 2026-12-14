#!/usr/bin/env Rscript
# Independent R and CRAN package reference suite for EffectivePopulationSize.jl.
#
# Cross-validates:
#   1. Overlapping-generation stage-structured demography (CRAN `popbio`) and
#      Hill (1972) / Caswell (2011) / Waples, Do & Chopelet (2011) cohort N_e.
#   2. Coupled eco-evolutionary moving-optimum ODE trajectories (CRAN `deSolve`).
#   3. Independent R implementations of:
#      - Waples (1989) Plan I/II temporal F_c, F_k, and Jorde-Ryman (2007) F_s + CIs.
#      - Burrows' composite r^2 LD N_e (Waples 2006 / Waples & Do 2008) + CIs.
#      - Wright-Malecot tabular pedigree kinship/inbreeding and VanRaden (2008) GRM.
#      - SFS Watterson theta_W, Tajima pi and D, Fu & Li D*/F*, and historical N_e.
#      - Exact Q_T bottleneck recurrence vs. harmonic mean & calendar-time retention.
#      - Hossjer-Laikre-Ryman (2016) IBD eigenvalue N_e & Whitlock-Barton (1997) N_e.
#      - Hansen-Houle (2008) G-matrix evolvability, autonomy, and directional N_{e,adapt}.
#
# Usage:
#   Rscript validation/validate_ne.R

suppressPackageStartupMessages({
  library(popbio)
  library(deSolve)
  library(jsonlite)
})

encode_scalar <- function(x) {
  if (length(x) == 1L && is.numeric(x) && is.infinite(x)) {
    if (x > 0) "Inf" else "-Inf"
  } else {
    x
  }
}

# ==============================================================================
# 1. Overlapping-generation demography via CRAN `popbio` + Hill/Caswell cohort Ne
# ==============================================================================

compute_mpm_reference <- function(U, Fmat, N_census, sex_ratio = 0.5, phi = 1.0) {
  A <- U + Fmat
  ea <- eigen.analysis(A)
  lam <- as.numeric(ea$lambda1)
  w <- as.numeric(ea$stable.stage)
  w <- w / sum(w)
  v_raw <- as.numeric(ea$repro.value)
  # Re-normalise v so v' w = 1 (matching EffectivePopulationSizeMPMExt), while also
  # recording popbio's v_1 = 1 convention.
  v_norm <- v_raw / sum(v_raw * w)

  # CRAN popbio fundamental matrix, net reproductive rate, and generation time
  # When reproduction enters row 1 only, splitA(A) recovers (U, Fmat).
  # Verify with explicit (U, Fmat) and popbio::fundamental.matrix / net.reproductive.rate.
  n <- nrow(A)
  N_fund <- solve(diag(n) - U)

  # Check popbio built-ins for single-recruitment-row matrices
  fm_popbio <- fundamental.matrix(A)
  R0_popbio <- as.numeric(net.reproductive.rate(A))
  T_popbio <- as.numeric(generation.time(A))

  rw <- as.numeric(Fmat %*% w)
  b <- sum(rw)
  c0 <- rw / b
  N1 <- N_census * b

  f_vec <- as.numeric(colSums(Fmat))
  M1 <- as.numeric(t(N_fund) %*% f_vec)
  R0 <- sum(c0 * M1)

  T_cohort <- as.numeric(sum(f_vec * as.numeric(N_fund %*% (N_fund %*% c0))) / R0)
  T_bl <- lam / sum(v_norm * rw)

  rhs2 <- f_vec^2 + 2 * f_vec * as.numeric(t(U) %*% M1)
  M2_traj <- as.numeric(t(N_fund) %*% rhs2)
  var_mu_traj <- max(0, sum(c0 * M2_traj) - R0^2)
  V_k <- 2 * phi + 4 * (var_mu_traj / R0^2)

  sex_factor <- 4 * sex_ratio * (1 - sex_ratio)
  ne <- sex_factor * (4 * N1 * T_cohort) / (V_k + 2)

  list(
    U = unname(U),
    F = unname(Fmat),
    N_census = N_census,
    sex_ratio = sex_ratio,
    offspring_variance_ratio = phi,
    lambda = lam,
    stable_stage = w,
    repro_value_v1 = v_raw / v_raw[1],
    fundamental_matrix_popbio = unname(fm_popbio$N),
    R0_popbio = R0_popbio,
    T_popbio = T_popbio,
    R0 = R0,
    T_cohort = T_cohort,
    T_bienvenu_legendre = T_bl,
    V_k = V_k,
    cohort_size = N1,
    ne = ne,
    ne_nc_ratio = ne / N_census
  )
}

# Benchmark 1a: Published resident killer whale (Brault & Caswell 1993, popbio::whale)
data(whale)
whale_split <- splitA(whale)
mpm_whale <- compute_mpm_reference(whale_split$T, whale_split$F, N_census = 250.0,
                                   sex_ratio = 0.5, phi = 1.0)

# Benchmark 1b: 3-stage Lefkovitch model with skewed sex ratio & overdispersed offspring
U_lef <- matrix(c(0.1, 0.4, 0.0,
                  0.0, 0.5, 0.3,
                  0.0, 0.0, 0.7), nrow = 3, ncol = 3)
F_lef <- matrix(c(0.0, 0.0, 0.0,
                  0.5, 0.0, 0.0,
                  2.0, 0.0, 0.0), nrow = 3, ncol = 3)
mpm_lefkovitch <- compute_mpm_reference(U_lef, F_lef, N_census = 500.0,
                                        sex_ratio = 0.35, phi = 2.2)

# Benchmark 1c: Constant-survival iteroparous benchmark (Felsenstein 1971 / Hill 1972)
U_iter <- matrix(0.6, 1, 1)
F_iter <- matrix(0.4, 1, 1)
mpm_iter <- list(
  U = unname(U_iter),
  F = unname(F_iter),
  N_census = 100.0,
  lambda = 1.0,
  R0 = 1.0,
  T_cohort = 1.0 / (1.0 - 0.6),
  ne_exact = 100.0 / (1.0 + 0.6)
)

# ==============================================================================
# 2. Coupled moving-optimum eco-evolutionary ODEs via CRAN `deSolve::ode`
# ==============================================================================

eco_evo_rhs <- function(t, state, parms) {
  N <- max(0.0, state[["N"]])
  z <- state[["z"]]
  va <- max(0.0, state[["va"]])
  F_inb <- min(1.0, max(0.0, state[["F"]]))

  th <- parms$theta0 + parms$c * t
  lag <- th - z
  vp <- va + parms$V_E
  dd <- if (is.infinite(parms$K)) 1.0 else (1.0 - N / parms$K)
  r_inst <- parms$r_max * dd - (lag^2 + vp) / (2.0 * parms$omega2) - parms$B * F_inb
  dN <- if (N > 0.0) N * r_inst else 0.0
  dz <- (va / parms$omega2) * lag

  ne <- if (is.infinite(parms$ne_fixed)) {
    Inf
  } else if (!is.na(parms$ne_fixed)) {
    parms$ne_fixed
  } else {
    parms$rho * N
  }
  drift_rate <- if (is.infinite(ne)) 0.0 else if (ne > 1e-9) 1.0 / (parms$ploidy * ne) else 1.0
  sa <- -parms$bulmer_strength * (va^2) / (2.0 * (parms$omega2 + va + parms$V_E))
  dva <- parms$V_M - va * drift_rate + sa
  if (va <= 0.0 && dva < 0.0) dva <- 0.0
  dF <- (1.0 - F_inb) * drift_rate

  list(c(dN, dz, dva, dF))
}

# Regime 2a: Density-independent constant-V_A analytical benchmark (Section 5.1)
parms_const <- list(
  r_max = 0.35, omega2 = 4.0, V_E = 0.5, V_M = 0.0, K = Inf,
  theta0 = 0.0, c = 0.10, ne_fixed = Inf, rho = NA,
  bulmer_strength = 0.0, B = 0.0, ploidy = 2.0
)
times_const <- seq(0, 60, by = 1)
sol_const <- ode(
  y = c(N = 100.0, z = 0.0, va = 0.5, F = 0.0),
  times = times_const, func = eco_evo_rhs, parms = parms_const,
  method = "radau", rtol = 1e-12, atol = 1e-12
)
L_star_ref <- parms_const$c * parms_const$omega2 / 0.5
r_star_ref <- parms_const$r_max - (0.5 + parms_const$V_E) / (2 * parms_const$omega2) -
  (parms_const$c^2 * parms_const$omega2) / (2 * 0.5^2)
c_crit_ref <- (0.5 / parms_const$omega2) *
  sqrt(2 * parms_const$r_max * parms_const$omega2 - (0.5 + parms_const$V_E))

# Regime 2b: Fully coupled finite-K, proportional N_e = rho*N, Bulmer selection, B > 0
parms_coupled <- list(
  r_max = 0.45, omega2 = 4.0, V_E = 0.4, V_M = 0.015, K = 250.0,
  theta0 = 0.0, c = 0.12, ne_fixed = NA, rho = 0.30,
  bulmer_strength = 0.15, B = 0.25, ploidy = 2.0
)
times_coupled <- seq(0, 50, by = 1)
sol_coupled <- ode(
  y = c(N = 120.0, z = 0.0, va = 0.6, F = 0.05),
  times = times_coupled, func = eco_evo_rhs, parms = parms_coupled,
  method = "radau", rtol = 1e-12, atol = 1e-12
)

# ==============================================================================
# 3. Independent R temporal N_{e,V}: Plan I/II F_c, F_k, Jorde-Ryman F_s + CIs
# ==============================================================================

temporal_ne_ref <- function(freqs0, freqst, S0, St, generations,
                            plan = 2L, census_size = NA, method = "jorde_ryman",
                            exact_drift = FALSE, ploidy = 2.0, level = 0.95) {
  plan_corr <- if (plan == 1L) 2.0 / (ploidy * census_size) else 0.0
  n_loci <- length(freqs0)
  df_total <- 0.0

  if (method == "jorde_ryman") {
    w_sum <- 0.0; fs_raw_num <- 0.0; fs_p_num <- 0.0; b_num <- 0.0
    for (l in seq_len(n_loci)) {
      x <- freqs0[[l]]; y <- freqst[[l]]
      pbar <- 0.5 * (x + y)
      poly <- pbar > 0.0 & pbar < 1.0
      k_poly <- sum(poly)
      if (k_poly < 2L) next
      num <- sum((x[poly] - y[poly])^2)
      den <- sum(pbar[poly] * (1.0 - pbar[poly]))
      if (den <= 0.0) next
      df_total <- df_total + (k_poly - 1.0)
      n0 <- ploidy * S0[l]; nt <- ploidy * St[l]
      n_harm <- 2.0 / (1.0 / n0 + 1.0 / nt)
      z <- num / den
      samp_term <- (2.0 / n_harm) - plan_corr
      scale_den <- (1.0 + 0.25 * z) * (1.0 - 1.0 / nt)
      fs_raw <- (z * (1.0 - 1.0 / (2.0 * n_harm))) / scale_den
      fs_bias <- samp_term / scale_den
      fs_p <- fs_raw - fs_bias
      w_sum <- w_sum + den
      fs_raw_num <- fs_raw_num + den * fs_raw
      fs_p_num <- fs_p_num + den * fs_p
      b_num <- b_num + den * fs_bias
    }
    F_hat <- fs_raw_num / w_sum
    F_prime <- fs_p_num / w_sum
    bias_eff <- b_num / w_sum
  } else {
    f_num <- 0.0; b_num <- 0.0
    for (l in seq_len(n_loci)) {
      x <- freqs0[[l]]; y <- freqst[[l]]
      pbar <- 0.5 * (x + y)
      poly <- pbar > 0.0 & pbar < 1.0
      k_poly <- sum(poly)
      if (k_poly < 2L) next
      df_l <- k_poly - 1.0
      if (method == "nei_tajima") {
        denom <- pbar[poly] - x[poly] * y[poly]
        fl <- sum((x[poly] - y[poly])^2 / denom) / k_poly
      } else {
        fl <- sum((x[poly] - y[poly])^2 / pbar[poly]) / df_l
      }
      n0 <- ploidy * S0[l]; nt <- ploidy * St[l]
      bl <- 1.0 / n0 + 1.0 / nt - plan_corr
      df_total <- df_total + df_l
      f_num <- f_num + df_l * fl
      b_num <- b_num + df_l * bl
    }
    F_hat <- f_num / df_total
    bias_eff <- b_num / df_total
    F_prime <- F_hat - bias_eff
  }

  ne_val <- if (F_prime <= 0.0) {
    Inf
  } else if (exact_drift && F_prime < 1.0) {
    1.0 / (ploidy * (1.0 - (1.0 - F_prime)^(1.0 / generations)))
  } else {
    generations / (ploidy * F_prime)
  }

  alpha <- 1.0 - level
  F_low <- (df_total * max(0.0, F_hat)) / qchisq(1.0 - alpha / 2.0, df = df_total)
  F_high <- (df_total * max(0.0, F_hat)) / qchisq(alpha / 2.0, df = df_total)
  Fp_low <- F_low - bias_eff
  Fp_high <- F_high - bias_eff
  ci_low <- if (Fp_high > 0.0) generations / (ploidy * Fp_high) else Inf
  ci_high <- if (Fp_low > 0.0) generations / (ploidy * Fp_low) else Inf

  list(F_hat = F_hat, F_prime = F_prime, ne = encode_scalar(ne_val), df = df_total,
       ci_lower = encode_scalar(ci_low), ci_upper = encode_scalar(ci_high))
}

temp_freqs0 <- list(
  c(0.50, 0.50),
  c(0.35, 0.65),
  c(0.20, 0.50, 0.30),
  c(0.15, 0.25, 0.35, 0.25),
  c(0.62, 0.38),
  c(0.40, 0.35, 0.25)
)
temp_freqst <- list(
  c(0.36, 0.64),
  c(0.49, 0.51),
  c(0.12, 0.61, 0.27),
  c(0.26, 0.18, 0.39, 0.17),
  c(0.47, 0.53),
  c(0.29, 0.44, 0.27)
)
temp_S0 <- c(60, 55, 65, 58, 60, 62)
temp_St <- c(64, 58, 60, 62, 56, 60)
temp_gens <- 6.0

temporal_ref <- list(
  freqs_0 = temp_freqs0,
  freqs_t = temp_freqst,
  sample_size_0 = temp_S0,
  sample_size_t = temp_St,
  generations = temp_gens,
  census_size_plan1 = 180.0,
  plan2_jorde_ryman = temporal_ne_ref(temp_freqs0, temp_freqst, temp_S0, temp_St,
                                      temp_gens, plan = 2L, method = "jorde_ryman"),
  plan2_jorde_ryman_exact = temporal_ne_ref(temp_freqs0, temp_freqst, temp_S0, temp_St,
                                            temp_gens, plan = 2L, method = "jorde_ryman",
                                            exact_drift = TRUE),
  plan2_nei_tajima = temporal_ne_ref(temp_freqs0, temp_freqst, temp_S0, temp_St,
                                     temp_gens, plan = 2L, method = "nei_tajima"),
  plan2_pollak = temporal_ne_ref(temp_freqs0, temp_freqst, temp_S0, temp_St,
                                 temp_gens, plan = 2L, method = "pollak"),
  plan1_jorde_ryman = temporal_ne_ref(temp_freqs0, temp_freqst, temp_S0, temp_St,
                                      temp_gens, plan = 1L, census_size = 180.0,
                                      method = "jorde_ryman"),
  plan1_nei_tajima = temporal_ne_ref(temp_freqs0, temp_freqst, temp_S0, temp_St,
                                     temp_gens, plan = 1L, census_size = 180.0,
                                     method = "nei_tajima"),
  plan1_pollak = temporal_ne_ref(temp_freqs0, temp_freqst, temp_S0, temp_St,
                                 temp_gens, plan = 1L, census_size = 180.0,
                                 method = "pollak")
)

# ==============================================================================
# 4. Independent R Burrows' composite r^2 LD N_e (Waples 2006 / Waples & Do 2008)
# ==============================================================================

waples_exp_r2 <- function(S) {
  if (S >= 30.0) 1.0 / S + 3.19 / (S * S) else 0.0018 + 0.907 / S + 4.44 / (S * S)
}

r2_to_ne_ref <- function(r2_d, S, mating = "random", c_rec = 0.5) {
  if (r2_d <= 0.0) return(Inf)
  if (abs(c_rec - 0.5) < 1e-12) {
    if (mating == "random") {
      if (S >= 30.0) {
        disc <- 1.0 / 9.0 - 2.76 * r2_d
        if (disc >= 0.0) (1.0 / 3.0 + sqrt(disc)) / (2.0 * r2_d) else 1.0 / (3.0 * r2_d)
      } else {
        disc <- 0.308^2 - 2.08 * r2_d
        if (disc >= 0.0) (0.308 + sqrt(disc)) / (2.0 * r2_d) else 1.0 / (3.0 * r2_d)
      }
    } else {
      if (S >= 30.0) {
        disc <- 4.0 / 9.0 - 7.2 * r2_d
        if (disc >= 0.0) (2.0 / 3.0 + sqrt(disc)) / (2.0 * r2_d) else 2.0 / (3.0 * r2_d)
      } else {
        disc <- 0.618^2 - 5.24 * r2_d
        if (disc >= 0.0) (0.618 + sqrt(disc)) / (2.0 * r2_d) else 2.0 / (3.0 * r2_d)
      }
    }
  } else {
    mult <- if (mating == "monogamy") 2.0 else 1.0
    coeff <- mult * ((1.0 - c_rec)^2 + c_rec^2) / (2.0 * c_rec * (2.0 - c_rec))
    coeff / r2_d
  }
}

ld_ne_ref <- function(G, p_crit = 0.02, mating = "random", c_rec = 0.5,
                      ci_method = "jackknife", level = 0.95) {
  L <- ncol(G)
  keep <- integer(0)
  for (j in seq_len(L)) {
    col <- G[!is.na(G[, j]), j]
    if (length(col) >= 4L) {
      p <- sum(col) / (2.0 * length(col))
      maf <- min(p, 1.0 - p)
      if (maf >= p_crit && maf > 0.0) keep <- c(keep, j)
    }
  }
  m <- length(keep)
  pair_r2 <- numeric(0); pair_bias <- numeric(0); pair_S <- numeric(0)
  pair_i <- integer(0); pair_j <- integer(0)

  for (a in seq_len(m - 1L)) {
    for (b in seq(a + 1L, m)) {
      ga <- G[, keep[a]]; gb <- G[, keep[b]]
      ok <- !is.na(ga) & !is.na(gb)
      S <- sum(ok)
      if (S < 4L) next
      xa <- ga[ok]; xb <- gb[ok]
      pA <- sum(xa) / (2.0 * S); pB <- sum(xb) / (2.0 * S)
      if (min(pA, 1 - pA) < p_crit || min(pB, 1 - pB) < p_crit) next
      hA <- mean(xa == 2); hB <- mean(xb == 2)
      DA <- pA * (1 - pA) + (hA - pA^2)
      DB <- pB * (1 - pB) + (hB - pB^2)
      if (DA <= 1e-12 || DB <= 1e-12) next
      delta_AB <- (S / (S - 1.0)) * (sum(xa * xb) / (2.0 * S) - 2.0 * pA * pB)
      r2 <- delta_AB^2 / (DA * DB)
      pair_r2 <- c(pair_r2, r2)
      pair_bias <- c(pair_bias, waples_exp_r2(S))
      pair_S <- c(pair_S, S)
      pair_i <- c(pair_i, a)
      pair_j <- c(pair_j, b)
    }
  }

  w_tot <- sum(pair_S)
  r2_hat <- sum(pair_S * pair_r2) / w_tot
  r2_exp <- sum(pair_S * pair_bias) / w_tot
  r2_drift <- r2_hat - r2_exp
  n_pairs <- length(pair_r2)
  S_harm <- n_pairs / sum(1.0 / pair_S)
  ne_val <- r2_to_ne_ref(r2_drift, S_harm, mating, c_rec)

  alpha <- 1.0 - level
  if (ci_method == "jackknife" && m >= 4L) {
    jk_vals <- numeric(m)
    for (drop in seq_len(m)) {
      sel <- pair_i != drop & pair_j != drop
      jk_vals[drop] <- sum(pair_S[sel] * (pair_r2[sel] - pair_bias[sel])) / sum(pair_S[sel])
    }
    jk_var <- ((m - 1.0) / m) * sum((jk_vals - mean(jk_vals))^2)
    t_crit <- qt(1.0 - alpha / 2.0, df = m - 1L)
    ci_low <- r2_to_ne_ref(r2_drift + t_crit * sqrt(jk_var), S_harm, mating, c_rec)
    ci_high <- r2_to_ne_ref(r2_drift - t_crit * sqrt(jk_var), S_harm, mating, c_rec)
  } else {
    nu <- n_pairs
    r2_low <- (nu * r2_hat) / qchisq(1.0 - alpha / 2.0, df = nu)
    r2_high <- (nu * r2_hat) / qchisq(alpha / 2.0, df = nu)
    ci_low <- r2_to_ne_ref(r2_high - r2_exp, S_harm, mating, c_rec)
    ci_high <- r2_to_ne_ref(r2_low - r2_exp, S_harm, mating, c_rec)
  }

  list(r2_hat = r2_hat, r2_expected_sample = r2_exp, r2_drift = r2_drift,
       ne = encode_scalar(ne_val), ci_lower = encode_scalar(ci_low),
       ci_upper = encode_scalar(ci_high),
       n_pairs = n_pairs, mean_sample_size = S_harm)
}

# Generate deterministic correlated genotype matrices (S >= 30 and S < 30, with NAs)
set.seed(202604)
sim_ld_geno <- function(n_ind, n_loci, n_founders = 10L) {
  f_a1 <- matrix(rbinom(n_founders * n_loci, 1, 0.45), n_founders, n_loci)
  f_a2 <- matrix(rbinom(n_founders * n_loci, 1, 0.45), n_founders, n_loci)
  g <- matrix(0L, n_ind, n_loci)
  for (i in seq_len(n_ind)) {
    p1 <- sample.int(n_founders, 1)
    p2 <- sample.int(n_founders, 1)
    pick1 <- rbinom(n_loci, 1, 0.5)
    pick2 <- rbinom(n_loci, 1, 0.5)
    a1 <- ifelse(pick1 == 1L, f_a1[p1, ], f_a2[p1, ])
    a2 <- ifelse(pick2 == 1L, f_a1[p2, ], f_a2[p2, ])
    g[i, ] <- a1 + a2
  }
  g[2, 3] <- NA_integer_; g[7, 5] <- NA_integer_; g[12, 1] <- NA_integer_
  g
}

G_large <- sim_ld_geno(42L, 10L, n_founders = 10L)
G_small <- sim_ld_geno(22L, 10L, n_founders = 8L)

ld_ref <- list(
  G_large = unname(G_large),
  G_small = unname(G_small),
  large_random_jk = ld_ne_ref(G_large, p_crit = 0.02, mating = "random", ci_method = "jackknife"),
  large_random_param = ld_ne_ref(G_large, p_crit = 0.02, mating = "random", ci_method = "parametric"),
  large_monogamy_jk = ld_ne_ref(G_large, p_crit = 0.02, mating = "monogamy", ci_method = "jackknife"),
  large_linked_c02 = ld_ne_ref(G_large, p_crit = 0.02, mating = "random", c_rec = 0.2,
                               ci_method = "parametric"),
  small_random_jk = ld_ne_ref(G_small, p_crit = 0.02, mating = "random", ci_method = "jackknife"),
  small_monogamy_jk = ld_ne_ref(G_small, p_crit = 0.02, mating = "monogamy", ci_method = "jackknife")
)

# ==============================================================================
# 5. Wright-Malecot tabular pedigree kinship/inbreeding + VanRaden (2008) GRM
# ==============================================================================

# 12-individual pedigree spanning generations 0..3 with half-sib, full-sib, and
# backcross inbreeding loops (intentionally scrambled row order)
ped_id   <- c(10L, 1L, 12L, 2L, 5L, 3L, 8L, 4L, 6L, 9L, 7L, 11L)
ped_sire <- c( 6L, 0L, 10L, 0L, 1L, 0L, 5L, 0L, 1L, 7L, 3L,  8L)
ped_dam  <- c( 9L, 0L, 11L, 0L, 2L, 0L, 6L, 0L, 4L, 8L, 4L,  9L)

# Topological sort + exact tabular kinship
n_ped <- length(ped_id)
id_map <- setNames(seq_len(n_ped), as.character(ped_id))
s_idx <- ifelse(ped_sire == 0L, 0L, unname(id_map[as.character(ped_sire)]))
d_idx <- ifelse(ped_dam  == 0L, 0L, unname(id_map[as.character(ped_dam)]))

gen_ped <- rep(NA_integer_, n_ped)
topo <- integer(0)
while (length(topo) < n_ped) {
  for (i in seq_len(n_ped)) {
    if (!is.na(gen_ped[i])) next
    s_ok <- (s_idx[i] == 0L) || !is.na(gen_ped[s_idx[i]])
    d_ok <- (d_idx[i] == 0L) || !is.na(gen_ped[d_idx[i]])
    if (s_ok && d_ok) {
      gen_ped[i] <- if (s_idx[i] == 0L && d_idx[i] == 0L) 0L else
        1L + max(if (s_idx[i] == 0L) -1L else gen_ped[s_idx[i]],
                 if (d_idx[i] == 0L) -1L else gen_ped[d_idx[i]])
      topo <- c(topo, i)
    }
  }
}

K_ped <- matrix(0.0, n_ped, n_ped)
done <- integer(0)
for (i in topo) {
  si <- s_idx[i]; di <- d_idx[i]
  for (j in done) {
    ks <- if (si == 0L) 0.0 else K_ped[si, j]
    kd <- if (di == 0L) 0.0 else K_ped[di, j]
    K_ped[i, j] <- 0.5 * (ks + kd)
    K_ped[j, i] <- K_ped[i, j]
  }
  Fi <- if (si == 0L || di == 0L) 0.0 else K_ped[si, di]
  K_ped[i, i] <- 0.5 * (1.0 + Fi)
  done <- c(done, i)
}
F_ped <- 2.0 * diag(K_ped) - 1.0
g0 <- min(gen_ped); gT <- max(gen_ped)
F0_ped <- mean(F_ped[gen_ped == g0])
FT_ped <- mean(F_ped[gen_ped == gT])
dF_ped <- 1.0 - ((1.0 - FT_ped) / (1.0 - F0_ped))^(1.0 / (gT - g0))
ne_i_ped <- 1.0 / (2.0 * dF_ped)

# VanRaden (2008) Method 1 GRM on G_large
vanraden_ref <- function(G) {
  p <- colMeans(G, na.rm = TRUE) / 2.0
  Z <- sweep(G, 2, 2.0 * p, "-")
  Z[is.na(Z)] <- 0.0
  GRM <- (Z %*% t(Z)) / (2.0 * sum(p * (1.0 - p)))
  0.5 * (GRM + t(GRM))
}
grm_ref <- vanraden_ref(G_large)

ped_grm_ref <- list(
  ped_id = ped_id,
  ped_sire = ped_sire,
  ped_dam = ped_dam,
  generations = gen_ped,
  kinship = unname(K_ped),
  inbreeding = as.numeric(F_ped),
  delta_F = dF_ped,
  ne_inbreeding = ne_i_ped,
  grm = unname(grm_ref),
  genomic_inbreeding = as.numeric(diag(grm_ref) - 1.0)
)

# ==============================================================================
# 6. SFS Watterson theta_W, Tajima pi & D, Fu & Li D*/F*, and historical Ne
# ==============================================================================

sfs_ref_calc <- function(counts, n, L, folded, mu) {
  i <- seq_along(counts)
  a1 <- sum(1.0 / seq_len(n - 1L))
  a2 <- sum(1.0 / (seq_len(n - 1L)^2))
  S <- sum(counts)
  theta_w <- S / (a1 * L)
  pi_val <- sum(i * (n - i) * counts) / (0.5 * n * (n - 1.0) * L)

  b1 <- (n + 1.0) / (3.0 * (n - 1.0))
  b2 <- 2.0 * (n^2 + n + 3.0) / (9.0 * n * (n - 1.0))
  c1 <- b1 - 1.0 / a1
  c2 <- b2 - (n + 2.0) / (a1 * n) + a2 / (a1^2)
  e1 <- c1 / a1
  e2 <- c2 / (a1^2 + a2)
  taj_d <- (pi_val * L - S / a1) / sqrt(e1 * S + e2 * S * (S - 1.0))

  an <- a1; bn <- a2; an1 <- an + 1.0 / n
  cn <- 2.0 * (n * an - 2.0 * (n - 1.0)) / ((n - 1.0) * (n - 2.0))
  dn <- cn + (n - 2.0) / ((n - 1.0)^2) +
    (2.0 / (n - 1.0)) * (1.5 - (2.0 * an1 - 3.0) / (n - 2.0) - 1.0 / n)
  eta1 <- if (folded) counts[1] else (counts[1] + counts[length(counts)])
  vD_star <- (((n / (n - 1.0))^2) * bn + an^2 * dn -
                2.0 * (n * an * (an + 1.0)) / ((n - 1.0)^2)) / (an^2 + bn)
  uD_star <- (n / (n - 1.0)) * (an - n / (n - 1.0)) - vD_star
  D_star <- ((n / (n - 1.0)) * S - an * eta1) / sqrt(uD_star * S + vD_star * S^2)

  vF_star <- ((2 * n^3 + 110 * n^2 - 255 * n + 153) / (9 * n^2 * (n - 1)) +
                (2 * (n - 1) * an) / n^2 - 8 * bn / n) / (an^2 + bn)
  uF_star <- ((4 * n^2 + 19 * n + 3 - 12 * (n + 1) * an1) / (3 * n * (n - 1))) / an - vF_star
  F_star <- (pi_val * L - ((n - 1) / n) * eta1) / sqrt(uF_star * S + vF_star * S^2)

  D_unf <- if (!folded) {
    xi1 <- counts[1]
    vD <- 1.0 + (an^2 / (bn + an^2)) * (cn - (n + 1.0) / (n - 1.0))
    uD <- an - 1.0 - vD
    (S - an * xi1) / sqrt(uD * S + vD * S^2)
  } else NA_real_

  list(
    counts = counts, n_samples = n, sequence_length = L, folded = folded, mu = mu,
    theta_watterson = theta_w, pi_diversity = pi_val, tajima_d = taj_d,
    fu_li_d_star = D_star, fu_li_f_star = F_star, fu_li_d_unfolded = D_unf,
    ne_coalescent = pi_val / (4.0 * mu),
    ne_mutation = theta_w / (4.0 * mu)
  )
}

sfs_unf_counts <- c(42, 23, 16, 11, 9, 8, 7, 6, 5, 4, 4, 3, 3, 3, 2, 2, 2, 1, 2)
sfs_fld_counts <- c(38, 25, 19, 15, 13, 11, 10, 9, 8, 4)

sfs_ref <- list(
  unfolded = sfs_ref_calc(sfs_unf_counts, 20L, 10000.0, FALSE, 1.5e-8),
  folded   = sfs_ref_calc(sfs_fld_counts, 20L, 10000.0, TRUE,  1.5e-8)
)

# ==============================================================================
# 7. Exact Q_T bottleneck recurrence vs. harmonic mean & calendar-time scaling
# ==============================================================================

ne_seq <- c(500.0, 500.0, 10.0, 10.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0)
T_bot <- length(ne_seq)
ret_steps <- 1.0 - 1.0 / (2.0 * ne_seq)
ret_traj <- c(1.0, cumprod(ret_steps))
Q_T <- tail(ret_traj, 1)
ne_exact_bot <- 1.0 / (2.0 * (1.0 - Q_T^(1.0 / T_bot)))
ne_harm_bot <- 1.0 / mean(1.0 / ne_seq)

cal_T <- 100.0 / 4.5
cal_Q <- (1.0 - 1.0 / (2.0 * 75.0))^cal_T

bottleneck_ref <- list(
  ne_series = ne_seq,
  generation_length = 4.5,
  cumulative_retention = Q_T,
  exact_ne = ne_exact_bot,
  harmonic_ne = ne_harm_bot,
  relative_harmonic_error = (ne_harm_bot - ne_exact_bot) / ne_exact_bot,
  retention_trajectory = ret_traj,
  calendar_years = 100.0,
  calendar_ne = 75.0,
  calendar_generations = cal_T,
  calendar_retention = cal_Q,
  section31_nes = c(50, 100, 500, 1000),
  section31_ret_100 = (1.0 - 1.0 / (2.0 * c(50, 100, 500, 1000)))^100,
  section31_ret_500 = (1.0 - 1.0 / (2.0 * c(50, 100, 500, 1000)))^500
)

# ==============================================================================
# 8. Hossjer-Laikre-Ryman (2016) IBD eigenvalue Ne & Whitlock-Barton (1997) Ne
# ==============================================================================

structured_ne_ref <- function(deme_sizes, M, local_ne, ploidy = 2.0) {
  d <- length(deme_sizes)
  pair_idx <- function(i, j) {
    a <- min(i, j); b <- max(i, j)
    (a - 1L) * d - ((a - 1L) * (a - 2L)) %/% 2L + (b - a + 1L)
  }
  m <- d * (d + 1L) %/% 2L
  Tmat <- matrix(0.0, m, m)
  keep_vec <- 1.0 - 1.0 / (ploidy * local_ne)
  for (i in seq_len(d)) {
    for (j in seq(i, d)) {
      row <- pair_idx(i, j)
      for (k in seq_len(d)) {
        for (l in seq_len(d)) {
          col <- pair_idx(k, l)
          keep <- if (k == l) keep_vec[k] else 1.0
          Tmat[row, col] <- Tmat[row, col] + M[i, k] * M[j, l] * keep
        }
      }
    }
  }
  eg <- eigen(Tmat)
  rvals <- Re(eg$values)
  idx <- which.max(rvals)
  lam_max <- rvals[idx]
  hvec <- Re(eg$vectors[, idx])
  if (sum(hvec) < 0.0) hvec <- -hvec
  hvec <- pmax(0.0, hvec)
  H_mat <- matrix(0.0, d, d)
  for (i in seq_len(d)) {
    for (j in seq(i, d)) {
      H_mat[i, j] <- hvec[pair_idx(i, j)]
      H_mat[j, i] <- H_mat[i, j]
    }
  }
  w <- deme_sizes / sum(deme_sizes)
  H_S <- sum(w * diag(H_mat))
  H_T <- as.numeric(t(w) %*% H_mat %*% w)
  fst <- 1.0 - H_S / H_T

  egM <- eigen(t(M))
  idxM <- which.min(abs(egM$values - 1.0))
  v <- Re(egM$vectors[, idxM])
  if (sum(v) < 0.0) v <- -v
  v <- pmax(0.0, v)
  v <- v / sum(v)

  ne_glob <- 1.0 / (ploidy * (1.0 - lam_max))
  ne_loc <- 1.0 / (ploidy * sum(w / (ploidy * local_ne)))
  ne_wb <- 1.0 / sum((v^2) / local_ne)
  ne_wright <- sum(local_ne) / (1.0 - fst)

  list(
    deme_sizes = deme_sizes,
    migration = unname(M),
    local_ne = local_ne,
    ibd_matrix = unname(Tmat),
    leading_eigenvalue = lam_max,
    global_eigenvalue_ne = ne_glob,
    local_eigenvalue_ne = ne_loc,
    fst = fst,
    reproductive_values = v,
    whitlock_barton_ne = ne_wb,
    wright_island_ne = ne_wright,
    variance_ne = ne_wb / (1.0 - fst)
  )
}

M_island <- matrix(c(0.96, 0.02, 0.02,
                     0.02, 0.96, 0.02,
                     0.02, 0.02, 0.96), nrow = 3, byrow = TRUE)
M_ss <- matrix(c(0.95, 0.03, 0.02,
                 0.22, 0.73, 0.05,
                 0.18, 0.07, 0.75), nrow = 3, byrow = TRUE)

structured_ref <- list(
  island_3deme = structured_ne_ref(c(100.0, 100.0, 100.0), M_island, c(100.0, 100.0, 100.0)),
  source_sink_3deme = structured_ne_ref(c(25.0, 150.0, 200.0), M_ss, c(20.0, 90.0, 120.0))
)

# ==============================================================================
# 9. Hansen-Houle (2008) G-matrix evolvability & directional N_{e,adapt}(E)
# ==============================================================================

G_cor3 <- matrix(c(1.60,  0.55, -0.25,
                   0.55,  0.90,  0.30,
                  -0.25,  0.30,  0.70), nrow = 3, byrow = TRUE)
beta3 <- c(1.2, -0.5, 0.8)
u3 <- beta3 / sqrt(sum(beta3^2))

A_E_ref <- as.numeric(t(beta3) %*% G_cor3 %*% beta3)
lande_ref <- as.numeric(G_cor3 %*% beta3)
ev_ref <- as.numeric(t(u3) %*% G_cor3 %*% u3)
cond_ev_ref <- 1.0 / as.numeric(t(u3) %*% solve(G_cor3) %*% u3)
aut_ref <- cond_ev_ref / ev_ref
int_ref <- 1.0 - aut_ref
resp_ref <- sqrt(sum((G_cor3 %*% u3)^2))
mean_ev_ref <- sum(diag(G_cor3)) / 3.0
egG <- eigen(G_cor3, symmetric = TRUE)
gmax_align_ref <- abs(sum(egG$vectors[, 1] * u3))

# Anisotropic drift replicates: axis 1 loses more variance than axes 2-3
V <- egG$vectors
L1 <- diag(egG$values * c(0.970, 0.992, 0.996))
L2 <- diag(egG$values * c(0.976, 0.990, 0.994))
G_rep1 <- V %*% L1 %*% t(V); G_rep1 <- 0.5 * (G_rep1 + t(G_rep1))
G_rep2 <- V %*% L2 %*% t(V); G_rep2 <- 0.5 * (G_rep2 + t(G_rep2))
a_next_mean <- 0.5 * (as.numeric(t(beta3) %*% G_rep1 %*% beta3) +
                      as.numeric(t(beta3) %*% G_rep2 %*% beta3))
tr_next_mean <- 0.5 * (sum(diag(G_rep1)) + sum(diag(G_rep2)))
ne_adapt_ref <- A_E_ref / (2.0 * (A_E_ref - a_next_mean))
ne_av_ref <- sum(diag(G_cor3)) / (2.0 * (sum(diag(G_cor3)) - tr_next_mean))

# Singular rank-2 PSD G-matrix
G_sing3 <- matrix(c(1.2, 0.4, 0.0,
                    0.4, 0.8, 0.0,
                    0.0, 0.0, 0.0), nrow = 3, byrow = TRUE)
beta_in_range <- c(1.0, 0.5, 0.0)
u_in <- beta_in_range / sqrt(sum(beta_in_range^2))
cond_in_range <- 1.0 / as.numeric(t(u_in[1:2]) %*% solve(G_sing3[1:2, 1:2]) %*% u_in[1:2])

qg_ref <- list(
  G = unname(G_cor3),
  beta = beta3,
  adaptive_variance = A_E_ref,
  lande_response = lande_ref,
  evolvability = ev_ref,
  conditional_evolvability = cond_ev_ref,
  autonomy = aut_ref,
  integration = int_ref,
  respondability = resp_ref,
  mean_evolvability = mean_ev_ref,
  gmax_alignment = gmax_align_ref,
  G_rep1 = unname(G_rep1),
  G_rep2 = unname(G_rep2),
  ne_adapt = ne_adapt_ref,
  ne_av = ne_av_ref,
  G_singular = unname(G_sing3),
  beta_in_range = beta_in_range,
  cond_ev_in_range = cond_in_range
)

# ==============================================================================
# Write provenance-stamped JSON output
# ==============================================================================

out <- list(
  provenance = list(
    generator = "validation/validate_ne.R",
    r_version = R.version.string,
    popbio_version = as.character(packageVersion("popbio")),
    deSolve_version = as.character(packageVersion("deSolve")),
    jsonlite_version = as.character(packageVersion("jsonlite"))
  ),
  mpm_popbio = list(
    whale = mpm_whale,
    lefkovitch_3stage = mpm_lefkovitch,
    iteroparous_1stage = mpm_iter
  ),
  eco_evo_desolve = list(
    constant_va = list(
      times = as.numeric(sol_const[, "time"]),
      N = as.numeric(sol_const[, "N"]),
      z = as.numeric(sol_const[, "z"]),
      va = as.numeric(sol_const[, "va"]),
      F = as.numeric(sol_const[, "F"]),
      steady_state_lag = L_star_ref,
      long_term_growth_rate = r_star_ref,
      critical_speed = c_crit_ref
    ),
    coupled_bulmer_inbreeding = list(
      times = as.numeric(sol_coupled[, "time"]),
      N = as.numeric(sol_coupled[, "N"]),
      z = as.numeric(sol_coupled[, "z"]),
      va = as.numeric(sol_coupled[, "va"]),
      F = as.numeric(sol_coupled[, "F"])
    )
  ),
  temporal_ne = temporal_ref,
  ld_ne = ld_ref,
  pedigree_grm = ped_grm_ref,
  sfs = sfs_ref,
  bottleneck = bottleneck_ref,
  structured = structured_ref,
  quantitative_genetics = qg_ref
)

out_path <- file.path("validation", "reference_results.json")
write_json(out, out_path, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null")
cat("Wrote cross-language reference benchmarks to", out_path, "\n")
