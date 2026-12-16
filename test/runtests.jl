using Test
using Aqua
using Distributions: Binomial
using EcologicalInterfaces
using EffectivePopulationSize
using LinearAlgebra
using Random: Xoshiro
using Statistics: mean, var
using Tables

# Helper: simulate ideal diploid Wright-Fisher population over `n_gen` generations
# across `n_loci` independent biallelic loci, returning final allele frequencies and genotypes.
function _sim_wf_genotypes(rng, N::Int, n_loci::Int, n_gen::Int; p0::Float64 = 0.5)
    # Track explicit diploid individuals (N x n_loci, each allele in {0, 1})
    a1 = Matrix{Int8}(undef, N, n_loci)
    a2 = Matrix{Int8}(undef, N, n_loci)
    for j in 1:n_loci, i in 1:N
        a1[i, j] = rand(rng) < p0 ? Int8(1) : Int8(0)
        a2[i, j] = rand(rng) < p0 ? Int8(1) : Int8(0)
    end
    p_init = Float64[(sum(a1[:, j]) + sum(a2[:, j])) / (2.0 * N) for j in 1:n_loci]

    b1 = similar(a1)
    b2 = similar(a2)
    for _ in 1:n_gen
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
    end
    p_final = Float64[(sum(a1[:, j]) + sum(a2[:, j])) / (2.0 * N) for j in 1:n_loci]
    geno = Int8.(a1 .+ a2)
    return (; p_init, p_final, geno)
end

@testset "EffectivePopulationSize.jl" begin
    @testset "Aqua.jl package hygiene" begin
        Aqua.test_all(
            EffectivePopulationSize; ambiguities = true, unbound_args = true,
            undefined_exports = true, stale_deps = true, deps_compat = true,
            piracies = true, persistent_tasks = true
        )
    end

    @testset "Re-exports, custom definitions, and error types" begin
        @test EffectivePopulationSize.effective_size === EcologicalInterfaces.effective_size
        @test EffectivePopulationSize.evaluate_resilience ===
            EcologicalInterfaces.evaluate_resilience
        @test EffectivePopulationSize.adaptive_variance ===
            EcologicalInterfaces.adaptive_variance
        @test EffectivePopulationSize.cumulative_effective_size ===
            EcologicalInterfaces.cumulative_effective_size

        def_ld = LinkageDisequilibriumEffectiveSize(;
            mating_system = :monogamy, p_crit = 0.05,
            recombination_rate = 0.5
        )
        @test def_ld isa AbstractEffectiveSizeDefinition
        @test_throws EffectiveSizeDomainError LinkageDisequilibriumEffectiveSize(;
            mating_system = :invalid
        )
        @test_throws EffectiveSizeDomainError LinkageDisequilibriumEffectiveSize(;
            p_crit = 0.5
        )

        def_demo = DemographicEffectiveSize(; sex_ratio = 0.5, offspring_variance_ratio = 1.0)
        est_demo = effective_size(def_demo, 100.0)
        @test est_demo.value ≈ 100.0
        est_skew = effective_size(
            DemographicEffectiveSize(;
                sex_ratio = 0.2,
                offspring_variance_ratio = 3.0
            ),
            100.0
        )
        @test est_skew.value ≈ 100.0 * (4 * 0.2 * 0.8) * (2 / 4)

        def_fix = FixedEffectiveSize(42.0)
        est_fix = effective_size(def_fix, 1000.0)
        @test est_fix.value == 42.0
        @test est_fix.source === :imposed

        @test effective_size_from_estimate(est_fix) == FixedEffectiveSize(42.0)
        @test effective_size_from_estimate(est_fix; census_size = 210.0) ==
            ProportionalEffectiveSize(0.2)
        @test_throws EffectiveSizeDomainError effective_size_from_estimate(
            EffectiveSizeEstimate(
                NaN,
                NaN,
                VarianceEffectiveSize()
            )
        )

        # Unloaded weak-dependency stubs throw MissingEffectiveSizeExtensionError
        @test_throws MissingEffectiveSizeExtensionError demographic_ne_from_mpm(nothing)
        @test_throws MissingEffectiveSizeExtensionError demographic_ne_from_ipm(nothing)
        @test_throws MissingEffectiveSizeExtensionError pva_inbreeding_coupling(est_fix)
        @test_throws MissingEffectiveSizeExtensionError pva_extinction_vortex_spec(
            nothing,
            est_fix
        )
        @test_throws MissingEffectiveSizeExtensionError pva_genetic_rescue_spec(
            nothing,
            est_fix
        )
        @test_throws MissingEffectiveSizeExtensionError monitoring_ne_precision(nothing)
        @test_throws MissingEffectiveSizeExtensionError effective_size_from_monitoring(nothing)
        @test_throws MissingEffectiveSizeExtensionError eco_evo_recovery_profile(nothing)
        @test_throws MissingEffectiveSizeExtensionError eco_evo_jacobian_profile(EcoEvoMovingOptimumModel())
        @test_throws MissingEffectiveSizeExtensionError eco_evo_utility(:persisted)
        @test_throws MissingEffectiveSizeExtensionError eco_evo_decision_problem(
            EcoEvoMovingOptimumModel(),
            [
                :a =>
                    no_intervention,
            ]
        )
        @test_throws MissingEffectiveSizeExtensionError eco_evo_evpi(
            EcoEvoMovingOptimumModel(),
            [:a => no_intervention];
            draws = [(;)]
        )
    end

    @testset "Neutral Wright-Fisher calibration: variance, heterozygosity & temporal N_{e,V}" begin
        rng = Xoshiro(2026)
        N_true = 50
        n_loci = 400
        # 1-generation allele-frequency variance calibration
        p0 = fill(0.4, n_loci)
        p1 = [rand(rng, Binomial(2 * N_true, 0.4)) / (2.0 * N_true) for _ in 1:n_loci]
        emp_var = var(p1 .- p0)
        theo_var = 0.4 * 0.6 / (2.0 * N_true)
        @test isapprox(emp_var, theo_var; rtol = 0.2)

        # Multi-generation heterozygosity decay calibration (10 generations)
        T = 10
        p_curr = copy(p0)
        for _ in 1:T
            for j in 1:n_loci
                p_curr[j] = rand(rng, Binomial(2 * N_true, p_curr[j])) / (2.0 * N_true)
            end
        end
        H0 = mean(2.0 .* p0 .* (1.0 .- p0))
        HT = mean(2.0 .* p_curr .* (1.0 .- p_curr))
        @test isapprox(HT / H0, (1.0 - 1.0 / (2.0 * N_true))^T; rtol = 0.1)

        # Plan II temporal sampling (independent samples of S = 100 diploids)
        S0, St = 100, 100
        x_obs = [rand(rng, Binomial(2 * S0, p0[j])) / (2.0 * S0) for j in 1:n_loci]
        y_obs = [rand(rng, Binomial(2 * St, p_curr[j])) / (2.0 * St) for j in 1:n_loci]
        samp_p2 = TemporalAlleleSample(x_obs, y_obs, S0, St, T; sampling_plan = 2)

        res_jr = temporal_ne(samp_p2; method = :jorde_ryman)
        res_nt = temporal_ne(samp_p2; method = :nei_tajima)
        res_pk = temporal_ne(samp_p2; method = :pollak)
        res_ex = temporal_ne(samp_p2; method = :jorde_ryman, exact_drift = true)

        @test 35.0 < res_jr.estimate.value < 70.0
        @test 35.0 < res_nt.estimate.value < 70.0
        @test 35.0 < res_pk.estimate.value < 70.0
        @test res_ex.estimate.value < res_jr.estimate.value # exact drift corrects finite-t saturation
        @test res_jr.ci.lower <= N_true <= res_jr.ci.upper
        @test ne_ci(res_jr) == res_jr.ci

        # Dispatch via EcologicalInterfaces.effective_size
        est_ei = effective_size(VarianceEffectiveSize(), samp_p2; method = :jorde_ryman)
        @test est_ei.value ≈ res_jr.estimate.value

        # Plan I complete census (S0 = St = N_true, sampling error cancels exactly!)
        samp_p1 = TemporalAlleleSample(
            p0, p_curr, N_true, N_true, T; sampling_plan = 1,
            census_size = N_true
        )
        res_p1 = temporal_ne(samp_p1; method = :nei_tajima)
        @test 35.0 < res_p1.estimate.value < 70.0
        @test_throws EffectiveSizeDomainError TemporalAlleleSample(
            p0, p_curr, 20, 20, T;
            sampling_plan = 1
        )

        # Multiallelic loci support
        f0_multi = [[0.25, 0.25, 0.25, 0.25], [0.5, 0.3, 0.2]]
        ft_multi = [[0.3, 0.2, 0.28, 0.22], [0.44, 0.34, 0.22]]
        samp_multi = TemporalAlleleSample(f0_multi, ft_multi, 200, 200, 5; sampling_plan = 2)
        res_m = temporal_ne(samp_multi; method = :jorde_ryman)
        @test res_m.df == 5.0
        @test res_m.n_loci == 2
        @test res_m.estimate.value > 0.0

        # Pure sampling noise -> F' <= 0 -> Inf estimate cleanly handled
        samp_zero = TemporalAlleleSample(fill(0.5, 50), fill(0.5, 50), 20, 20, 5)
        res_zero = temporal_ne(samp_zero; method = :jorde_ryman)
        @test isinf(res_zero.estimate.value)
        @test res_zero.estimate.retention_rate == 1.0
    end

    @testset "Linkage disequilibrium (LD) N_e calibration" begin
        rng = Xoshiro(77)
        # Small ideal diploid population N = 35 simulated for 4 generations to establish LD
        sim_small = _sim_wf_genotypes(rng, 35, 45, 4; p0 = 0.5)
        gm_small = GenotypeMatrix(sim_small.geno)
        res_ld = ld_ne(gm_small; p_crit = 0.05, mating_system = :random, ci_method = :jackknife)
        @test res_ld.n_pairs > 100
        @test 15.0 < res_ld.estimate.value < 80.0
        @test res_ld.ci.method === :jackknife
        @test res_ld.ci.lower < res_ld.estimate.value < res_ld.ci.upper

        # Parametric CI and monogamy mating system (roughly 2x random mating Ne)
        res_param = ld_ne(gm_small; p_crit = 0.05, ci_method = :parametric)
        @test res_param.ci.method === :parametric
        res_mono = ld_ne(gm_small; p_crit = 0.05, mating_system = :monogamy)
        @test res_mono.estimate.value > 1.5 * res_ld.estimate.value

        # Missing genotypes supported cleanly
        geno_miss = Matrix{Union{Missing, Int}}(sim_small.geno)
        geno_miss[1, 1] = missing
        geno_miss[2, 3] = missing
        gm_miss = GenotypeMatrix(geno_miss)
        est_miss = effective_size(
            LinkageDisequilibriumEffectiveSize(; p_crit = 0.05),
            gm_miss
        )
        @test isfinite(est_miss.value) && est_miss.value > 0.0

        # Independent HWE genotypes (effective infinite Ne) -> very large or Inf LD Ne
        geno_inf = [rand(rng, Binomial(2, 0.5)) for _ in 1:200, _ in 1:30]
        res_inf = ld_ne(GenotypeMatrix(geno_inf); p_crit = 0.05)
        @test res_inf.estimate.value > 200.0 || isinf(res_inf.estimate.value)
    end

    @testset "Pedigree kinship/inbreeding, VanRaden GRM, ROH & classical breeding corrections" begin
        # Textbook full-sib mating: founders 1, 2 -> full sibs 3, 4 -> offspring 5 (F = 0.25)
        # Supply out of topological order to test automatic DAG sorting!
        ped_fs = PedigreeData([5, 3, 4, 1, 2], [3, 1, 1, 0, 0], [4, 2, 2, 0, 0])
        K_fs = pedigree_kinship(ped_fs)
        F_fs = pedigree_inbreeding(ped_fs)
        @test F_fs[1] ≈ 0.25 # individual 5 is at index 1
        @test F_fs[2] ≈ 0.0
        @test F_fs[4] ≈ 0.0
        @test K_fs[2, 3] ≈ 0.25 # kinship of full sibs 3 and 4
        @test K_fs[1, 1] ≈ 0.625 # (1 + 0.25) / 2

        # Half-sib mating: founders 1, 2, 3 -> half sibs 4 (1x2) and 5 (1x3) -> offspring 6 (F = 0.125)
        ped_hs = PedigreeData(1:6, [0, 0, 0, 1, 1, 4], [0, 0, 0, 2, 3, 5])
        F_hs = pedigree_inbreeding(ped_hs)
        @test F_hs[6] ≈ 0.125

        # Selfing: founder 1 -> offspring 2 (1x1, F = 0.5) -> offspring 3 (2x2, F = 0.75)
        ped_self = PedigreeData(1:3, [0, 1, 2], [0, 1, 2])
        @test pedigree_inbreeding(ped_self) ≈ [0.0, 0.5, 0.75]
        est_self = effective_size(InbreedingEffectiveSize(), ped_self)
        @test est_self.value ≈ 1.0 # Delta F = 0.5 -> N_{e,I} = 1 / (2 * 0.5) = 1.0

        # Cycle detection
        @test_throws EffectiveSizeDomainError PedigreeData([1, 2], [2, 1], [0, 0])

        # Multi-generation random-mating pedigree simulation (N = 20 over 8 generations)
        rng = Xoshiro(99)
        N_ped = 20
        n_gens = 8
        ids = collect(1:(N_ped * (n_gens + 1)))
        sires = zeros(Int, length(ids))
        dams = zeros(Int, length(ids))
        gens = zeros(Int, length(ids))
        for g in 1:n_gens
            prev_start = (g - 1) * N_ped + 1
            prev_end = g * N_ped
            for k in 1:N_ped
                idx = g * N_ped + k
                sires[idx] = rand(rng, prev_start:prev_end)
                dams[idx] = rand(rng, prev_start:prev_end)
                gens[idx] = g
            end
        end
        ped_sim = PedigreeData(ids, sires, dams; generation = gens)
        est_ped = effective_size(InbreedingEffectiveSize(), ped_sim)
        @test 12.0 < est_ped.value < 32.0

        # Inbreeding trajectory dispatch (via piracy-free InbreedingSeries)
        F_traj = [1.0 - (1.0 - 1.0 / 100.0)^t for t in 0:10]
        @test inbreeding_rate(F_traj) ≈ 0.01 atol = 1.0e-12
        @test effective_size(InbreedingEffectiveSize(), InbreedingSeries(F_traj)).value ≈
            50.0 atol = 1.0e-10

        # VanRaden GRM & genomic inbreeding & ROH
        geno0 = _sim_wf_genotypes(Xoshiro(11), 60, 80, 1; p0 = 0.5).geno
        gm0 = GenotypeMatrix(geno0)
        grm0 = vanraden_grm(gm0)
        @test size(grm0) == (60, 60)
        @test maximum(abs.(grm0 .- transpose(grm0))) < 1.0e-12
        @test abs(mean(genomic_inbreeding(grm0))) < 0.15
        @test length(genomic_inbreeding(gm0; method = :excess_homozygosity)) == 60
        @test rohs_inbreeding([1.5e6, 2.5e6], 1.0e8) ≈ 0.04
        @test rohs_inbreeding([[1.0e6], [4.0e6]], 1.0e8) ≈ [0.01, 0.04]

        # GRM-based temporal inbreeding N_{e,I} (via piracy-free GenomicRelationshipMatrix)
        grm_start = GenomicRelationshipMatrix(Matrix{Float64}(I, 20, 20)) # mean F = 0
        grm_later = GenomicRelationshipMatrix(1.05 .* Matrix{Float64}(I, 20, 20)) # mean F = 0.05 after 5 gens
        est_grm = effective_size(
            InbreedingEffectiveSize(), grm_start, grm_later;
            generations = 5
        )
        @test est_grm.value ≈ 1.0 / (2.0 * (1.0 - 0.95^(1 / 5))) atol = 1.0e-10

        # Classical demographic corrections
        @test wright_fisher_ne(100).value == 100.0
        @test sex_ratio_ne(80, 20).value ≈ 64.0
        # Growing population (N=50 -> 100, k_bar=4, Poisson V_k=4):
        # N_{e,I} reflects parent size (~50), while N_{e,V} reflects offspring size (100)!
        est_grow_I = family_size_variance_ne(50, 4.0, 4.0; type = :inbreeding)
        est_grow_V = family_size_variance_ne(50, 4.0, 4.0; type = :variance)
        @test isapprox(est_grow_I.value, 49.75; atol = 1.0e-10)
        @test isapprox(est_grow_V.value, 100.0; atol = 1.0e-10)
        # Equal family size doubles Ne
        @test family_size_variance_ne(100, 2.0, 0.0; type = :variance).value ≈ 200.0
        # Crow-Denniston reduces to sex_ratio_ne under ideal Poisson reproduction (k_bar=2, V_k=2(1-1/N))
        est_cd = crow_denniston_ne(
            80, 20, 2.0, 2.0 * (1 - 1 / 80), 2.0, 2.0 * (1 - 1 / 20);
            type = :inbreeding
        )
        @test est_cd.value ≈ sex_ratio_ne(80, 20).value atol = 1.0e-10

        # Ryman-Laikre supportive breeding N_e & neutral stocking fraction
        nc_rl, nw_rl = 20.0, 100.0
        x_star = ryman_laikre_neutral_fraction(nc_rl, nw_rl)
        @test x_star ≈ 2.0 * nc_rl / (nc_rl + nw_rl) atol = 1.0e-12
        @test ryman_laikre_ne(0.0, nc_rl, nw_rl).value ≈ nw_rl atol = 1.0e-12
        @test ryman_laikre_ne(1.0, nc_rl, nw_rl).value ≈ nc_rl atol = 1.0e-12
        @test ryman_laikre_ne(x_star, nc_rl, nw_rl).value ≈ nw_rl atol = 1.0e-10
        x_opt = nc_rl / (nc_rl + nw_rl)
        @test ryman_laikre_ne(x_opt, nc_rl, nw_rl).value ≈ nc_rl + nw_rl atol = 1.0e-10
        @test ryman_laikre_ne(0.5 * x_star, nc_rl, nw_rl).value > nw_rl
        @test ryman_laikre_ne(0.8, nc_rl, nw_rl).value < nw_rl
        @test ryman_laikre_neutral_fraction(200.0, 100.0) == 1.0
        @test ryman_laikre_neutral_fraction(100.0, 100.0) == 1.0

        def_rl_dyn = RymanLaikreEffectiveSize(;
            stocking_fraction = 0.5, ne_captive = 20.0,
            wild_ne_ratio = 0.2
        )
        @test def_rl_dyn isa AbstractEffectiveSizeDefinition
        @test def_rl_dyn.ne_wild === nothing
        est_rl_dyn = effective_size(def_rl_dyn, 500.0)
        @test est_rl_dyn.value ≈ ryman_laikre_ne(0.5, 20.0, 100.0).value atol = 1.0e-12
        @test effective_size(def_rl_dyn, 0.0).value == 0.0
        def_rl_fix = RymanLaikreEffectiveSize(0.5, 20.0, 100.0)
        @test effective_size(def_rl_fix, 10.0).value ≈ est_rl_dyn.value atol = 1.0e-12
        @test_throws EffectiveSizeDomainError RymanLaikreEffectiveSize(;
            stocking_fraction = 1.2,
            ne_captive = 20.0
        )
        @test_throws EffectiveSizeDomainError RymanLaikreEffectiveSize(;
            stocking_fraction = 0.5,
            ne_captive = 0.0
        )
        @test_throws EffectiveSizeDomainError ryman_laikre_ne(-0.1, 20.0, 100.0)
        @test_throws EffectiveSizeDomainError ryman_laikre_neutral_fraction(0.0, 100.0)

        # Haplodiploid N_e (Wright 1933 / Zayed & Packer 2005)
        N_hd = 200.0
        est_hd_eq = haplodiploid_ne(N_hd / 2.0, N_hd / 2.0)
        @test est_hd_eq.value == 0.75 * N_hd
        @test est_hd_eq.value < N_hd
        @test est_hd_eq.ploidy == 2
        @test est_hd_eq.retention_rate ≈ 1.0 - 1.0 / (2.0 * est_hd_eq.value) atol = 1.0e-12
        # Female bottlenecks reduce haplodiploid N_e more strongly than equal male bottlenecks
        # Wright (1933): 1/N_e = 4/(9 N_f) + 2/(9 N_m), i.e., N_e = 9 N_f N_m / (4 N_m + 2 N_f)
        @test haplodiploid_ne(80.0, 20.0).value ≈ 60.0 atol = 1.0e-12
        @test haplodiploid_ne(20.0, 80.0).value ≈ 40.0 atol = 1.0e-12
        @test haplodiploid_ne(20.0, 80.0).value < haplodiploid_ne(80.0, 20.0).value
        @test effective_size(HaplodiploidEffectiveSize(0.8), 100.0).value ≈ 60.0 atol = 1.0e-12
        @test effective_size(HaplodiploidEffectiveSize(0.2), 100.0).value ≈ 40.0 atol = 1.0e-12
        # Even at the maximizing sex ratio p_f = 2 - sqrt(2), N_e < N
        pf_opt = 2.0 - sqrt(2.0)
        def_hd_opt = HaplodiploidEffectiveSize(pf_opt)
        @test effective_size(def_hd_opt, N_hd).value < N_hd
        @test effective_size(def_hd_opt, N_hd).value > est_hd_eq.value
        @test effective_size(def_hd_opt, N_hd).value ≈
            N_hd * 9.0 * (3.0 - 2.0 * sqrt(2.0)) / 2.0 atol = 1.0e-12

        def_hd = HaplodiploidEffectiveSize(; female_fraction = 0.5)
        @test def_hd isa AbstractEffectiveSizeDefinition
        @test effective_size(def_hd, N_hd).value ≈ 0.75 * N_hd atol = 1.0e-12
        @test effective_size(def_hd, 80.0, 20.0).value ≈ 60.0 atol = 1.0e-12
        @test effective_size(def_hd, 20.0, 80.0).value ≈ 40.0 atol = 1.0e-12
        @test effective_size(def_hd, 0.0).value == 0.0
        @test effective_size(def_hd, 50.0, 0.0).value == 0.0
        @test_throws EffectiveSizeDomainError HaplodiploidEffectiveSize(;
            female_fraction = 0.0
        )
        @test_throws EffectiveSizeDomainError HaplodiploidEffectiveSize(;
            female_fraction = 1.0
        )
        @test_throws EffectiveSizeDomainError effective_size(def_hd, 100.0; ploidy = 1)
        @test_throws EffectiveSizeDomainError haplodiploid_ne(0.0, 50.0)
    end

    @testset "Coalescent & Site-Frequency Spectrum (SFS) N_{e,C} and N_{e,mu}" begin
        # Exact neutral equilibrium unfolded SFS: E[xi_i] = Theta / i
        n = 20
        L = 10_000.0
        mu = 1.0e-8
        ne_true = 25_000.0
        Theta = 4.0 * ne_true * mu * L # = 10.0
        xi = [Theta / i for i in 1:(n - 1)]
        sfs_unfolded = SiteFrequencySpectrum(xi, n; sequence_length = L, folded = false)
        @test watterson_theta(sfs_unfolded) ≈ Theta / L atol = 1.0e-12
        @test nucleotide_diversity(sfs_unfolded) ≈ Theta / L atol = 1.0e-12
        @test abs(tajima_d(sfs_unfolded)) < 1.0e-12
        fl = fu_li_diagnostics(sfs_unfolded)
        @test abs(fl.D_star) < 1.0e-12
        @test abs(fl.F_star) < 1.0e-12
        @test abs(fl.D_unfolded) < 1.0e-12

        # Folded SFS matches pi, theta_W, Tajima's D, Fu-Li D* & F*
        eta = [i < n - i ? (xi[i] + xi[n - i]) : xi[i] for i in 1:div(n, 2)]
        sfs_folded = SiteFrequencySpectrum(eta, n; sequence_length = L, folded = true)
        @test watterson_theta(sfs_folded) ≈ watterson_theta(sfs_unfolded) atol = 1.0e-12
        @test nucleotide_diversity(sfs_folded) ≈ nucleotide_diversity(sfs_unfolded) atol = 1.0e-12
        @test abs(tajima_d(sfs_folded)) < 1.0e-12
        @test abs(fu_li_diagnostics(sfs_folded).D_star) < 1.0e-12

        # Inversion to N_{e,C} and N_{e,mu}
        est_c = effective_size(CoalescentEffectiveSize(; mutation_rate = mu), sfs_unfolded)
        est_m = effective_size(MutationEffectiveSize(; mutation_rate = mu), sfs_unfolded)
        @test est_c.value ≈ ne_true atol = 1.0e-6
        @test est_m.value ≈ ne_true atol = 1.0e-6
        @test est_c.timescale === :historical

        # Excess singletons (population expansion) -> negative Tajima's D & Fu-Li D*
        xi_exp = copy(xi)
        xi_exp[1] *= 5.0
        sfs_exp = SiteFrequencySpectrum(xi_exp, n; sequence_length = L)
        @test tajima_d(sfs_exp) < -0.5
        @test fu_li_diagnostics(sfs_exp).D_star < -0.5

        # Excess intermediate-frequency variants (bottleneck) -> positive Tajima's D
        xi_bot = copy(xi)
        xi_bot[10] *= 15.0
        sfs_bot = SiteFrequencySpectrum(xi_bot, n; sequence_length = L)
        @test tajima_d(sfs_bot) > 0.5

        summ = sfs_summary(sfs_unfolded; mutation_rate = mu)
        @test summ.coalescent_ne.value ≈ ne_true atol = 1.0e-6
        @test summ.mutation_ne.value ≈ ne_true atol = 1.0e-6

        # Genetic sample-size planning
        plan_t = required_genetic_sample_size(
            50.0; method = :temporal, target_cv = 0.3,
            n_loci = 100, generations = 5.0
        )
        @test plan_t.feasible && plan_t.achieved_cv <= 0.3 + 1.0e-9
        plan_ld = required_genetic_sample_size(50.0; method = :ld, target_cv = 0.3, n_loci = 60)
        @test plan_ld.feasible && plan_ld.achieved_cv <= 0.3 + 1.0e-9
    end

    @testset "Temporal bottlenecks & spatially structured / metapopulation N_e" begin
        # Reproduce exact Section 3.1 retention table from briefing document
        for (ne, expected_100, expected_500) in [
                (50, 0.366, 0.0066),
                (100, 0.6058, 0.0816),
                (500, 0.9048, 0.6064),
                (1000, 0.9512, 0.7787),
            ]
            b100 = bottleneck_ne(fill(Float64(ne), 100))
            b500 = bottleneck_ne(fill(Float64(ne), 500))
            @test isapprox(b100.cumulative_retention, expected_100; atol = 1.0e-3)
            @test isapprox(b500.cumulative_retention, expected_500; atol = 1.0e-3)
            @test isapprox(b100.exact_estimate.value, ne; rtol = 1.0e-9)
        end

        # Severe bottleneck: harmonic mean overestimates exact Q_T-equivalent Ne!
        bot = bottleneck_ne([1000.0, 1000.0, 2.0, 1000.0, 1000.0]; generation_length = 4.5)
        @test bot.bottleneck_min_ne == 2.0
        @test bot.bottleneck_index == 3
        @test bot.exact_estimate.value < bot.harmonic_estimate.value
        @test bot.harmonic_estimate.value < bot.arithmetic_mean
        @test bot.calendar_duration ≈ 22.5
        @test bot.relative_harmonic_error > 0.0

        cal = bottleneck_calendar_retention(100.0, 200.0; generation_length = 2.0)
        @test cal.generations ≈ 100.0
        @test cal.retention ≈ (1.0 - 1.0 / 200.0)^100

        # Structured population: single deme matches exact Ne
        sp1 = StructuredPopulationSpec([100.0], reshape([1.0], 1, 1))
        mp1 = metapopulation_ne(sp1)
        @test mp1.global_eigenvalue_ne.value ≈ 100.0 atol = 1.0e-10
        @test mp1.fst ≈ 0.0 atol = 1.0e-12

        # Symmetric 4-deme island model (conservative migration):
        # subdivision increases global N_{e,lambda} above sum(N_i) by ~ 1 / (1 - F_ST)!
        m = 0.02
        M_isl = [i == j ? (1.0 - m) : (m / 3.0) for i in 1:4, j in 1:4]
        sp_isl = StructuredPopulationSpec(fill(50.0, 4), M_isl)
        mp_isl = metapopulation_ne(sp_isl)
        @test mp_isl.global_eigenvalue_ne.value > 200.0
        @test mp_isl.local_eigenvalue_ne.value ≈ 50.0 atol = 1.0e-10
        @test 0.0 < mp_isl.fst < 0.5
        @test isapprox(mp_isl.global_eigenvalue_ne.value, mp_isl.wright_island_ne; rtol = 0.1)
        @test effective_size(EigenvalueEffectiveSize(), sp_isl; scope = :global).value ≈
            mp_isl.global_eigenvalue_ne.value
        @test effective_size(EigenvalueEffectiveSize(), sp_isl; scope = :local).value ≈ 50.0

        # Asymmetric source-sink metapopulation (Whitlock & Barton 1997):
        # deme 1 is a small source (N=20) feeding a large sink (N=200) -> global Ne < sum(N)!
        M_ss = [
            0.98 0.02;
            0.2 0.8
        ]
        sp_ss = StructuredPopulationSpec([20.0, 200.0], M_ss)
        mp_ss = metapopulation_ne(sp_ss)
        @test mp_ss.reproductive_values[1] > 0.85
        @test mp_ss.whitlock_barton_ne < 50.0
        @test mp_ss.global_eigenvalue_ne.value < 220.0

        # Completely isolated demes (M = I): global Ne = Inf, F_ST = 1, local Ne finite
        sp_iso = StructuredPopulationSpec([50.0, 50.0], Matrix{Float64}(I, 2, 2))
        mp_iso = metapopulation_ne(sp_iso)
        @test isinf(mp_iso.global_eigenvalue_ne.value)
        @test mp_iso.fst == 1.0
        @test mp_iso.local_eigenvalue_ne.value ≈ 50.0

        # Genomic prediction cross-population transfer accuracy
        @test gp_transfer_accuracy(0.75, 0.0) == 0.75
        @test gp_transfer_accuracy(0.75, 0.3; decay_rate = 0.0) == 0.75
        @test gp_transfer_accuracy(0.8, 0.2; decay_rate = 2.5) ≈ 0.8 * exp(-0.5) atol = 1.0e-12
        @test gp_transfer_accuracy(0.8, 0.4) < gp_transfer_accuracy(0.8, 0.1)
        @test gp_transfer_accuracy(0.8, 0.2; decay_rate = 4.0) <
            gp_transfer_accuracy(0.8, 0.2; decay_rate = 1.0)
        @test gp_transfer_accuracy(0.8, mp1) == 0.8
        @test gp_transfer_accuracy(0.8, sp1) == 0.8
        @test gp_transfer_accuracy(0.8, mp_isl) ≈ gp_transfer_accuracy(0.8, mp_isl.fst) atol = 1.0e-12
        @test gp_transfer_accuracy(0.8, sp_isl) ≈ gp_transfer_accuracy(0.8, mp_isl.fst) atol = 1.0e-12
        @test gp_transfer_accuracy(0.8, mp_iso; decay_rate = 2.5) ≈ 0.8 * exp(-2.5) atol = 1.0e-12
        @test_throws EffectiveSizeDomainError gp_transfer_accuracy(-0.1, 0.2)
        @test_throws EffectiveSizeDomainError gp_transfer_accuracy(1.1, 0.2)
        @test_throws EffectiveSizeDomainError gp_transfer_accuracy(0.7, -0.01)
        @test_throws EffectiveSizeDomainError gp_transfer_accuracy(0.7, 1.01)
        @test_throws EffectiveSizeDomainError gp_transfer_accuracy(
            0.7, 0.2;
            decay_rate = -0.5
        )
    end

    @testset "Quantitative genetics, Hansen-Houle evolvability & directional N_{e,adapt}(E)" begin
        # Polygenic orientation test (Section 3.3 / 7.2 #4):
        # Equal tr(G) = 2.0, opposite alignment with beta = [1.0, 0.0]
        G_aligned = [1.8 0.0; 0.0 0.2]
        G_orthog = [0.2 0.0; 0.0 1.8]
        beta = [1.0, 0.0]

        spec_a = GeneticCovarianceSpec(G_aligned, beta; environment = :warming)
        spec_o = GeneticCovarianceSpec(G_orthog, beta; environment = :warming)
        @test tr(spec_a.G) == tr(spec_o.G) == 2.0
        @test adaptive_variance(spec_a) ≈ 1.8
        @test adaptive_variance(spec_o) ≈ 0.2
        @test lande_response(spec_a) ≈ [1.8, 0.0]
        @test lande_response(spec_o) ≈ [0.2, 0.0]
        @test g_matrix_orientation(spec_a) ≈ 1.0
        @test g_matrix_orientation(spec_o) ≈ 0.0

        # Correlated G-matrix: Hansen-Houle inequalities 0 <= c <= e <= r and a + i == 1
        G_cor = [1.0 0.7; 0.7 1.0]
        b_dir = [1.0, 0.2]
        e_v = evolvability(G_cor, b_dir)
        c_v = conditional_evolvability(G_cor, b_dir)
        a_v = autonomy(G_cor, b_dir)
        i_v = integration(G_cor, b_dir)
        r_v = respondability(G_cor, b_dir)
        @test 0.0 < c_v < e_v <= r_v
        @test a_v + i_v ≈ 1.0
        @test mean_evolvability(G_cor) ≈ 1.0

        # Singular PSD G-matrix edge cases
        G_sing = [1.0 0.0; 0.0 0.0]
        @test conditional_evolvability(G_sing, [1.0, 0.0]) ≈ 1.0
        @test conditional_evolvability(G_sing, [0.0, 1.0]) == 0.0
        @test conditional_evolvability(G_sing, [1.0, 1.0]) == 0.0

        # PSD validation rejects indefinite or asymmetric matrices
        @test_throws EffectiveSizeDomainError GeneticCovarianceSpec(
            [1.0 2.0; 2.0 1.0],
            beta
        )
        @test_throws EffectiveSizeDomainError GeneticCovarianceSpec(
            [1.0 0.5; 0.0 1.0],
            beta
        )

        # Scalar shrinkage: N_{e,adapt}(E) == N_{e,AV} == 50.0
        G_next_scalar = (1.0 - 1.0 / 100.0) .* G_aligned
        def_dir = DirectionalAdaptiveEffectiveSize(beta)
        spec_scalar = GeneticCovarianceSpec(
            G_aligned, beta;
            drift_replicates = [G_next_scalar]
        )
        est_dir = effective_size(def_dir, spec_scalar)
        est_av = effective_size(AdditiveVarianceEffectiveSize(), spec_scalar)
        @test est_dir.value ≈ 50.0 atol = 1.0e-10
        @test est_av.value ≈ 50.0 atol = 1.0e-10
        @test directional_adaptive_ne(G_aligned, G_next_scalar, beta).value ≈ 50.0 atol = 1.0e-10
        @test additive_variance_ne(G_aligned, G_next_scalar).value ≈ 50.0 atol = 1.0e-10

        # Anisotropic drift: directional N_{e,adapt}(E) differs from trace-based N_{e,AV}!
        G_next_aniso = [1.8 * (1.0 - 1.0 / 40.0) 0.0; 0.0 0.2 * (1.0 - 1.0 / 400.0)]
        spec_aniso = GeneticCovarianceSpec(G_aligned, beta; drift_replicates = [G_next_aniso])
        est_dir_aniso = effective_size(def_dir, spec_aniso)
        est_av_aniso = effective_size(AdditiveVarianceEffectiveSize(), spec_aniso)
        @test est_dir_aniso.value ≈ 20.0 atol = 1.0e-10
        @test est_av_aniso.value > est_dir_aniso.value

        # Edge cases from Section 3.3: A(E)=0, zero drift, and variance increase
        est_zeroA = directional_adaptive_ne(G_sing, [G_sing], [0.0, 1.0])
        @test isnan(est_zeroA.value) && isnan(est_zeroA.retention_rate)

        est_nodrift = directional_adaptive_ne(G_aligned, [G_aligned], beta)
        @test isinf(est_nodrift.value) && est_nodrift.retention_rate == 1.0

        G_bigger = 1.05 .* G_aligned
        est_inc = directional_adaptive_ne(G_aligned, [G_bigger], beta)
        @test isnan(est_inc.value) && est_inc.retention_rate ≈ 1.05

        # AdaptivePotentialSummary with Monte Carlo drift replicates & bootstrap CI
        rng = Xoshiro(321)
        reps = [
            begin
                f = 0.99 + 0.004 * randn(rng)
                max(0.01, f) .* G_aligned
            end
                for _ in 1:60
        ]
        spec_reps = GeneticCovarianceSpec(
            G_aligned, beta; drift_replicates = reps,
            environment = :heatwave
        )
        summ = adaptive_potential_summary(spec_reps; n_boot = 300, rng = Xoshiro(5))
        @test summ.adaptive_variance ≈ 1.8
        @test summ.ne_adapt !== nothing && isfinite(summ.ne_adapt.value)
        @test summ.retention_ci[1] < summ.retention_rate < summ.retention_ci[2]
        @test summ.ne_adapt_ci.lower <= summ.ne_adapt.value <= summ.ne_adapt_ci.upper
    end

    @testset "Coupled eco-evolutionary moving-optimum model & resilience" begin
        # Exact analytical benchmark: constant V_A (FixedEffectiveSize(Inf), V_M=0, K=Inf)
        m_bench = EcoEvoMovingOptimumModel(;
            r_max = 0.35, omega2 = 4.0, V_E = 0.5, V_M = 0.0,
            carrying_capacity = Inf, optimum_speed = 0.1,
            N0 = 100.0, z0 = 0.0, V_A0 = 0.5,
            ne_definition = FixedEffectiveSize(Inf),
            tspan = (0.0, 120.0)
        )
        L_star = steady_state_lag(m_bench)
        r_star = long_term_growth_rate(m_bench)
        c_crit = critical_speed(m_bench)
        vp = 0.5 + 0.5
        @test L_star ≈ 0.1 * (4.0 + vp) / 0.5
        @test r_star ≈ 0.35 - vp / (2.0 * 4.0) - (L_star^2) / (2.0 * 4.0)
        @test c_crit ≈ (0.5 / (4.0 + vp)) * sqrt(2.0 * 0.35 * 4.0 - vp)

        traj = simulate_eco_evo(m_bench; dt = 0.05)
        @test isapprox(traj.lag[end], L_star; atol = 1.0e-4)
        @test isapprox(traj.growth_rate[end], r_star; atol = 1.0e-4)
        @test traj.V_A[end] ≈ 0.5 atol = 1.0e-10

        # EffectivePopulationSize-002: deterministic skeleton at c = c_crit has r_star == 0; c = 0.15 unsustainable
        m_crit = EcoEvoMovingOptimumModel(;
            r_max = 0.35, omega2 = 4.0, V_E = 0.5, V_M = 0.0,
            carrying_capacity = Inf, optimum_speed = c_crit,
            N0 = 100.0, z0 = 0.0, V_A0 = 0.5,
            ne_definition = FixedEffectiveSize(Inf), tspan = (0.0, 200.0)
        )
        @test abs(long_term_growth_rate(m_crit)) < 1.0e-12
        m_unsust = EcoEvoMovingOptimumModel(;
            r_max = 0.35, omega2 = 4.0, V_E = 0.5, V_M = 0.0,
            carrying_capacity = Inf, optimum_speed = 0.15,
            N0 = 100.0, z0 = 0.0, V_A0 = 0.5,
            ne_definition = FixedEffectiveSize(Inf), tspan = (0.0, 100.0)
        )
        @test !evaluate_resilience(CriticalSpeedResilience(), m_unsust).metadata.sustainable

        # EffectivePopulationSize-003: GRM temporal Ne uses shared gen-0 base allele frequencies
        rng_wf = Xoshiro(2026)
        N_wf = 50
        L_wf = 2000
        p0 = fill(0.5, L_wf)
        G0 = [Int((rand(rng_wf) < p0[j]) + (rand(rng_wf) < p0[j])) for i in 1:N_wf, j in 1:L_wf]
        Gcurr = copy(G0)
        for _ in 1:10
            Gnext = Matrix{Int}(undef, N_wf, L_wf)
            for i in 1:N_wf
                p1 = rand(rng_wf, 1:N_wf)
                p2 = rand(rng_wf, 1:N_wf)
                for j in 1:L_wf
                    g1 = Gcurr[p1, j]
                    a1 = g1 == 2 ? 1 : (g1 == 0 ? 0 : Int(rand(rng_wf) < 0.5))
                    g2 = Gcurr[p2, j]
                    a2 = g2 == 2 ? 1 : (g2 == 0 ? 0 : Int(rand(rng_wf) < 0.5))
                    Gnext[i, j] = a1 + a2
                end
            end
            Gcurr = Gnext
        end
        est_grm_wf = effective_size(
            InbreedingEffectiveSize(), GenotypeMatrix(G0), GenotypeMatrix(Gcurr);
            generations = 10.0
        )
        @test isfinite(est_grm_wf.value)
        @test 25.0 < est_grm_wf.value < 90.0

        # CriticalSpeedResilience matches EcologicalInterfaces baseline
        cs_est = evaluate_resilience(CriticalSpeedResilience(), m_bench)
        @test cs_est.value ≈ c_crit
        @test cs_est.metadata.sustainable

        # Evolutionary rescue vs matched CRN non-evolving counterfactual!
        # Speed c = 0.15 is well below c_crit (~0.27) so evolving population tracks optimum,
        # whereas non-evolving counterfactual accumulates quadratic lag and crashes!
        m_rescue = EcoEvoMovingOptimumModel(;
            r_max = 0.45, omega2 = 4.0, V_E = 0.4, V_M = 0.01,
            carrying_capacity = 250.0, optimum_speed = 0.18,
            N0 = 120.0, z0 = 0.0, V_A0 = 0.6,
            ne_definition = ProportionalEffectiveSize(0.3),
            tspan = (0.0, 60.0)
        )
        sres = simulate_stochastic_rescue(m_rescue; n_reps = 120, rng = Xoshiro(42))
        @test sres.persistence_prob > 0.65
        @test sres.counterfactual_persistence_prob < 0.2
        @test sres.evolutionary_rescue_prob > 0.5
        @test sres.net_rescue_benefit > 0.5
        @test sres.mean_recovery_debt < sres.counterfactual_recovery_debt

        # All four EcologicalInterfaces.evaluate_resilience endpoints
        p_est = evaluate_resilience(
            PersistenceResilience(; horizon = 60.0, threshold = 1.0),
            m_rescue; n_reps = 80, rng = Xoshiro(11)
        )
        @test p_est.endpoint === :persistence_probability
        @test p_est.value > p_est.counterfactual

        er_est = evaluate_resilience(
            EvolutionaryRescueResilience(;
                horizon = 60.0,
                threshold = 1.0
            ), m_rescue;
            n_reps = 80, rng = Xoshiro(11)
        )
        @test er_est.endpoint === :evolutionary_rescue_probability
        @test er_est.counterfactual !== nothing
        @test er_est.value > er_est.counterfactual
        @test er_est.metadata.evolutionary_rescue_prob > 0.5

        rd_traj = evaluate_resilience(RecoveryDebtResilience(; normalized = true), traj)
        @test rd_traj.endpoint === :recovery_debt && rd_traj.value >= 0.0
        rd_sto = evaluate_resilience(
            RecoveryDebtResilience(; horizon = 60.0), m_rescue;
            stochastic = true, n_reps = 50, rng = Xoshiro(11)
        )
        @test rd_sto.counterfactual > rd_sto.value

        # Trajectory effective_size methods
        m_drift = EcoEvoMovingOptimumModel(;
            r_max = 0.3, omega2 = 4.0, V_E = 0.5, V_M = 0.0,
            carrying_capacity = 150.0, optimum_speed = 0.05,
            N0 = 150.0, V_A0 = 0.5,
            ne_definition = ProportionalEffectiveSize(0.2),
            selection_variance_fn = BulmerSelectionVariance(;
                strength = 0.1
            ),
            tspan = (0.0, 20.0)
        )
        tr_drift = simulate_eco_evo(m_drift; dt = 0.1)
        @test effective_size(AdditiveVarianceEffectiveSize(), tr_drift).value > 0.0
        @test effective_size(InbreedingEffectiveSize(), tr_drift).value > 0.0
        @test effective_size(TemporalHarmonicEffectiveSize(), tr_drift).value > 0.0

        # RymanLaikreEffectiveSize and HaplodiploidEffectiveSize plug into EcoEvoMovingOptimumModel
        m_rl = EcoEvoMovingOptimumModel(;
            carrying_capacity = 200.0, N0 = 150.0,
            ne_definition = RymanLaikreEffectiveSize(;
                stocking_fraction = 0.6,
                ne_captive = 10.0,
                wild_ne_ratio = 0.2
            ),
            tspan = (0.0, 10.0)
        )
        tr_rl = simulate_eco_evo(m_rl; dt = 0.2)
        @test all(isfinite, tr_rl.N_e) &&
            tr_rl.N_e[1] ≈
            ryman_laikre_ne(0.6, 10.0, 30.0).value

        m_hd = EcoEvoMovingOptimumModel(;
            carrying_capacity = 200.0, N0 = 100.0,
            ne_definition = HaplodiploidEffectiveSize(;
                female_fraction = 0.5
            ),
            tspan = (0.0, 10.0)
        )
        tr_hd = simulate_eco_evo(m_hd; dt = 0.2)
        @test all(isfinite, tr_hd.N_e) && tr_hd.N_e[1] ≈ 75.0

        # EcologicalInterfaces decision adapter verbs & typed actions
        m_p = with_parameters(m_rescue, (; optimum_speed = 0.22, rho = 0.4))
        @test m_p.optimum_speed == 0.22
        @test m_p.ne_definition == ProportionalEffectiveSize(0.4)
        @test m_rescue.optimum_speed == 0.18 # non-mutating

        @test apply_action(m_rescue, no_intervention) === m_rescue
        m_hab = apply_action(
            m_rescue,
            HabitatEnhancement(;
                r_max_delta = 0.1, K_multiplier = 1.5,
                cost = 10.0
            )
        )
        @test m_hab.r_max ≈ m_rescue.r_max + 0.1
        @test m_hab.carrying_capacity ≈ 1.5 * m_rescue.carrying_capacity
        @test m_hab.action_cost == 10.0

        m_agf = apply_action(
            m_rescue,
            AssistedGeneFlowAction(;
                V_A_boost = 0.3, lag_reduction = 0.5,
                F_reduction = 0.5, N0_boost = 20.0,
                cost = 15.0
            )
        )
        @test m_agf.V_A0 ≈ m_rescue.V_A0 + 0.3
        @test m_agf.N0 ≈ m_rescue.N0 + 20.0

        m_cor = apply_action(
            m_rescue,
            CorridorConnectivityAction(;
                rho_multiplier = 1.5,
                V_M_boost = 0.01,
                cost = 8.0
            )
        )
        @test m_cor.ne_definition isa ProportionalEffectiveSize
        @test m_cor.ne_definition.rho ≈ 0.45

        m_comb = apply_action(
            m_rescue,
            EcoEvoManagementAction(;
                name = :combo, r_max_delta = 0.05,
                V_A_boost = 0.2, rho_multiplier = 1.2,
                cost = 20.0
            )
        )
        @test m_comb.action_cost == 20.0

        sol_det = simulate(m_rescue; stochastic = false)
        out_det = outcome(m_rescue, sol_det)
        @test haskey(out_det, :final_abundance) && haskey(out_det, :critical_speed)
        sol_sto = simulate(m_rescue; rng = Xoshiro(7), stochastic = true, n_reps = 10)
        out_sto = outcome(m_rescue, sol_sto)
        @test 0.0 <= out_sto.persisted <= 1.0
    end

    @testset "Tables.jl and Base.show formatting" begin
        m = EcoEvoMovingOptimumModel(; carrying_capacity = 200.0, tspan = (0.0, 20.0))
        traj = simulate_eco_evo(m; dt = 1.0)
        @test Tables.istable(typeof(traj))
        @test length(collect(Tables.rows(traj))) == length(traj.t)

        sres = simulate_stochastic_rescue(m; n_reps = 10, horizon = 10, rng = Xoshiro(1))
        @test Tables.istable(typeof(sres))
        @test length(collect(Tables.rows(sres))) == 11

        bot = bottleneck_ne([100.0, 10.0, 100.0])
        @test Tables.istable(typeof(bot))
        @test length(collect(Tables.rows(bot))) == 4

        sp = StructuredPopulationSpec([50.0, 50.0], [0.95 0.05; 0.05 0.95])
        mp = metapopulation_ne(sp)
        @test Tables.istable(typeof(mp))
        @test length(collect(Tables.rows(mp))) == 2

        # Plain-text show methods execute cleanly without errors
        for obj in (
                bot, mp, sres,
                temporal_ne(TemporalAlleleSample([0.5, 0.4], [0.45, 0.48], 50, 50, 5)),
                ld_ne(GenotypeMatrix(_sim_wf_genotypes(Xoshiro(3), 25, 10, 2).geno)),
                adaptive_potential_summary(
                    GeneticCovarianceSpec(
                        [1.0 0.0; 0.0 0.5],
                        [1.0, 0.0]
                    )
                ),
            )
            s = sprint(show, MIME("text/plain"), obj)
            @test !isempty(s)
        end
    end

    include("test_p2_gaps.jl")
end

include("test_jet.jl")
