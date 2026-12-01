using Test
using DecisionAnalysis
using Distributions: Binomial, Normal
using EcologicalInterfaces
using EcologicalMonitoring
using EffectivePopulationSize
using IntegralProjectionModels
using LinearAlgebra
using MatrixProjectionModels
using PopulationViability
using Random: Xoshiro
using ResilienceCore

import DecisionAnalysis as DA
import EcologicalInterfaces as EI
import EcologicalMonitoring as EM
import IntegralProjectionModels as IPM
import MatrixProjectionModels as MPM
import PopulationViability as PVA
import ResilienceCore as RC

@testset "EffectivePopulationSize.jl weakdep bridges (6 extensions + zero export clashes)" begin
    @testset "Zero export clashes across all 7 ecosystem packages" begin
        eps_set = Set(names(EffectivePopulationSize))
        for (nm, mod) in [("EcologicalInterfaces", EI),
                          ("MatrixProjectionModels", MPM),
                          ("IntegralProjectionModels", IPM),
                          ("PopulationViability", PVA),
                          ("EcologicalMonitoring", EM),
                          ("ResilienceCore", RC),
                          ("DecisionAnalysis", DA)]
            other = Set(names(mod))
            conflicts = Symbol[]
            for s in intersect(eps_set, other)
                if isdefined(EffectivePopulationSize, s) && isdefined(mod, s) &&
                   getfield(EffectivePopulationSize, s) !== getfield(mod, s)
                    push!(conflicts, s)
                end
            end
            @test isempty(conflicts)
        end
    end

    @testset "1. MatrixProjectionModels bridge (EffectivePopulationSizeMPMExt)" begin
        # Exact analytical benchmark 1: semelparous annual (U = [0], F = [1]) -> Ne == N!
        mpm_semel = MatrixProjectionModel(reshape([0.0], 1, 1), reshape([1.0], 1, 1))
        res_semel = demographic_ne_from_mpm(mpm_semel; N=100.0)
        @test res_semel.T_cohort ≈ 1.0 atol = 1e-12
        @test res_semel.V_k ≈ 2.0 atol = 1e-12
        @test res_semel.ne ≈ 100.0 atol = 1e-10
        @test res_semel.ne_nc_ratio ≈ 1.0 atol = 1e-10

        # Exact analytical benchmark 2: constant-survival iteroparous (U = [s], F = [1-s])
        # Felsenstein (1971) / Hill (1972) exact formula: Ne = N / (1 + s)!
        s = 0.6
        mpm_iter = MatrixProjectionModel(reshape([s], 1, 1), reshape([1.0 - s], 1, 1))
        res_iter = demographic_ne_from_mpm(mpm_iter; N=100.0)
        @test res_iter.T_cohort ≈ 1.0 / (1.0 - s) atol = 1e-10
        @test res_iter.ne ≈ 100.0 / (1.0 + s) atol = 1e-10

        # 3-stage Lefkovitch model + MPMProblem + DemographicEffectiveSize dispatch
        U = [0.1 0.0 0.0;
             0.4 0.5 0.0;
             0.0 0.3 0.7]
        F = [0.0 0.5 2.0;
             0.0 0.0 0.0;
             0.0 0.0 0.0]
        mpm = MatrixProjectionModel(U, F)
        prob = MPMProblem(mpm, [50.0, 30.0, 20.0], (0, 20))
        res_mpm = demographic_ne_from_mpm(prob)
        @test res_mpm.estimate isa EffectiveSizeEstimate
        @test res_mpm.T_cohort > 1.0
        @test res_mpm.V_k > 2.0
        @test 0.0 < res_mpm.ne_nc_ratio < 1.5

        est_demo = effective_size(DemographicEffectiveSize(), mpm; N=100.0)
        @test est_demo.value ≈ res_mpm.ne atol = 1e-10
        est_prob = effective_size(DemographicEffectiveSize(), prob)
        @test est_prob.value ≈ res_mpm.ne atol = 1e-10
        # Existing MatrixProjectionModels effective_size methods remain intact (zero overwrite)
        est_var = effective_size(VarianceEffectiveSize(), mpm; N=100.0)
        @test isfinite(est_var.value) && est_var.value > 0.0
    end

    @testset "2. IntegralProjectionModels bridge (EffectivePopulationSizeIPMExt)" begin
        dom = ContinuousDomain(0.0, 10.0, 30)
        P_kern = PKernel(ConstantSurvival(0.65), NormalGrowth(1.5, 0.75, 0.8), dom)
        F_kern = FKernel(FecundityRate(-1.0, 0.35, 2.0, 0.6, 0.3), dom)
        comp = ComposedKernel((P_kern, F_kern))
        n0 = fill(100.0 / 30, 30)
        ipm_prob = IPMProblem(comp, dom, n0, (0, 20))

        res_ipm = demographic_ne_from_ipm(ipm_prob)
        @test res_ipm.estimate isa EffectiveSizeEstimate
        @test res_ipm.n_mesh == 30
        @test res_ipm.T_cohort > 1.0
        @test res_ipm.V_k > 0.0
        @test res_ipm.ne > 0.0 && isfinite(res_ipm.ne)

        est_comp = effective_size(DemographicEffectiveSize(), comp; N=100.0)
        est_pf = effective_size(DemographicEffectiveSize(), P_kern, F_kern; N=100.0)
        est_prob = effective_size(DemographicEffectiveSize(), ipm_prob)
        @test est_comp.value ≈ res_ipm.ne atol = 1e-10
        @test est_pf.value ≈ res_ipm.ne atol = 1e-10
        @test est_prob.value ≈ res_ipm.ne atol = 1e-10
        # Existing IntegralProjectionModels effective_size methods remain intact
        @test isfinite(effective_size(VarianceEffectiveSize(), ipm_prob).value)
    end

    @testset "3. PopulationViability bridge (EffectivePopulationSizePVAExt)" begin
        # Estimate N_e via temporal allele sample and feed directly into PVA workflows
        rng = Xoshiro(101)
        p0 = fill(0.5, 100)
        pt = [rand(rng, Binomial(80, 0.5)) / 80.0 for _ in 1:100]
        t_res = temporal_ne(TemporalAlleleSample(p0, pt, 80, 80, 5))
        est_fixed = EffectiveSizeEstimate(25.0, 1.0 - 1.0 / 50.0, VarianceEffectiveSize())

        coup_est = pva_inbreeding_coupling(est_fixed; census_size=100.0,
                                           lethal_equivalents_survival=3.14)
        @test coup_est isa PVA.ParametricInbreedingCoupling
        @test coup_est.ne_definition == ProportionalEffectiveSize(0.25)

        # Default lethal_equivalents_survival matches PopulationViability.LETHAL_EQUIVALENTS_JUVENILE (6.29)
        coup_default = pva_inbreeding_coupling(est_fixed; census_size=100.0)
        @test coup_default.lethal_equivalents_survival == PVA.LETHAL_EQUIVALENTS_JUVENILE

        # RymanLaikreEffectiveSize & HaplodiploidEffectiveSize plug seamlessly into PVA coupling
        coup_rl = pva_inbreeding_coupling(RymanLaikreEffectiveSize(; stocking_fraction=0.6,
                                                                   ne_captive=10.0,
                                                                   wild_ne_ratio=0.2))
        @test coup_rl.ne_definition isa RymanLaikreEffectiveSize
        coup_hd = pva_inbreeding_coupling(HaplodiploidEffectiveSize(; female_fraction=0.5))
        @test coup_hd.ne_definition isa HaplodiploidEffectiveSize

        coup_demo = pva_inbreeding_coupling(DemographicEffectiveSize(; sex_ratio=0.3);
                                            lethal_equivalents_survival=3.14)
        @test coup_demo.ne_definition isa DemographicEffectiveSize

        # Run full ExtinctionVortexSpec & GeneticRescueSpec calibrated from EffectiveSizeEstimate
        U_pva = [0.0 0.0; 0.55 0.65]
        F_pva = [0.0 1.4; 0.0 0.0]
        pva_model = StochasticPVAModel(U_pva, F_pva; env_sd_survival=0.08,
                                       carrying_capacity=200.0)

        vortex_spec = pva_extinction_vortex_spec(pva_model, est_fixed; n0=[30.0, 30.0],
                                                 horizon=25, n_reps=40,
                                                 lethal_equivalents_survival=4.0)
        @test vortex_spec isa PVA.ExtinctionVortexSpec
        vres = simulate_extinction_vortex(vortex_spec; rng=Xoshiro(12))
        @test 0.0 <= vres.final_extinction_prob <= 1.0
        @test vres.mean_inbreeding[end] >= 0.0

        rescue_spec = pva_genetic_rescue_spec(pva_model, DemographicEffectiveSize();
                                              n0=[30.0, 30.0], horizon=25, n_reps=40,
                                              pulse_size=6, frequency=8)
        @test rescue_spec isa PVA.GeneticRescueSpec
        rres = simulate_genetic_rescue(rescue_spec; rng=Xoshiro(12))
        @test 0.0 <= rres.rescued_extinction_prob <= 1.0
        @test pva_inbreeding_coupling(t_res) isa PVA.ParametricInbreedingCoupling

        # RymanLaikreEffectiveSize & HaplodiploidEffectiveSize drive coupled PVA extinction vortices
        rl_spec = pva_extinction_vortex_spec(pva_model,
                                             RymanLaikreEffectiveSize(;
                                                                      stocking_fraction=0.6,
                                                                      ne_captive=10.0,
                                                                      wild_ne_ratio=0.2);
                                             n0=[30.0, 30.0], horizon=20, n_reps=30)
        rl_vres = simulate_extinction_vortex(rl_spec; rng=Xoshiro(14))
        @test 0.0 <= rl_vres.final_extinction_prob <= 1.0

        # HaplodiploidEffectiveSize plugs directly into PopulationViability.CSDDiploidMaleCoupling (v0.1.1+)
        if isdefined(PVA, :CSDDiploidMaleCoupling)
            csd_hd = PVA.CSDDiploidMaleCoupling(; initial_alleles=6.0, sex_ratio_female=0.5,
                                                penalty_scale=1.5,
                                                ne_definition=HaplodiploidEffectiveSize(;
                                                                                        female_fraction=0.5))
            csd_v = PVA.extinction_vortex_pva(pva_model; genetics=csd_hd, n0=[30.0, 30.0],
                                              horizon=20, n_reps=30, rng=Xoshiro(13))
            @test isfinite(csd_v.final_extinction_prob)
            @test all(isfinite, csd_v.mean_inbreeding)
        end
    end

    @testset "4. EcologicalMonitoring bridge (EffectivePopulationSizeMonitoringExt)" begin
        # Fit a closed CMR model (Otis M0) in EcologicalMonitoring
        rng = Xoshiro(2026)
        N_true = 120
        K_occ = 5
        p_cap = 0.35
        H_full = [rand(rng) < p_cap ? 1 : 0 for _ in 1:N_true, _ in 1:K_occ]
        captured = [any(==(1), view(H_full, i, :)) for i in 1:N_true]
        H_obs = H_full[captured, :]
        cmr_fit = fit_closed_cmr(H_obs; model=:M0)

        prec_t = monitoring_ne_precision(cmr_fit; ne_nc_ratio=0.25, method=:temporal,
                                         n_loci=60, generations=5.0)
        @test prec_t.source_kind === :closed_cmr
        @test prec_t.sample_size == cmr_fit.n_captured
        @test prec_t.asymptotic_cv > 0.0
        @test prec_t.expected_ci.lower < prec_t.ne_assumed < prec_t.expected_ci.upper

        prec_ld = monitoring_ne_precision(cmr_fit; ne_nc_ratio=0.25, method=:ld, n_loci=60)
        @test prec_ld.method === :ld
        @test prec_ld.asymptotic_cv > 0.0

        # Propagate monitoring parameter_draws uncertainty to EffectiveSizeEstimate
        mon_ne = effective_size_from_monitoring(cmr_fit; ne_nc_ratio=0.25, n_draws=300,
                                                rng=Xoshiro(5))
        @test mon_ne.estimate isa EffectiveSizeEstimate
        @test mon_ne.ci.lower < mon_ne.estimate.value < mon_ne.ci.upper
        @test length(mon_ne.draws) == 300

        # Survey design precision evaluation from optimal_occupancy_design
        des = optimal_occupancy_design(0.6, 0.5; budget=120.0, site_cost=1.0,
                                       visit_cost=1.0)
        prec_des = monitoring_ne_precision(des; ne_true=40.0, method=:temporal, n_loci=50,
                                           generations=4.0)
        @test prec_des.source_kind === :survey_design
        @test prec_des.sample_size == des.S
    end

    @testset "5. ResilienceCore bridge (EffectivePopulationSizeResilienceCoreExt)" begin
        model = EcoEvoMovingOptimumModel(; r_max=0.45, omega2=4.0, V_E=0.4, V_M=0.01,
                                         carrying_capacity=200.0, optimum_speed=0.14,
                                         N0=150.0, z0=-1.0, V_A0=0.6,
                                         ne_definition=ProportionalEffectiveSize(0.25),
                                         tspan=(0.0, 80.0))
        traj = simulate_eco_evo(model; dt=0.2)
        prof_det = eco_evo_recovery_profile(traj; baseline=150.0)
        @test prof_det.recovery_debt isa RC.RecoveryDebtResult
        @test prof_det.recovery_debt.absolute ≈
              RC.recovery_debt(traj; baseline=150.0).absolute
        @test prof_det.resistance_ratio <= 1.0
        @test isfinite(prof_det.resistance_orwin_wardle)

        sres = simulate_stochastic_rescue(model; n_reps=40, horizon=40, rng=Xoshiro(17))
        prof_sto = eco_evo_recovery_profile(sres; baseline=150.0)
        @test prof_sto.recovery_debt isa RC.RecoveryDebtResult
        @test prof_sto.debt_saved > 0.0

        # Linearised ContinuousJacobian profile on a stable tracking equilibrium
        model_stable = EcoEvoMovingOptimumModel(; r_max=0.45, omega2=4.0, V_E=0.4,
                                                V_M=0.02, carrying_capacity=200.0,
                                                optimum_speed=0.08, N0=150.0, z0=0.0,
                                                V_A0=1.2,
                                                ne_definition=ProportionalEffectiveSize(0.25),
                                                tspan=(0.0, 200.0))
        op = RC.linearise(model_stable; dt=0.2)
        @test op isa RC.ContinuousJacobian
        jprof = eco_evo_jacobian_profile(model_stable; dt=0.2)
        @test jprof.is_stable
        @test jprof.resilience > 0.0
        @test isfinite(jprof.reactivity)
        @test isfinite(jprof.stochastic_invariability)

        # Provenance ledgers
        @test RC.derivation_ledger(traj) isa RC.ModelLedger
        @test RC.derivation_ledger(sres) isa RC.ModelLedger
    end

    @testset "6. DecisionAnalysis bridge (EffectivePopulationSizeDecisionAnalysisExt)" begin
        model = EcoEvoMovingOptimumModel(; r_max=0.42, omega2=4.0, V_E=0.4, V_M=0.008,
                                         carrying_capacity=200.0, optimum_speed=0.20,
                                         N0=100.0, z0=-0.5, V_A0=0.45,
                                         ne_definition=ProportionalEffectiveSize(0.2),
                                         tspan=(0.0, 45.0))
        u_pers = eco_evo_utility(:persisted)
        @test u_pers isa AbstractUtility
        u_net = eco_evo_utility(:net_benefit; benefit_key=:persisted, benefit_weight=100.0,
                                cost_weight=1.0)
        u_w = eco_evo_utility(:weighted; weights=(; persisted=0.7, final_V_A=0.3))
        u_rd = eco_evo_utility(:recovery_debt)
        u_c = eco_evo_utility(:custom; fn=o -> o.final_abundance - o.cost)

        o_sample = outcome(model, simulate(model; rng=Xoshiro(1), n_reps=10))
        @test u_pers(o_sample) ≈ o_sample.persisted
        @test u_net(o_sample) ≈ 100.0 * o_sample.persisted - o_sample.cost
        @test u_w(o_sample) ≈ 0.7 * o_sample.persisted + 0.3 * o_sample.final_V_A
        @test u_rd(o_sample) ≈ -o_sample.recovery_debt
        @test u_c(o_sample) ≈ o_sample.final_abundance - o_sample.cost

        rng = Xoshiro(88)
        draws = (; optimum_speed=0.14 .+ 0.14 .* rand(rng, 10),
                 V_A0=0.30 .+ 0.25 .* rand(rng, 10))
        actions = [:status_quo => no_intervention,
                   :habitat => HabitatEnhancement(; r_max_delta=0.15, K_multiplier=1.4,
                                                  cost=12.0),
                   :assisted_gene_flow => AssistedGeneFlowAction(; V_A_boost=0.45,
                                                                 lag_reduction=0.6,
                                                                 cost=15.0),
                   :corridor => CorridorConnectivityAction(; rho_multiplier=1.8,
                                                           V_M_boost=0.015, cost=8.0)]
        dp = eco_evo_decision_problem(model, actions; draws, utility=u_net, replicates=3,
                                      seed=9, baseline=:status_quo)
        @test dp isa DA.DecisionProblem
        res_voi = eco_evo_evpi(model, actions; draws, utility=u_net, replicates=3, seed=9,
                               baseline=:status_quo)
        @test res_voi.evpi >= -1e-12
        @test res_voi.optimal_action in
              (:status_quo, :habitat, :assisted_gene_flow, :corridor)
    end
end
