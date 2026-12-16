@testset "Priority 2 Gaps: CommunityEcoEvoModel & community_critical_speed" begin
    # Paper 24 asymmetric co-evolutionary rescue parameters:
    # Focal (x1, fast-evolving G1 = 0.12) vs Native (x2, slower G2 = 0.028, Allee sink)
    focal_fast = SpeciesEvoSpec(;
        name = :focal,
        conversion = 1.60,
        mortality = 0.20,
        self_limitation = 0.90,
        uptake = 0.35,
        spillover_slope = 0.35,
        allee_a = 0.0,
        omega2 = 1.0 / (2.0 * 1.60),
        x0 = 0.85,
        V_A0 = 0.12,
    )
    focal_slow = SpeciesEvoSpec(;
        name = :focal,
        conversion = 1.60,
        mortality = 0.20,
        self_limitation = 0.90,
        uptake = 0.35,
        spillover_slope = 0.35,
        allee_a = 0.0,
        omega2 = 1.0 / (2.0 * 1.60),
        x0 = 0.85,
        V_A0 = 0.008,
    )
    native = SpeciesEvoSpec(;
        name = :native,
        conversion = 1.50,
        mortality = 0.20,
        self_limitation = 0.90,
        uptake = 0.35,
        spillover_slope = 0.0,
        allee_a = 0.16,
        allee_h = 0.22,
        omega2 = 1.0 / (2.0 * 0.90),
        x0 = 0.75,
        V_A0 = 0.028,
    )
    pool_unrestored = ResourcePoolSpec(;
        inflow = 1.15, habitat_boost = 0.85, habitat_effort = 0.0,
        decay = 1.0, timescale = 0.5, R0 = 0.85, coupled = true,
    )
    pool_restored = ResourcePoolSpec(;
        inflow = 1.15, habitat_boost = 0.85, habitat_effort = 1.0,
        decay = 1.0, timescale = 0.5, R0 = 0.85, coupled = true,
    )

    @testset "Non-compositional evolutionary rescue & competitive displacement" begin
        m_lowG1 = CommunityEcoEvoModel([focal_slow, native], pool_unrestored; optimum_speed = 0.03, tspan = (0.0, 80.0))
        m_highG1 = CommunityEcoEvoModel([focal_fast, native], pool_unrestored; optimum_speed = 0.03, tspan = (0.0, 80.0))
        m_restored = CommunityEcoEvoModel([focal_fast, native], pool_restored; optimum_speed = 0.03, tspan = (0.0, 80.0))

        tr_low = simulate_community_eco_evo(m_lowG1; dt = 0.05)
        tr_high = simulate_community_eco_evo(m_highG1; dt = 0.05)
        tr_hab = simulate_community_eco_evo(m_restored; dt = 0.05)

        # Slow focal fails -> native enjoys competitive release (x2 > 0.7)
        @test tr_low.final_abundances[1] < 0.05
        @test tr_low.final_abundances[2] > 0.70

        # Boosting focal G1 rescues focal (x1 > 0.7) while collapsing native (x2 < 0.05) via shared-pool drawdown!
        @test tr_high.final_abundances[1] > 0.70
        @test tr_high.final_abundances[2] < 0.05
        @test tr_high.final_pool < tr_low.final_pool

        # Exact Lande steady-state lag for surviving focal species: v * omega1^2 / G1
        lag1_theory = 0.03 * focal_fast.omega2 / focal_fast.V_A0
        @test isapprox(tr_high.lag[end, 1], lag1_theory; rtol = 0.02)

        # Habitat restoration (uH = 1) restores coexistence of both focal and native!
        @test tr_hab.final_abundances[1] > 0.90
        @test tr_hab.final_abundances[2] > 0.40
        @test tr_hab.final_pool > tr_high.final_pool
    end

    @testset "community_critical_speed exposes single-species overestimation" begin
        m_comm = CommunityEcoEvoModel([focal_fast, native], pool_unrestored; optimum_speed = 0.03, tspan = (0.0, 80.0))
        c_iso_native = isolated_critical_speed(m_comm, :native)
        c_comm_native = community_critical_speed(m_comm, :native; dt = 0.05, tol = 2.0e-4)

        # Single-species critical speed falsely predicts native is safe at v = 0.03
        @test c_iso_native > 0.05
        # True community critical speed is strictly below v = 0.03 and far below isolated bound!
        @test c_comm_native < 0.03
        @test c_comm_native < 0.5 * c_iso_native

        # Habitat restoration raises community critical speed above v = 0.03
        m_hab = CommunityEcoEvoModel([focal_fast, native], pool_restored; optimum_speed = 0.03, tspan = (0.0, 80.0))
        c_comm_hab = community_critical_speed(m_hab, :native; dt = 0.05, tol = 2.0e-4)
        @test c_comm_hab > 0.03
        @test c_comm_hab > c_comm_native

        # Uncoupled pool counterfactual recovers persistence close to isolated speed
        pool_uncoupled = ResourcePoolSpec(; inflow = 1.15, decay = 1.0, R0 = 1.15, coupled = false)
        m_unc = CommunityEcoEvoModel([focal_fast, native], pool_uncoupled; optimum_speed = 0.03, tspan = (0.0, 80.0))
        c_comm_unc = community_critical_speed(m_unc, :native; dt = 0.05, tol = 5.0e-4)
        @test c_comm_unc > 0.04

        # EcologicalInterfaces evaluate_resilience adapter
        res_est = evaluate_resilience(CriticalSpeedResilience(), m_comm; species = :native, dt = 0.05, tol = 5.0e-4)
        @test res_est.value ≈ c_comm_native atol = 1.0e-3
        @test res_est.metadata.non_compositional_collapse
        @test res_est.metadata.overestimation_ratio > 2.0
        @test !res_est.metadata.sustainable
    end

    @testset "Single-species consistency, 3-species scaling, dynamic V_A/F, Tables & show" begin
        # Exact agreement with EffectivePopulationSize.critical_speed when include_variance_load = true
        sp1 = SpeciesEvoSpec(;
            name = :single,
            conversion = 0.55,
            mortality = 0.20,
            self_limitation = 0.0,
            uptake = 0.0,
            omega2 = 4.0,
            V_E = 0.5,
            V_A0 = 0.5,
        )
        pool1 = ResourcePoolSpec(; inflow = 1.0, decay = 1.0, R0 = 1.0, coupled = false)
        m1_comm = CommunityEcoEvoModel([sp1], pool1; include_variance_load = true)
        m1_iso = EcoEvoMovingOptimumModel(; r_max = 0.35, omega2 = 4.0, V_E = 0.5, V_A0 = 0.5)
        @test isolated_critical_speed(m1_comm, 1) ≈ critical_speed(m1_iso) atol = 1.0e-13

        # 3-species community with dynamic finite-Ne variance erosion & inbreeding
        sp_dyn1 = SpeciesEvoSpec(; name = :sp1, V_A0 = 0.10, dynamic_va = true, lethal_equivalents = 1.5, ne_scale = 150.0)
        sp_dyn2 = SpeciesEvoSpec(; name = :sp2, V_A0 = 0.05, dynamic_va = true, lethal_equivalents = 1.5, ne_scale = 100.0)
        sp_dyn3 = SpeciesEvoSpec(; name = :sp3, V_A0 = 0.02, dynamic_va = true, lethal_equivalents = 1.5, ne_scale = 80.0)
        m3 = CommunityEcoEvoModel([sp_dyn1, sp_dyn2, sp_dyn3], pool_restored; optimum_speed = 0.02, tspan = (0.0, 40.0))
        tr3 = simulate_community_eco_evo(m3; dt = 0.1)
        @test size(tr3.x, 2) == 3
        @test all(tr3.F[end, i] > 0.0 for i in 1:3)
        @test all(isfinite, tr3.V_A[end, :])

        # Tables.jl & Base.show
        @test Tables.istable(typeof(tr3))
        cols = Tables.columns(tr3)
        @test haskey(cols, :t) && haskey(cols, :R) && haskey(cols, :x_sp1) && haskey(cols, :lag_sp3)
        @test length(cols.t) == length(tr3.t)
        @test occursin("CommunityEcoEvoModel", sprint(show, MIME("text/plain"), m3))
        @test occursin("CommunityEcoEvoTrajectory", sprint(show, MIME("text/plain"), tr3))

        # Validation checks
        @test_throws EffectiveSizeDomainError CommunityEcoEvoModel(SpeciesEvoSpec[], pool1)
        @test_throws EffectiveSizeDomainError CommunityEcoEvoModel([sp1, sp1], pool1)
    end
end
