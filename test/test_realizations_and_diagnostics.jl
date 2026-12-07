@testset "Continuous ODE Realizations, Ensembles, and Diagnostics" begin
    @testset "BooleCube exact rational arithmetic & HillCube / BoolODE Eq. 28 identity" begin
        bn_run = running_rule_network()
        bc = boole_cube(bn_run; tau = Rational{BigInt}[1 // 1])
        t_rat = evaluate_target(
            bc, Rational{BigInt}[1 // 2];
            inputs = (; A = 1 // 3, B = 1 // 4, C = 2 // 5)
        )
        # Eq. 16: a(1-b) + c - a(1-b)c = (1/3)(3/4) + 2/5 - (1/4)(2/5) = 1/4 + 2/5 - 1/10 = 11/20
        @test t_rat[1] isa Rational{BigInt}
        @test t_rat[1] == Rational{BigInt}(11 // 20)

        # Eq. 28 algebraic identity: |BoolODE_target - unnormalized_HillCube| < 1e-15
        bn_dry = dryland_vsw_network()
        hc_unnorm = hill_cube(
            bn_dry; n = 3.2, k = 0.45, normalized = false, transform_inputs = true
        )
        for p_vec in ([0.2, 0.7, 0.4], [0.9, 0.1, 0.8], [0.5, 0.5, 0.5])
            inp = (; P = 0.3, R = 0.8, A = 0.25)
            f_hc = evaluate_target(hc_unnorm, p_vec; inputs = inp)
            f_bo = boolode_target(
                bn_dry, p_vec; n = 3.2, k = 0.45, inputs = inp, transform_inputs = true
            )
            @test maximum(abs.(f_hc .- f_bo)) < 1.0e-15
        end

        # Dryland Eq. 53 exact target check under normalized HillCube (transform_inputs = false)
        hc_dry = hill_cube(bn_dry; n = 4.0, k = 0.4, tau = [1.0, 0.5, 4.0], normalized = true)
        v, w, s = 0.6, 0.7, 0.5
        p_in, r_in, a_in = 0.2, 0.85, 0.15
        q(z) = ((1.0 + 0.4^4) * z^4) / (0.4^4 + z^4)
        rhs_expected = [
            (q(w) * (1.0 - (1.0 - q(v)) * (1.0 - p_in)) - v) / 1.0,
            (r_in * q(s) - w) / 0.5,
            (1.0 - (1.0 - q(v)) * (1.0 - a_in) - s) / 4.0,
        ]
        @test maximum(abs.(rhs(hc_dry, [v, w, s]; inputs = (; P = p_in, R = r_in, A = a_in)) .- rhs_expected)) < 1.0e-15
    end

    @testset "Glass switching, Eq. 9 crossing time, and Gouzé-Sari Filippov" begin
        bn_not = not_oscillator_network()
        gl_not = glass_switching(bn_not; low = [0.0], high = [1.0], decay = [2.0], threshold = [0.5])
        @test focal_point(gl_not, [false]) == [0.5]
        @test focal_point(gl_not, [true]) == [0.0]

        # With high = 2.0, decay = 2.0 => focal(false) = 1.0 > 0.5 and focal(true) = 0.0 < 0.5
        gl_slide = glass_switching(bn_not; low = [0.0], high = [2.0], decay = [2.0], threshold = [0.5])
        cross = next_threshold_crossing(gl_slide, [0.1], [false])
        # Eq. 9: T = (1/2) * log((0.1 - 1.0) / (0.5 - 1.0)) = 0.5 * log(1.8)
        @test isapprox(cross.time, 0.5 * log(1.8); atol = 1.0e-14)
        @test cross.coord == 1 && cross.new_bit === true

        frep = filippov_check(gl_slide, [false], [true], 1)
        @test frep.classification === :attracting
        @test isapprox(frep.filippov_weight, 0.5; atol = 1.0e-14)
        @test frep.has_singular_equilibrium === true
        @test isapprox(frep.sliding_focal[1], 0.5; atol = 1.0e-14)

        traj = simulate_realization(gl_slide, [0.1], (0.0, 2.0); dt = 0.05)
        @test traj.method === :event_driven
        @test any(e -> e.kind === :filippov_sliding, traj.events)
        @test isapprox(traj.u[end, 1], 0.5; atol = 1.0e-12)
    end

    @testset "Netflux (Eqs. 22-26), RecursiveLogistic (Eqs. 32-34), Mendoza & FuzzyMinMax" begin
        bn_run = running_rule_network()

        # Netflux enforces c^n < 1/2 strictly!
        @test_throws RealizationError netflux_hill(bn_run; n = 1.0, ec50 = 0.5)
        @test_throws RealizationError netflux_hill(bn_run; n = 0.8, ec50 = 0.6)

        nf = netflux_hill(bn_run; n = 1.4, ec50 = 0.5, w = 1.0, ymax = 1.0)
        # Verify H(0) = 0, H(ec50) = 0.5, H(1) = 1
        @test isapprox(evaluate_target(nf, [0.0]; inputs = (; A = 0.0, B = 0.0, C = 0.0))[1], 0.0; atol = 1.0e-14)
        @test isapprox(evaluate_target(nf, [0.0]; inputs = (; A = 0.0, B = 0.0, C = 0.5))[1], 0.5; atol = 1.0e-14)
        @test isapprox(evaluate_target(nf, [0.0]; inputs = (; A = 0.0, B = 0.0, C = 1.0))[1], 1.0; atol = 1.0e-14)

        # RecursiveLogistic Eq. 34 margin bound
        rl = recursive_logistic(dryland_vsw_network(); lambda = 12.0, theta = 0.5)
        mb = belgacem_margin_bound(rl)
        @test mb.valid === true
        @test isapprox(mb.delta, 0.5; atol = 1.0e-14)
        @test isapprox(mb.exponent, 3.0; atol = 1.0e-14)

        # NOT counterexample Eq. 39: unique stable equilibrium at y = 0.5 with slope -lambda/4 - 1
        rl_not = recursive_logistic(not_oscillator_network(); lambda = 8.0, theta = 0.5)
        @test abs(rhs(rl_not, [0.5])[1]) < 1.0e-15
        @test isapprox(jacobian(rl_not, [0.5])[1, 1], -8.0 / 4.0 - 1.0; atol = 1.0e-12)

        # Mendoza-Xenarios Eq. 13 enforces gamma >= 1 and imposes OR/veto (B vetoes C!)
        @test_throws RealizationError mendoza_squad(bn_run; gamma = [0.5])
        ms = mendoza_squad(bn_run; h = 10.0, gamma = [1.0])
        fz = fuzzy_minmax(bn_run; h = 10.0, gamma = [1.0])
        # At A=0, B=1, C=1: true rule = 1; Mendoza OR/veto gives 0, FuzzyMinMax gives 1!
        @test evaluate_target(ms, [0.0]; inputs = (; A = 0.0, B = 1.0, C = 1.0))[1] < 1.0e-12
        @test isapprox(evaluate_target(fz, [0.0]; inputs = (; A = 0.0, B = 1.0, C = 1.0))[1], 1.0; atol = 1.0e-12)
    end

    @testset "Multilevel (Eq. 58), SignedSigmoid + FCM, Lotka-Volterra (Eq. 59) & Ensembles" begin
        mn = MultilevelNetwork(
            [:X, :Y], [2, 2], [[:Y], [:X]], [[0, 1, 2], [0, 1, 2]];
            representatives = [[0.0, 0.4, 1.0], [0.0, 0.5, 1.0]]
        )
        mr = multilevel_interpolation(mn; mode = :multilinear)
        # Exact vertex fixed points at representatives
        @test maximum(abs.(rhs(mr, [0.0, 0.0]))) < 1.0e-15
        @test maximum(abs.(rhs(mr, [0.4, 0.5]))) < 1.0e-15
        @test maximum(abs.(rhs(mr, [1.0, 1.0]))) < 1.0e-15
        # Linear interpolation halfway between level 0 and level 1
        @test isapprox(evaluate_target(mr, [0.2, 0.25])[1], 0.2; atol = 1.0e-14)

        mr_sw = multilevel_interpolation(mn; mode = :switching)
        @test evaluate_target(mr_sw, [0.9, 0.9]) == [1.0, 1.0]

        # FCM discrete instability vs continuous stability (μ = -1.5 => |μ| > 1, λ = (μ - 1)/τ < 0)
        srn_neg = SignedRankedNetwork([:X], reshape([-1], 1, 1); semantics = :edge_sign)
        ss_neg = signed_sigmoid_ode(
            srn_neg; W = reshape([-6.0], 1, 1), b = [3.0], tau = [2.0], steepness = [1.0]
        )
        # Equilibrium at x* = 0.5 since 3.0 - 6.0 * 0.5 = 0 => sigmoid(0) = 0.5
        @test abs(rhs(ss_neg, [0.5])[1]) < 1.0e-15
        fcm = fcm_stability_comparison(ss_neg, [0.5])
        # DT = -6 * 0.25 = -1.5; J = (-1.5 - 1)/2 = -1.25
        @test isapprox(real(fcm.discrete_eigenvalues[1]), -1.5; atol = 1.0e-12)
        @test isapprox(real(fcm.continuous_eigenvalues[1]), -1.25; atol = 1.0e-12)
        @test fcm.discrete_stable === false
        @test fcm.continuous_stable === true
        @test fcm.stability_disagrees === true

        # Lotka-Volterra absorbing zero boundary when immigration = 0
        srn_lv = SignedRankedNetwork(
            [:Prey, :Pred], [0 1; -1 0]; semantics = :edge_sign
        )
        lv = lotka_volterra_realization(
            srn_lv; r = [1.0, -0.5], A = [-0.5 -0.8; 0.6 -0.3], immigration = [0.0, 0.0]
        )
        @test rhs(lv, [0.0, 0.5])[1] == 0.0
        traj_lv = simulate_realization(lv, [0.0, 0.5], (0.0, 5.0); dt = 0.05)
        @test all(==(0.0), traj_lv[:Prey])
        @test species_trajectory(traj_lv, :Pred)[end] < 0.1
        @test final_abundance(traj_lv, :Prey) == 0.0

        # Order-polytope ranked ensemble & generalized model ensemble
        R = Matrix{Union{Nothing, Int}}(nothing, 3, 3)
        R[1, 3] = 3
        R[2, 3] = 1
        S_r = [0 0 1; 0 0 1; 0 0 0]
        ind_r = falses(3, 3)
        ind_r[3, 1] = true
        srn_rank = SignedRankedNetwork(
            [:W, :S, :V], S_r; semantics = :edge_rank, indeterminate = ind_r, ranks = R
        )
        ens = realize_signed_ensemble(srn_rank; n_samples = 20, rng = Xoshiro(7))
        @test length(ens) == 20
        @test all(W -> abs(W[2, 3]) < abs(W[1, 3]), ens.weight_matrices)
        # Indeterminate edge takes both signs across samples
        ind_vals = [W[3, 1] for W in ens.weight_matrices]
        @test any(>(0.0), ind_vals) && any(<(0.0), ind_vals)

        gm = generalized_model_ensemble(srn_rank; n_samples = 30, rng = Xoshiro(7))
        @test length(gm) == 30
        @test 0.0 <= gm.stable_fraction <= 1.0
    end

    @testset "Correspondence & Ecological Resilience Diagnostics" begin
        bn_dry = dryland_vsw_network()
        inp_rain = (; P = false, R = true, A = false)

        # Vertex correspondence: BooleCube & NormalizedHillCube are perfect homologues;
        # unnormalized HillCube is NOT!
        vc_bc = verify_vertex_correspondence(boole_cube(bn_dry); inputs = inp_rain)
        vc_nhc = verify_vertex_correspondence(hill_cube(bn_dry; normalized = true); inputs = inp_rain)
        vc_uhc = verify_vertex_correspondence(hill_cube(bn_dry; normalized = false); inputs = inp_rain)
        @test vc_bc.is_perfect_homologue && vc_bc.fixed_points_preserved
        @test vc_nhc.is_perfect_homologue && vc_nhc.fixed_points_preserved
        @test !vc_uhc.is_perfect_homologue

        # Veliz-Cuba Eq. 38 contraction check: sufficiently steep HillCube passes, shallow fails!
        vc_steep = veliz_cuba_check(
            hill_cube(bn_dry; n = 20.0, k = 0.5, normalized = true);
            margin = 0.15, inputs = inp_rain
        )
        vc_shallow = veliz_cuba_check(
            hill_cube(bn_dry; n = 1.5, k = 0.5, normalized = true);
            margin = 0.15, inputs = inp_rain
        )
        @test vc_steep.certified === true
        @test vc_steep.max_df_frobenius < vc_steep.frobenius_bound
        @test vc_shallow.certified === false

        # Syntax sensitivity audit (Eq. 33)
        A, B, C = bvar(:A), bvar(:B), bvar(:C)
        sa = syntax_sensitivity_audit(A & (B | C), (A & B) | (A & C), [:A, :B, :C])
        @test sa.boolean_equivalent === true
        @test sa.syntax_invariant == [true, true, false, false]
        @test sa.max_abs_diff[1] == 0.0 && sa.max_abs_diff[2] == 0.0
        @test sa.max_abs_diff[3] > 1.0e-3 && sa.max_abs_diff[4] > 1.0e-3
        @test Tables.istable(typeof(sa))

        # Trap-space face invariance (Schwieger et al. 2018)
        ts_norm = trap_space_invariance_check(
            hill_cube(bn_dry; n = 4.0, normalized = true); inputs = inp_rain
        )
        ts_unnorm = trap_space_invariance_check(
            hill_cube(bn_dry; n = 4.0, normalized = false); inputs = inp_rain
        )
        @test ts_norm.all_faces_invariant === true
        @test ts_unnorm.all_faces_invariant === false

        # Local recovery rate, pulse basin stability, and functional deficit on dryland
        hc_dry = hill_cube(bn_dry; n = 4.0, k = 0.4, tau = [1.0, 0.5, 4.0], normalized = true)
        lr = local_recovery_rate(hc_dry, [1.0, 1.0, 1.0]; inputs = inp_rain)
        @test lr.is_stable === true
        @test lr.recovery_rate > 0.0

        # Veg-only mild pulse recovers (high basin stability); severe joint soil+veg pulse tips!
        mild_sampler = (x0, rng) -> [0.55 + 0.35 * rand(rng), x0[2], x0[3]]
        bs_mild = pulse_basin_stability(
            hc_dry, [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], mild_sampler;
            n_samples = 20, tspan = (0.0, 30.0), dt = 0.1, inputs = inp_rain, rng = Xoshiro(9)
        )
        @test bs_mild.basin_stability > 0.8

        def = functional_deficit(
            hc_dry, [0.45, 0.9, 0.9], (0.0, 30.0), u -> u[1], 1.0;
            inputs = inp_rain, recovery_tol = 0.05, dt = 0.1
        )
        @test def.max_deficit >= 0.54
        @test def.cumulative_loss > 0.0
        @test isfinite(def.recovery_time)

        # SciMLBase.ODEProblem lowering
        prob = to_ode_problem(hc_dry, [0.5, 0.5, 0.5], (0.0, 10.0); inputs = inp_rain)
        @test prob isa SciMLBase.ODEProblem
        du = zeros(3)
        prob.f(du, prob.u0, prob.p, 0.0)
        @test du == rhs(hc_dry, prob.u0; inputs = inp_rain)
    end
end
