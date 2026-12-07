@testset "All Seven Weak-Dependency Ecosystem Extensions" begin
    bn_dry = dryland_vsw_network()
    inp_rain = (; P = false, R = true, A = false)
    hc_dry = hill_cube(bn_dry; n = 4.0, k = 0.4, tau = [1.0, 0.5, 4.0], normalized = true)

    @testset "1. CausalLoopDiagrams.jl extension" begin
        cld = to_causal_loop_diagram(bn_dry; include_inputs = false)
        @test cld isa CausalLoopDiagrams.CausalLoopDiagram
        @test CausalLoopDiagrams.nfactors(cld) == 3
        @test CausalLoopDiagrams.link_polarity(cld, :V, :S) == CausalLoopDiagrams.POSITIVE
        @test CausalLoopDiagrams.link_polarity(cld, :S, :W) == CausalLoopDiagrams.POSITIVE
        @test CausalLoopDiagrams.link_polarity(cld, :W, :V) == CausalLoopDiagrams.POSITIVE

        # Non-unate XOR maps to INDETERMINATE!
        bn_xor = BooleanNetwork([:Y], [:A, :B], [BooleanRule(:Y, bvar(:A) ⊻ bvar(:B))])
        cld_xor = to_causal_loop_diagram(bn_xor; include_inputs = true)
        @test CausalLoopDiagrams.link_polarity(cld_xor, :A, :Y) == CausalLoopDiagrams.INDETERMINATE
        @test CausalLoopDiagrams.link_polarity(cld_xor, :B, :Y) == CausalLoopDiagrams.INDETERMINATE

        # Compatible Boolean networks: two POSITIVE edges => AND & OR only;
        # INDETERMINATE edges unlock XOR / non-unate rules!
        cld_pos = CausalLoopDiagrams.causal_loop_diagram(
            [
                CausalLoopDiagrams.link(:A, :Y, CausalLoopDiagrams.POSITIVE),
                CausalLoopDiagrams.link(:B, :Y, CausalLoopDiagrams.POSITIVE),
            ]
        )
        bns_pos = compatible_boolean_networks(cld_pos; max_networks = 32)
        @test !isempty(bns_pos)
        for bn_c in bns_pos
            ry = bn_c.rules[findfirst(==(:Y), bn_c.variables)]
            @test is_unate(ry, :A) === :positive
            @test is_unate(ry, :B) === :positive
        end

        cld_ind = CausalLoopDiagrams.causal_loop_diagram(
            [
                CausalLoopDiagrams.link(:A, :Y, CausalLoopDiagrams.INDETERMINATE),
                CausalLoopDiagrams.link(:B, :Y, CausalLoopDiagrams.INDETERMINATE),
            ]
        )
        bns_ind = compatible_boolean_networks(cld_ind; max_networks = 16)
        @test any(
            bn_c -> begin
                ry = bn_c.rules[findfirst(==(:Y), bn_c.variables)]
                is_unate(ry, :A) === :indeterminate && is_unate(ry, :B) === :indeterminate
            end,
            bns_ind
        )

        # RankedCausalLoopDiagram -> realize_ode_ensemble uses sample_rank_magnitudes!
        rcld = CausalLoopDiagrams.ranked_causal_loop_diagram(
            [
                CausalLoopDiagrams.ranked_link(:Water => :Veg, 3),
                CausalLoopDiagrams.ranked_link(:Soil => :Veg, 1),
                CausalLoopDiagrams.ranked_link(:Grazing => :Veg, -2),
                CausalLoopDiagrams.ranked_link(:Veg => :Soil, 2),
                CausalLoopDiagrams.ranked_link(:Fire => :Soil, nothing),
            ]
        )
        ens_sig = realize_ode_ensemble(
            rcld; family = :sigmoid_additive, n_samples = 15, rng = Xoshiro(11)
        )
        @test ens_sig isa RankedEnsemble{SignedSigmoidRealization}
        @test length(ens_sig) == 15
        @test all(W -> CausalLoopDiagrams.verify_rank_order(rcld, W), ens_sig.weight_matrices)

        ens_glv = realize_ode_ensemble(rcld; family = :glv, n_samples = 10, rng = Xoshiro(11))
        @test ens_glv isa RankedEnsemble{LotkaVolterraRealization}

        ens_gm = realize_ode_ensemble(
            rcld; family = :generalized_model, n_samples = 20, rng = Xoshiro(11)
        )
        @test ens_gm isa GeneralizedModelEnsemble
    end

    @testset "2. ResilienceCore.jl extension" begin
        cj = ResilienceCore.linearise(hc_dry, [1.0, 1.0, 1.0]; inputs = inp_rain)
        @test cj isa ResilienceCore.ContinuousJacobian
        @test ResilienceCore.isstable(cj) === true
        lr = local_recovery_rate(hc_dry, [1.0, 1.0, 1.0]; inputs = inp_rain)
        @test isapprox(ResilienceCore.resilience(cj), lr.recovery_rate; atol = 1.0e-12)
        @test isapprox(ResilienceCore.reactivity(cj), lr.reactivity; atol = 1.0e-12)
        @test_throws ArgumentError ResilienceCore.linearise(
            hc_dry, [0.5, 0.5, 0.5]; inputs = inp_rain, check = true
        )
    end

    @testset "3. DynamicalResilience.jl extension" begin
        prof = realization_resilience_profile(
            hc_dry, [0.95, 0.95, 0.95], [0.55, 0.85, 0.85], (0.0, 25.0);
            inputs = inp_rain,
            h_fn = u -> u[1],
            sampler = (x0, rng) -> [0.6 + 0.3 * rand(rng), x0[2], x0[3]],
            n_samples = 10,
            dt = 0.1,
            rng = Xoshiro(3)
        )
        @test prof isa RealizationResilienceProfile
        @test prof.converged === true
        @test prof.is_stable === true
        @test prof.resilience > 0.0
        @test prof.potential === nothing
        @test prof.basin_stability !== nothing
        @test prof.deficit !== nothing

        # 1D realization also produces potential_1d landscape
        rl_not = recursive_logistic(not_oscillator_network(); lambda = 8.0, theta = 0.5)
        prof_1d = realization_resilience_profile(rl_not, [0.45], [0.2], (0.0, 5.0))
        @test prof_1d.converged === true
        @test isapprox(prof_1d.equilibrium[1], 0.5; atol = 1.0e-10)
        @test prof_1d.potential !== nothing
        @test length(prof_1d.potential.attractors) == 1
    end

    @testset "4. DecisionAnalysis.jl extension" begin
        reals = (
            boole_cube = boole_cube(bn_dry; tau = [1.0, 0.5, 4.0]),
            hill_cube = hill_cube(bn_dry; n = 4.0, k = 0.4, tau = [1.0, 0.5, 4.0], normalized = true),
            netflux = netflux_hill(bn_dry; n = 1.8, ec50 = 0.45, tau = [1.0, 0.5, 4.0], transform_inputs = false),
            logistic = recursive_logistic(bn_dry; lambda = 10.0, theta = 0.45, gamma = [1.0, 2.0, 0.25], kappa = [1.0, 2.0, 0.25], transform_inputs = false),
        )
        actions = [:no_action, :seed_only, :soil_and_seed]
        states = [:dry, :wet]
        eval_fn = (real, act, st) -> begin
            r_val = st === :wet ? 1.0 : 0.3
            p_val = (act === :seed_only || act === :soil_and_seed) ? 0.8 : 0.0
            a_val = act === :soil_and_seed ? 0.8 : 0.0
            traj = simulate_realization(
                real, [0.05, 0.05, 0.05], (0.0, 12.0);
                inputs = (; P = p_val, R = r_val, A = a_val), dt = 0.2
            )
            cost = act === :no_action ? 0.0 : (act === :seed_only ? 0.15 : 0.35)
            return traj.u[end, 1] - cost
        end
        cs = realization_conception_set(reals, actions, states, eval_fn)
        @test cs isa DecisionAnalysis.ConceptionSet
        @test length(cs) == 4
        @test all(==(:representational), cs.layers)
        bel = DecisionAnalysis.FiniteBelief(states, [0.4, 0.6])
        audit = DecisionAnalysis.conception_audit(cs, bel)
        @test audit isa DecisionAnalysis.ConceptionAudit
    end

    @testset "5. EcologicalSensitivity.jl extension" begin
        reals = (
            hill_n2 = hill_cube(bn_dry; n = 2.0, k = 0.45, normalized = true),
            hill_n6 = hill_cube(bn_dry; n = 6.0, k = 0.45, normalized = true),
            boole = boole_cube(bn_dry),
        )
        v_draws = [0.2, 0.5, 0.8]           # disturbance intensity (initial V)
        u_draws = [0.6, 0.85, 1.0]          # rainfall uncertainty
        res_vuc = realization_vuc_decomposition(
            reals, v_draws, u_draws,
            (real, v0, r_in) -> begin
                traj = simulate_realization(
                    real, [v0, 0.7, 0.7], (0.0, 10.0);
                    inputs = (; P = 0.0, R = r_in, A = 0.0), dt = 0.2
                )
                return traj.u[end, 1]
            end
        )
        @test res_vuc isa EcologicalSensitivity.ThreeAxisDecompositionResult
        @test isapprox(
            res_vuc.shapley.V + res_vuc.shapley.U + res_vuc.shapley.C, 1.0; atol = 1.0e-12
        )
    end

    @testset "6. ModelProvenance.jl extension" begin
        ledger = realization_commitment_ledger(
            hc_dry; citations = ["Wittmann2009TransformingBoolean"]
        )
        @test ledger isa ModelProvenance.CommitmentLedger
        @test length(ledger) == 5
        @test haskey(ledger, :state_interpretation)
        @test haskey(ledger, :continuous_realization_family)
        vsum = ModelProvenance.verify_commitments(ledger)
        @test vsum.n_commitments == 5
        @test vsum.n_data_resolvable == 2
        @test vsum.n_normative_judgment == 3

        # Also test on LotkaVolterraRealization
        srn_lv = SignedRankedNetwork([:Prey, :Pred], [0 1; -1 0])
        lv = lotka_volterra_realization(srn_lv; r = [1.0, -0.5], A = [-0.5 -0.8; 0.6 -0.3])
        ledger_lv = realization_commitment_ledger(lv)
        @test occursin("absorbing", lowercase(ledger_lv[:boundary_assumption].chosen))
    end

    @testset "7. ExpertElicitation.jl extension" begin
        edges = [:Water => :Veg, :Soil => :Veg, :Grazing => :Veg, :Fire => :Veg, :Noise => :Veg]
        judgements = Any[
            ExpertElicitation.IDEAEstimate(0.6, 1.0, 0.85, 0.8; variable = :w_wv),
            ExpertElicitation.IDEAEstimate(0.15, 0.45, 0.3, 0.8; variable = :w_sv),
            ExpertElicitation.IDEAEstimate(-0.75, -0.35, -0.55, 0.8; variable = :w_gv),
            ExpertElicitation.IDEAEstimate(-0.4, 0.5, 0.05, 0.8; variable = :w_fv),   # straddles 0 -> indeterminate!
            (-0.01, 0.0, 0.01),                                                         # narrow near 0 -> confirmed zero!
        ]
        srn = ranked_network_from_elicitation(
            edges, judgements; max_rank = 3, scope = :target, zero_tol = 0.05, name = "Elicited Dryland"
        )
        @test srn isa SignedRankedNetwork
        @test srn.semantics === :edge_rank
        idx(s) = findfirst(==(s), srn.variables)
        @test srn.ranks[idx(:Water), idx(:Veg)] == 3
        @test srn.ranks[idx(:Soil), idx(:Veg)] == 2 || srn.ranks[idx(:Soil), idx(:Veg)] == 1
        @test srn.ranks[idx(:Grazing), idx(:Veg)] < 0
        @test srn.indeterminate[idx(:Fire), idx(:Veg)] === true
        @test srn.ranks[idx(:Fire), idx(:Veg)] === nothing
        @test srn.indeterminate[idx(:Noise), idx(:Veg)] === false
        @test srn.ranks[idx(:Noise), idx(:Veg)] == 0
    end
end
