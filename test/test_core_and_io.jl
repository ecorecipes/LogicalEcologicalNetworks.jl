@testset "Core AST, Models, I/O, and Ecological Library" begin
    @testset "BooleanExpr AST preserves syntax and exact truth-table bit-ordering" begin
        A, B, C = bvar(:A), bvar(:B), bvar(:C)
        e1 = A & (B | C)
        e2 = (A & B) | (A & C)
        @test e1 != e2
        @test expr_variables(e1) == [:A, :B, :C]
        @test expr_variables(e2) == [:A, :B, :C]
        @test truth_table(e1, [:A, :B, :C]) == truth_table(e2, [:A, :B, :C])

        # Exact bit-order check: idx = 1 + sum(b_r << (r - 1))
        # vars = [:A, :B]: (0,0)->1, (1,0)->2, (0,1)->3, (1,1)->4
        tbl_and = truth_table(A & B, [:A, :B])
        @test tbl_and == [false, false, false, true]
        tbl_imp = truth_table(!A | B, [:A, :B])
        @test tbl_imp == [true, false, true, true]
        tbl_xor = truth_table(A ⊻ B, [:A, :B])
        @test tbl_xor == [false, true, true, false]
        @test eval_expr(A ⊻ B, (; A = true, B = false)) === true
        @test eval_expr(A ⊻ B, Dict(:A => true, :B => true)) === false
        @test eval_expr(bconst(true), Dict{Symbol, Bool}()) === true

        # Unsimplified syntax preserved
        dup = A & A
        taut = A | !A
        @test dup != A
        @test taut != bconst(true)
        @test truth_table(dup, [:A]) == [false, true]
        @test truth_table(taut, [:A]) == [true, true]

        # DNF round-trip
        dnf_z = dnf_expr(truth_table((A & !B) | C, [:A, :B, :C]), [:A, :B, :C])
        @test truth_table(dnf_z, [:A, :B, :C]) == truth_table((A & !B) | C, [:A, :B, :C])
    end

    @testset "BooleanRule, BooleanNetwork, unateness, and ecological templates" begin
        bn_run = running_rule_network()
        @test bn_run.variables == [:Z]
        @test bn_run.inputs == [:A, :B, :C]
        @test is_unate(bn_run.rules[1], :A) === :positive
        @test is_unate(bn_run.rules[1], :B) === :negative
        @test is_unate(bn_run.rules[1], :C) === :positive
        @test is_unate(bn_run.rules[1], :Z) === :none
        @test evaluate_boolean(bn_run, [false]; inputs = (; A = false, B = true, C = true)) ==
            [true]  # B does NOT veto C!
        @test evaluate_boolean(bn_run, [false]; inputs = (; A = true, B = true, C = false)) ==
            [false]

        # XOR is non-unate (:indeterminate)
        rx = BooleanRule(:Y, bvar(:A) ⊻ bvar(:B))
        @test is_unate(rx, :A) === :indeterminate
        @test is_unate(rx, :B) === :indeterminate

        # Survival vs establishment templates (Eqs. 45-46)
        r_surv = survival_rule(:X, bvar(:H))
        bn_surv = BooleanNetwork([r_surv]; boundary_mode = :closed_survival)
        @test evaluate_boolean(bn_surv, [false]; inputs = (; H = true)) == [false]
        @test evaluate_boolean(bn_surv, [true]; inputs = (; H = true)) == [true]

        r_est = establishment_rule(:X, bvar(:H), :I)
        bn_est = BooleanNetwork([r_est]; boundary_mode = :open_immigration)
        @test evaluate_boolean(bn_est, [false]; inputs = (; H = true, I = false)) == [false]
        @test evaluate_boolean(bn_est, [false]; inputs = (; H = true, I = true)) == [true]

        # Influence signs [src, dst] orientation check
        bn_dry = dryland_vsw_network()
        S_in = influence_signs(bn_dry; include_inputs = false)
        @test size(S_in) == (3, 3)
        @test S_in[1, 3] === :positive  # V -> S
        @test S_in[3, 2] === :positive  # S -> W
        @test S_in[2, 1] === :positive  # W -> V
        @test S_in[1, 2] === :none      # V -/-> W directly

        # Validation errors
        @test_throws LogicalValidationError BooleanNetwork(
            [:X], Symbol[], [BooleanRule(:X, bvar(:X))]; state_meaning = :invalid
        )
        @test_throws LogicalValidationError BooleanNetwork(
            [:X], [:X], [BooleanRule(:X, bvar(:X))]
        )
    end

    @testset "BoolNet (.bnet) and MathML-complete SBML-qual I/O + Tables.jl" begin
        for bn in (
                dryland_vsw_network(),
                pollinator_assembly_network(),
                camargue_marsh_network(),
                protist_disassembly_network(),
                running_rule_network(),
                not_oscillator_network(),
                dague_threshold_network(),
                pauleve_ffl_network(),
            )
            bnet_str = write_bnet(bn)
            bn_rt = parse_bnet(
                bnet_str; state_meaning = bn.state_meaning, boundary_mode = bn.boundary_mode
            )
            @test bn_rt.variables == bn.variables
            @test Set(bn_rt.inputs) == Set(bn.inputs)
            for i in eachindex(bn.rules)
                @test truth_table(bn_rt.rules[i].expr, bn.rules[i].regulators) ==
                    bn.rules[i].table
            end

            sbml_str = write_sbml_qual(bn)
            bn_sbml = parse_sbml_qual(
                sbml_str; state_meaning = bn.state_meaning, boundary_mode = bn.boundary_mode
            )
            @test bn_sbml.variables == bn.variables
            @test Set(bn_sbml.inputs) == Set(bn.inputs)
            for i in eachindex(bn.rules)
                @test truth_table(bn_sbml.rules[i].expr, bn.rules[i].regulators) ==
                    bn.rules[i].table
            end
        end

        # Verify SBML-qual decodes full MathML XOR (NOT collapsed to edge signs!)
        bn_xor = BooleanNetwork(
            [:Y], [:A, :B], [BooleanRule(:Y, bvar(:A) ⊻ bvar(:B))]; name = "xor_test"
        )
        bn_xor_rt = parse_sbml_qual(write_sbml_qual(bn_xor))
        @test is_unate(bn_xor_rt.rules[1], :A) === :indeterminate
        @test truth_table(bn_xor_rt.rules[1].expr, [:A, :B]) == [false, true, true, false]

        # Tables.jl truth_table_rows
        tt = truth_table_rows(dryland_vsw_network())
        @test Tables.istable(typeof(tt))
        @test Tables.rowaccess(typeof(tt))
        @test Tables.columnaccess(typeof(tt))
        rows = Tables.rows(tt)
        cols = Tables.columns(tt)
        @test length(rows) == 8 + 4 + 4
        @test length(cols.target) == length(rows)
    end

    @testset "MultilevelNetwork and SignedRankedNetwork validation" begin
        # 2-node 3-level Thomas network (levels 0, 1, 2)
        tbl_x = [0, 1, 2]
        tbl_y = [2, 1, 0]
        mn = MultilevelNetwork(
            [:X, :Y], [2, 2], [[:Y], [:X]], [tbl_x, tbl_y];
            representatives = [[0.0, 0.3, 1.0], [-1.0, 0.0, 2.0]],
            name = "multilevel_demo"
        )
        @test evaluate_multilevel(mn, [0, 2]) == [2, 2]
        @test evaluate_multilevel(mn, [2, 0]) == [0, 0]
        @test_throws LogicalValidationError MultilevelNetwork(
            [:X], [2], [[:X]], [[0, 1, 2]]; representatives = [[0.0, 0.5, 0.5]]
        )

        # SignedRankedNetwork [src, dst] with indeterminate link preserved
        S = [0 1 0; 0 0 -1; 0 0 0]
        ind = falses(3, 3)
        ind[3, 1] = true
        R = Matrix{Union{Nothing, Int}}(nothing, 3, 3)
        R[1, 2] = 3
        R[2, 3] = -2
        srn = SignedRankedNetwork(
            [:V, :S, :G], S; semantics = :edge_rank, indeterminate = ind, ranks = R
        )
        @test srn.semantics === :edge_rank
        @test srn.indeterminate[3, 1] === true
        @test srn.signs[3, 1] == 0
        @test srn.ranks[1, 2] == 3

        # Sign-rank contradiction throws LogicalValidationError
        R_bad = copy(R)
        R_bad[1, 2] = -3
        @test_throws LogicalValidationError SignedRankedNetwork(
            [:V, :S, :G], S; semantics = :edge_rank, ranks = R_bad
        )
        # Indeterminate + definite sign throws
        S_bad = copy(S)
        S_bad[3, 1] = 1
        @test_throws LogicalValidationError SignedRankedNetwork(
            [:V, :S, :G], S_bad; semantics = :edge_sign, indeterminate = ind
        )
    end
end
