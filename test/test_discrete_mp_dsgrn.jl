@testset "Discrete, Most-Permissive, Fixed-Threshold, and DSGRN Analysis" begin
    @testset "Dryland VSW bistability, trap spaces, and stable motifs" begin
        bn = dryland_vsw_network()
        inp_rain = (; P = false, R = true, A = false)
        fps = fixed_points(bn; inputs = inp_rain)
        @test fps == [[false, false, false], [true, true, true]]

        atts_async = attractors(bn; mode = :async, inputs = inp_rain)
        @test length(atts_async) == 2
        @test all(a -> a.kind === :fixed_point, atts_async)

        ts = trap_spaces(bn; inputs = inp_rain)
        min_ts = filter(t -> t.is_minimal, ts)
        @test length(min_ts) == 2
        @test mp_attractors(bn; inputs = inp_rain) == min_ts

        motifs = stable_motifs(bn; inputs = inp_rain)
        @test any(m -> m.fixed == Dict(:V => false), motifs)
        active_motifs = stable_motifs(bn; inputs = inp_rain, active_only = true)
        @test length(active_motifs) == 1
        @test active_motifs[1].fixed == Dict(:V => true, :W => true, :S => true)

        # Under joint restoration (P=true, R=true, A=true), degraded fixed point disappears
        fps_rest = fixed_points(bn; inputs = (; P = true, R = true, A = true))
        @test fps_rest == [[true, true, true]]
    end

    @testset "Pollinator assembly cascades and closed protist disassembly" begin
        bn_pol = pollinator_assembly_network()
        fps_closed = fixed_points(bn_pol; inputs = (; Imm = false))
        @test [false, false, false, false, false] in fps_closed
        @test [true, true, true, true, true] in fps_closed
        # Removing hub P1 triggers full cascading collapse under async & sync
        @test mp_reachable(bn_pol, [false, true, true, true, true]; inputs = (; Imm = false))[1] ==
            [false, false, false, false, false]
        # Removing specialist A3 stays localised (4-species community remains fixed point)
        @test evaluate_boolean(bn_pol, [true, true, true, true, false]; inputs = (; Imm = false)) ==
            [true, true, true, true, false]

        # Protist disassembly splits into 2 irreversible terminal states from (1,1,1,1)
        bn_prot = protist_disassembly_network()
        succs = async_successors(bn_prot, [true, true, true, true])
        @test length(succs) == 2  # Bacteria crash OR Flagellate suppression
        r_mp = mp_reachable(bn_prot, [true, true, true, true])
        @test [true, false, true, true] in r_mp
        @test [false, false, false, false] in r_mp
        fps_prot = fixed_points(bn_prot)
        @test [true, false, true, true] in fps_prot
        @test [false, false, false, false] in fps_prot
    end

    @testset "Dague (2026) exact 3 ⊂ 5 ⊂ 8 separation and Paulevé Eq. 42" begin
        bn_dague = dague_threshold_network()
        init = [false, false, false]

        # Async reachable from 000 via STG BFS
        stg = state_transition_graph(bn_dague; mode = :async)
        visited = Set{Int}((1,))
        q = [1]
        while !isempty(q)
            u = popfirst!(q)
            for v in stg.adjacency[u]
                if !(v in visited)
                    push!(visited, v)
                    push!(q, v)
                end
            end
        end
        async_set = Set([stg.states[i] for i in visited])
        thresh_res = threshold_consistent_reachable(bn_dague, init)
        thresh_set = Set(thresh_res.reachable)
        mp_list = mp_reachable(bn_dague, init)
        mp_set = Set(mp_list)

        @test length(async_set) == 3
        @test length(thresh_set) == 5
        @test length(mp_set) == 8
        @test issubset(async_set, thresh_set) && async_set != thresh_set
        @test issubset(thresh_set, mp_set) && thresh_set != mp_set
        @test all(s -> haskey(thresh_res.witness_maps, s), thresh_res.reachable)

        # Paulevé Eq. 42 FFL: 3 async ⊂ 4 fixed-threshold ⊂ 5 MP
        bn_ffl = pauleve_ffl_network()
        t_ffl = threshold_consistent_reachable(bn_ffl, init)
        m_ffl = mp_reachable(bn_ffl, init)
        @test length(t_ffl.reachable) == 4
        @test [true, true, true] in t_ffl.reachable
        @test length(m_ffl) == 5
    end

    @testset "NOT oscillator & DSGRN wall labeling / Morse graph" begin
        bn_not = not_oscillator_network()
        @test isempty(fixed_points(bn_not))
        atts_sync = attractors(bn_not; mode = :sync)
        @test length(atts_sync) == 1 && atts_sync[1].kind === :limit_cycle
        @test length(atts_sync[1].states) == 2

        wl_not = dsgrn_wall_labeling(bn_not)
        @test wl_not.wall_types[(1, 2, 1)] === :attracting
        mg_not = morse_graph(wl_not)
        @test length(mg_not.nodes) == 1
        @test mg_not.nodes[1].annotation === :XC

        # Dryland bistable Morse graph has 2 :FP nodes
        bn_dry = dryland_vsw_network()
        mg_dry = morse_graph(bn_dry; inputs = (; P = false, R = true, A = false))
        fp_nodes = filter(n -> n.annotation === :FP, mg_dry.nodes)
        @test length(fp_nodes) == 2

        # Multi-threshold DSGRN wall labeling on Paulevé Eq. 42 with θ_{1,2} < θ_{1,3}
        wl_ffl = dsgrn_wall_labeling(
            pauleve_ffl_network();
            thresholds = Dict((:x1, :x2) => 0.3, (:x1, :x3) => 0.7, (:x2, :x3) => 0.5)
        )
        @test length(wl_ffl.thresholds[1]) == 2
        @test length(wl_ffl.cells) == 3 * 2 * 2
        mg_ffl = morse_graph(wl_ffl)
        @test any(n -> n.annotation === :FP, mg_ffl.nodes)
    end
end
