@testset "Weak-dependency extension stubs (before loading companions)" begin
    bn = dryland_vsw_network()
    r = hill_cube(bn)

    @test_throws MissingLogicalExtensionError to_causal_loop_diagram(bn)
    @test_throws MissingLogicalExtensionError compatible_boolean_networks(nothing)
    @test_throws MissingLogicalExtensionError realize_ode_ensemble(nothing)
    @test_throws MissingLogicalExtensionError realization_resilience_profile(
        r, [1.0, 1.0, 1.0], [0.5, 0.5, 0.5], (0.0, 5.0)
    )
    @test_throws MissingLogicalExtensionError realization_conception_set(
        (; hill = r), [:a1], [:s1], (real, a, s) -> 1.0
    )
    @test_throws MissingLogicalExtensionError realization_vuc_decomposition(
        (; hill = r), [0.1], [1.0], (real, v, u) -> 1.0
    )
    @test_throws MissingLogicalExtensionError realization_commitment_ledger(r)
    @test_throws MissingLogicalExtensionError ranked_network_from_elicitation(
        [:A => :B], [(0.2, 0.5, 0.8)]
    )

    err = MissingLogicalExtensionError(:to_causal_loop_diagram, :CausalLoopDiagrams)
    msg = sprint(showerror, err)
    @test occursin("to_causal_loop_diagram", msg)
    @test occursin("CausalLoopDiagrams", msg)
end
