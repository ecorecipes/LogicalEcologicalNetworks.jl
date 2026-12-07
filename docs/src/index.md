# LogicalEcologicalNetworks.jl

`LogicalEcologicalNetworks.jl` is a pure-Julia, MIT-licensed, `Catlab`-free, and
hard-ODE-solver-free Julia 1.13 package for Boolean, Thomas multilevel, and signed/ranked
ecological networks in the `ecorecipes` ecosystem.

## Core Capabilities

- **Exact Logical Representations, AST & I/O**:
  - [`BooleanExpr`](@ref) syntax trees preserving unsimplified formula syntax alongside
    canonical truth tables (`1 + sum(b_r << (r - 1))` bit-ordering), so function-level and
    syntax-level ODE converters can be compared directly.
  - [`BooleanNetwork`](@ref) with explicit exogenous inputs, `state_meaning`
    (`:functional_level`, `:occupancy`, `:abundance`, `:process`), `boundary_mode`
    (`:open_immigration`, `:closed_survival`), and ecological survival/establishment templates
    ([`survival_rule`](@ref), [`establishment_rule`](@ref)).
  - Thomas [`MultilevelNetwork`](@ref) with strictly increasing numerical representatives and
    [`SignedRankedNetwork`](@ref) distinguishing `:edge_sign`, `:edge_rank`, `:node_level`,
    and `:direction_field` semantics while keeping indeterminate links strictly distinct
    from confirmed zeros.
  - BoolNet (`.bnet`) and pure-Julia MathML-complete SBML-qual parsers and writers
    ([`parse_bnet`](@ref), [`write_bnet`](@ref), [`parse_sbml_qual`](@ref),
    [`write_sbml_qual`](@ref)) plus `Tables.jl` truth-table views ([`truth_table_rows`](@ref)).
- **Discrete, Most-Permissive, Fixed-Threshold, and DSGRN Analysis**:
  - Synchronous and unitary asynchronous state-transition graphs
    ([`state_transition_graph`](@ref)), exact Tarjan SCC [`attractors`](@ref),
    [`fixed_points`](@ref), [`trap_spaces`](@ref), and [`stable_motifs`](@ref).
  - Exact Paulevé et al. (2020) Most-Permissive reachability ([`mp_reachable`](@ref),
    [`mp_attractors`](@ref)) and Dague (2026) fixed-threshold-consistent reachability
    ([`threshold_consistent_reachable`](@ref)).
  - DSGRN-style switching wall labelings ([`dsgrn_wall_labeling`](@ref)) and condensed
    [`morse_graph`](@ref) analysis.
- **Complete Continuous ODE Realization Family**:
  - [`boole_cube`](@ref) (exact on `Rational{BigInt}` and `Float64`),
    [`hill_cube`](@ref) (ordinary and endpoint-normalized, plus [`boolode_target`](@ref)
    verifying the Eq. 28 promoter-occupancy algebraic identity),
    [`glass_switching`](@ref) (with analytical [`focal_point`](@ref),
    [`next_threshold_crossing`](@ref), event-driven integration, and Gouzé–Sari
    [`filippov_check`](@ref)), [`netflux_hill`](@ref) (strictly enforcing
    ``\\mathrm{EC}_{50}^n < 1/2``), [`recursive_logistic`](@ref) (with
    [`belgacem_margin_bound`](@ref)), [`mendoza_squad`](@ref) (with ``\\gamma_i \\ge 1``
    invariance enforcement), [`fuzzy_minmax`](@ref), [`multilevel_interpolation`](@ref),
    [`signed_sigmoid_ode`](@ref) (with [`fcm_stability_comparison`](@ref)),
    [`lotka_volterra_realization`](@ref) (absorbing zero boundary),
    [`realize_signed_ensemble`](@ref), and [`generalized_model_ensemble`](@ref).
- **Correspondence & Resilience Diagnostics**:
  - [`verify_vertex_correspondence`](@ref), [`veliz_cuba_check`](@ref),
    [`syntax_sensitivity_audit`](@ref), [`trap_space_invariance_check`](@ref),
    [`local_recovery_rate`](@ref), [`pulse_basin_stability`](@ref), and
    [`functional_deficit`](@ref).
- **Seven Zero-Overwrite Weak-Dependency Extensions**:
  - `CausalLoopDiagrams.jl`, `ResilienceCore.jl`, `DynamicalResilience.jl`,
    `DecisionAnalysis.jl`, `EcologicalSensitivity.jl`, `ModelProvenance.jl`, and
    `ExpertElicitation.jl`.
