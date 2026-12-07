"""
    LogicalEcologicalNetworks

Pure-Julia, MIT-licensed, `Catlab`-free, hard-ODE-solver-free Julia 1.13 package for
Boolean, Thomas multilevel, and signed/ranked ecological networks, discrete and
most-permissive dynamics, continuous ODE realizations, formal correspondence checks, and
ecological resilience diagnostics.

Provides:
- **Core logical representations, AST & I/O**: [`BooleanExpr`](@ref) AST preserving exact
  syntax alongside canonical truth tables ([`BoolVar`](@ref), [`BoolConst`](@ref),
  [`BoolNot`](@ref), [`BoolAnd`](@ref), [`BoolOr`](@ref), [`BoolXor`](@ref),
  [`eval_expr`](@ref), [`expr_variables`](@ref), [`truth_table`](@ref)),
  [`BooleanRule`](@ref), [`BooleanNetwork`](@ref) (with [`survival_rule`](@ref),
  [`establishment_rule`](@ref), [`is_unate`](@ref), [`influence_signs`](@ref)),
  [`MultilevelNetwork`](@ref), [`SignedRankedNetwork`](@ref), BoolNet `.bnet` and
  MathML-complete SBML-qual I/O ([`parse_bnet`](@ref), [`write_bnet`](@ref),
  [`parse_sbml_qual`](@ref), [`write_sbml_qual`](@ref), [`truth_table_rows`](@ref)), and
  built-in ecological and mathematical benchmarks ([`dryland_vsw_network`](@ref),
  [`pollinator_assembly_network`](@ref), [`camargue_marsh_network`](@ref),
  [`protist_disassembly_network`](@ref), [`running_rule_network`](@ref),
  [`not_oscillator_network`](@ref), [`dague_threshold_network`](@ref),
  [`pauleve_ffl_network`](@ref)).
- **Discrete, Most-Permissive, Fixed-Threshold & DSGRN Analysis**: [`sync_step`](@ref),
  [`async_successors`](@ref), [`state_transition_graph`](@ref), [`fixed_points`](@ref),
  [`attractors`](@ref), [`trap_spaces`](@ref), [`stable_motifs`](@ref),
  [`mp_reachable`](@ref), [`mp_attractors`](@ref), [`threshold_consistent_reachable`](@ref),
  [`dsgrn_wall_labeling`](@ref), and [`morse_graph`](@ref).
- **Complete Continuous ODE Realization Family**: [`boole_cube`](@ref),
  [`hill_cube`](@ref) (ordinary and endpoint-normalized, plus [`boolode_target`](@ref)),
  [`glass_switching`](@ref) (with [`focal_point`](@ref),
  [`next_threshold_crossing`](@ref), [`filippov_check`](@ref)),
  [`netflux_hill`](@ref), [`recursive_logistic`](@ref) (with
  [`belgacem_margin_bound`](@ref)), [`mendoza_squad`](@ref), [`fuzzy_minmax`](@ref),
  [`multilevel_interpolation`](@ref), [`signed_sigmoid_ode`](@ref),
  [`lotka_volterra_realization`](@ref), [`realize_signed_ensemble`](@ref),
  [`generalized_model_ensemble`](@ref), [`fcm_stability_comparison`](@ref),
  `SciMLBase.ODEProblem` lowering ([`to_ode_problem`](@ref)), `ForwardDiff` Jacobians
  ([`jacobian`](@ref)), and pure-Julia integrators ([`simulate_realization`](@ref)).
- **Correspondence & Resilience Diagnostics**: [`verify_vertex_correspondence`](@ref),
  [`veliz_cuba_check`](@ref), [`syntax_sensitivity_audit`](@ref),
  [`trap_space_invariance_check`](@ref), [`local_recovery_rate`](@ref),
  [`pulse_basin_stability`](@ref), and [`functional_deficit`](@ref).
- **Seven Zero-Overwrite Weak-Dependency Extensions**: `CausalLoopDiagrams.jl`,
  `ResilienceCore.jl`, `DynamicalResilience.jl`, `DecisionAnalysis.jl`,
  `EcologicalSensitivity.jl`, `ModelProvenance.jl`, and `ExpertElicitation.jl`.
"""
module LogicalEcologicalNetworks

using EcologicalInterfaces: EcologicalInterfaces, final_abundance, species_trajectory
using ForwardDiff: ForwardDiff
using LinearAlgebra: Diagonal, Symmetric, eigvals, norm
using Random: AbstractRNG, Xoshiro
using SciMLBase: SciMLBase
using Statistics: Statistics
using Tables: Tables

# Exceptions (ADR 0013)
export LogicalNetworkError, LogicalValidationError, RealizationError,
    MissingLogicalExtensionError

# Boolean expression AST
export BooleanExpr, BoolVar, BoolConst, BoolNot, BoolAnd, BoolOr, BoolXor
export bvar, bconst, bnot, band, bor, bxor
export eval_expr, expr_variables, truth_table, dnf_expr, expr_to_string

# Core logical, multilevel, and signed/ranked network models
export VALID_STATE_MEANINGS, VALID_BOUNDARY_MODES, VALID_SIGNED_SEMANTICS,
    VALID_RANK_SCOPES
export BooleanRule, BooleanNetwork, MultilevelNetwork, SignedRankedNetwork
export survival_rule, establishment_rule, evaluate_boolean, is_unate, influence_signs,
    evaluate_multilevel

# I/O & Tables.jl
export parse_bnet, write_bnet, parse_sbml_qual, write_sbml_qual
export TruthTableView, truth_table_rows

# Built-in ecological & mathematical benchmark library
export dryland_vsw_network, pollinator_assembly_network, camargue_marsh_network,
    protist_disassembly_network, running_rule_network, not_oscillator_network,
    dague_threshold_network, pauleve_ffl_network

# Discrete, Most-Permissive, Fixed-Threshold & DSGRN analysis
export StateTransitionGraph, DiscreteAttractor, TrapSpace
export sync_step, async_successors, state_transition_graph, fixed_points, attractors,
    trap_spaces, stable_motifs
export ThresholdReachabilityResult
export mp_reachable, mp_attractors, threshold_consistent_reachable
export DSGRNWallLabeling, MorseNode, MorseGraph
export dsgrn_wall_labeling, morse_graph

# Continuous ODE realization family & pure-Julia simulation
export AbstractRealization, RealizationParams, RealizationTrajectory
export BooleCubeRealization, HillCubeRealization, GlassSwitchingRealization,
    FilippovWallReport, NetfluxHillRealization, RecursiveLogisticRealization,
    MendozaSQUADRealization, FuzzyMinMaxRealization, MultilevelRealization
export network, variable_names, input_names, nvars
export evaluate_target, rhs, rhs!, jacobian, to_ode_problem, simulate_realization
export boole_cube, hill_cube, boolode_target, glass_switching, focal_point,
    next_threshold_crossing, filippov_check, netflux_hill, recursive_logistic,
    belgacem_margin_bound, mendoza_squad, fuzzy_minmax, multilevel_interpolation
export species_trajectory, final_abundance

# Signed/ranked ODE realizations, ensembles & generalized models
export SignedSigmoidRealization, FCMStabilityComparison, LotkaVolterraRealization,
    RankedEnsemble, GeneralizedModelEnsemble
export signed_sigmoid_ode, fcm_stability_comparison, lotka_volterra_realization,
    realize_signed_ensemble, generalized_model_ensemble

# Mathematical correspondence & ecological resilience diagnostics
export VertexCorrespondenceResult, VelizCubaResult, SyntaxSensitivityResult,
    TrapSpaceInvarianceResult, LocalRecoveryResult, BasinStabilityResult,
    FunctionalDeficitResult
export verify_vertex_correspondence, veliz_cuba_check, syntax_sensitivity_audit,
    trap_space_invariance_check, local_recovery_rate, pulse_basin_stability,
    functional_deficit

# Weak-dependency extension types & entry points
export RealizationResilienceProfile
export to_causal_loop_diagram, compatible_boolean_networks, realize_ode_ensemble,
    realization_resilience_profile, realization_conception_set,
    realization_vuc_decomposition, realization_commitment_ledger,
    ranked_network_from_elicitation

include("errors.jl")
include("expr.jl")
include("models.jl")
include("io.jl")
include("library.jl")
include("discrete.jl")
include("most_permissive.jl")
include("dsgrn.jl")
include("realizations.jl")
include("ensembles.jl")
include("diagnostics.jl")
include("extensions.jl")

end # module LogicalEcologicalNetworks
