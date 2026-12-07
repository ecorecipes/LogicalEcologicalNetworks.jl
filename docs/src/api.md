# API Reference

```@meta
CurrentModule = LogicalEcologicalNetworks
```

## Module Overview

```@docs
LogicalEcologicalNetworks
```

## Exceptions

```@docs
LogicalNetworkError
LogicalValidationError
RealizationError
MissingLogicalExtensionError
```

## Boolean Expression AST

```@docs
BooleanExpr
BoolVar
BoolConst
BoolNot
BoolAnd
BoolOr
BoolXor
bvar
bconst
bnot
band
bor
bxor
eval_expr
expr_variables
truth_table
dnf_expr
expr_to_string
```

## Core Logical, Multilevel, and Signed/Ranked Models

```@docs
VALID_STATE_MEANINGS
VALID_BOUNDARY_MODES
VALID_SIGNED_SEMANTICS
VALID_RANK_SCOPES
BooleanRule
BooleanNetwork
survival_rule
establishment_rule
evaluate_boolean
is_unate
influence_signs
MultilevelNetwork
evaluate_multilevel
SignedRankedNetwork
```

## File I/O and Tabular Views

```@docs
parse_bnet
write_bnet
parse_sbml_qual
write_sbml_qual
TruthTableView
truth_table_rows
```

## Built-In Ecological and Benchmark Library

```@docs
dryland_vsw_network
pollinator_assembly_network
camargue_marsh_network
protist_disassembly_network
running_rule_network
not_oscillator_network
dague_threshold_network
pauleve_ffl_network
```

## Discrete, Most-Permissive, Fixed-Threshold, and DSGRN Analysis

```@docs
StateTransitionGraph
DiscreteAttractor
TrapSpace
sync_step
async_successors
state_transition_graph
fixed_points
attractors
trap_spaces
stable_motifs
ThresholdReachabilityResult
mp_reachable
mp_attractors
threshold_consistent_reachable
DSGRNWallLabeling
MorseNode
MorseGraph
dsgrn_wall_labeling
morse_graph
```

## Continuous ODE Realizations and Pure-Julia Simulation

```@docs
AbstractRealization
RealizationParams
RealizationTrajectory
network
variable_names
input_names
nvars
evaluate_target
rhs
rhs!
jacobian
to_ode_problem
simulate_realization
BooleCubeRealization
boole_cube
HillCubeRealization
hill_cube
boolode_target
GlassSwitchingRealization
glass_switching
focal_point
next_threshold_crossing
FilippovWallReport
filippov_check
NetfluxHillRealization
netflux_hill
RecursiveLogisticRealization
recursive_logistic
belgacem_margin_bound
MendozaSQUADRealization
mendoza_squad
FuzzyMinMaxRealization
fuzzy_minmax
MultilevelRealization
multilevel_interpolation
```

## Signed/Ranked Realizations, Ensembles, and Generalized Models

```@docs
SignedSigmoidRealization
signed_sigmoid_ode
FCMStabilityComparison
fcm_stability_comparison
LotkaVolterraRealization
lotka_volterra_realization
RankedEnsemble
realize_signed_ensemble
GeneralizedModelEnsemble
generalized_model_ensemble
```

## Mathematical Correspondence and Ecological Resilience Diagnostics

```@docs
VertexCorrespondenceResult
verify_vertex_correspondence
VelizCubaResult
veliz_cuba_check
SyntaxSensitivityResult
syntax_sensitivity_audit
TrapSpaceInvarianceResult
trap_space_invariance_check
LocalRecoveryResult
local_recovery_rate
BasinStabilityResult
pulse_basin_stability
FunctionalDeficitResult
functional_deficit
```

## Weak-Dependency Ecosystem Extensions

```@docs
RealizationResilienceProfile
to_causal_loop_diagram
compatible_boolean_networks
realize_ode_ensemble
realization_resilience_profile
realization_conception_set
realization_vuc_decomposition
realization_commitment_ledger
ranked_network_from_elicitation
```
