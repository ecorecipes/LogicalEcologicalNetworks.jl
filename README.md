# LogicalEcologicalNetworks.jl

[![CI](https://github.com/ecorecipes/LogicalEcologicalNetworks.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/ecorecipes/LogicalEcologicalNetworks.jl/actions/workflows/CI.yml)
[![Documentation](https://github.com/ecorecipes/LogicalEcologicalNetworks.jl/actions/workflows/Documentation.yml/badge.svg)](https://ecorecipes.github.io/LogicalEcologicalNetworks.jl/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Pure-Julia, MIT-licensed, `Catlab`-free, and hard-ODE-solver-free Julia 1.13 package for
**Boolean, Thomas multilevel, and signed/ranked ecological networks**, discrete and
most-permissive dynamics, the complete family of continuous ODE realizations, formal
correspondence audits, and ecological resilience diagnostics.

## Overview

- **Logical Models, AST & I/O**: `BooleanExpr` AST preserving unsimplified formula syntax
  alongside canonical truth tables (`BooleanRule`, `BooleanNetwork`, `survival_rule`,
  `establishment_rule`, `is_unate`, `influence_signs`), Thomas `MultilevelNetwork`,
  `SignedRankedNetwork` (separating `:edge_sign`, `:edge_rank`, `:node_level`, and
  `:direction_field` with explicit `indeterminate` masks), BoolNet `.bnet` and pure-Julia
  MathML-complete SBML-qual I/O, `Tables.jl` views, and eight ecological/mathematical
  benchmarks (`dryland_vsw_network`, `pollinator_assembly_network`,
  `camargue_marsh_network`, `protist_disassembly_network`, `running_rule_network`,
  `not_oscillator_network`, `dague_threshold_network`, `pauleve_ffl_network`).
- **Discrete, Most-Permissive, Fixed-Threshold & DSGRN Dynamics**: `sync_step`,
  `async_successors`, `state_transition_graph`, `fixed_points`, `attractors`,
  `trap_spaces`, `stable_motifs`, Paulevé et al. (2020) `mp_reachable` / `mp_attractors`,
  Dague (2026) `threshold_consistent_reachable`, and DSGRN `dsgrn_wall_labeling` /
  `morse_graph`.
- **Complete Continuous ODE Realization Family**: `boole_cube`, `hill_cube` (ordinary &
  endpoint-normalized + `boolode_target` Eq. 28 identity), `glass_switching` (focal points,
  analytical crossing times, event-driven switching, Gouzé–Sari `filippov_check`),
  `netflux_hill` (strict `ec50^n < 1/2`), `recursive_logistic` (`belgacem_margin_bound`),
  `mendoza_squad` (`gamma >= 1`), `fuzzy_minmax`, `multilevel_interpolation`,
  `signed_sigmoid_ode` (`fcm_stability_comparison`), `lotka_volterra_realization`
  (absorbing zero boundary), `realize_signed_ensemble`, and `generalized_model_ensemble`,
  plus `to_ode_problem` (`SciMLBase.ODEProblem`), `jacobian` (`ForwardDiff`), and pure-Julia
  `simulate_realization`.
- **Formal Correspondence & Ecological Resilience Diagnostics**:
  `verify_vertex_correspondence`, `veliz_cuba_check`, `syntax_sensitivity_audit`,
  `trap_space_invariance_check`, `local_recovery_rate`, `pulse_basin_stability`, and
  `functional_deficit`.
- **Seven Zero-Overwrite Weak-Dependency Extensions**: `CausalLoopDiagrams.jl`,
  `ResilienceCore.jl`, `DynamicalResilience.jl`, `DecisionAnalysis.jl`,
  `EcologicalSensitivity.jl`, `ModelProvenance.jl`, and `ExpertElicitation.jl`.

## Quick Start

```julia
using LogicalEcologicalNetworks

bn = dryland_vsw_network()
inp = (; P = false, R = true, A = false)

# Discrete bistability & stable motifs
fps = fixed_points(bn; inputs = inp)
motifs = stable_motifs(bn; inputs = inp, active_only = true)

# Continuous normalized-HillCube realization (Eq. 53)
real = hill_cube(bn; n = 4.0, k = 0.4, tau = [1.0, 0.5, 4.0], normalized = true)
vc = verify_vertex_correspondence(real; inputs = inp)
lr = local_recovery_rate(real, [1.0, 1.0, 1.0]; inputs = inp)
traj = simulate_realization(real, [0.3, 0.8, 0.8], (0.0, 20.0); inputs = inp)
```

## Tutorials

1. [Boolean-to-ODE Realizations, Syntax Sensitivity, and Mathematical Correspondence](vignettes/01_boolean_to_ode_realizations_and_correspondence/01_boolean_to_ode_realizations_and_correspondence.md)
2. [Dryland Restoration Dynamics, Pollinator Extinction Cascades, and Ecological Resilience](vignettes/02_dryland_restoration_and_pollinator_cascades/02_dryland_restoration_and_pollinator_cascades.md)
3. [Causal Loop Diagrams, Signed and Ranked Ensembles, and Multilevel Ecological Networks](vignettes/03_cld_signed_ranked_and_multilevel_ensembles/03_cld_signed_ranked_and_multilevel_ensembles.md)
