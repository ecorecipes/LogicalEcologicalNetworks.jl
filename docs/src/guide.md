# User Guide

## Why Boolean-to-ODE Conversion Constructs a Realization, Not a Unique Model

A Boolean rule set specifies what happens at binary vertices ``\\{0, 1\\}^N``; it does not
uniquely determine how interactions interpolate across the continuous interior ``(0, 1)^N``,
nor does it supply response steepness, thresholds, physical timescales, or boundary
semantics. `LogicalEcologicalNetworks.jl` makes every added assumption explicit and
auditable.

## Choosing a Realization Family

| Family | Function | Syntax-Invariant? | Exact Boolean Corners? | Best Suited For |
|:--|:--|:--|:--|:--|
| BooleCube (Eq. 15) | [`boole_cube`](@ref) | Yes | Yes | Canonical multi-affine baseline; exact rational arithmetic |
| Normalized HillCube (Eq. 18) | [`hill_cube`](@ref)`(...; normalized = true)` | Yes | Yes | Sigmoidal continuous realization preserving corners and trap-space faces |
| Ordinary HillCube / BoolODE (Eqs. 17, 27–28) | [`hill_cube`](@ref)`(...; normalized = false)` | Yes | No (``h(1) < 1``) | Matching thermodynamic promoter occupancy |
| Glass Switching (Eqs. 6–11) | [`glass_switching`](@ref) | Yes | Regular domains | Threshold inequalities, analytical crossing times, Filippov sliding |
| Netflux Normalized Hill (Eqs. 22–26) | [`netflux_hill`](@ref) | No (clauses) | Unit weights | Explicit reaction-route weights and capacities with ``\\mathrm{EC}_{50}^n < 1/2`` |
| Recursive Logistic (Eqs. 32–34) | [`recursive_logistic`](@ref) | No (AST) | Asymptotic | Globally smooth logistic gates without fractional-power singularities |
| Mendoza–Xenarios SQUAD (Eq. 13) | [`mendoza_squad`](@ref) | Topology-only | Imposes OR/veto | Historical signed-topology baseline (``\\gamma_i \\ge 1``) |
| Fuzzy Min/Max SQUAD (Eq. 14) | [`fuzzy_minmax`](@ref) | Piecewise | Yes (``\\gamma_i = 1``) | Rule-aware min/max gates inside a normalized sigmoid |
| Multilevel Interpolation (Eq. 58) | [`multilevel_interpolation`](@ref) | Table-level | At representatives | Thomas multivalued ecological states on ordered numerical levels |
| Signed/Ranked Sigmoid & gLV (Eqs. 55–59) | [`signed_sigmoid_ode`](@ref), [`lotka_volterra_realization`](@ref) | Topology/rank | N/A | Ensembles constrained by signs and ordinal ranks; literal abundances |

## Matrix Indexing Convention

Consistent with `CausalLoopDiagrams.jl`, [`influence_signs`](@ref) and
[`SignedRankedNetwork`](@ref) (`signs`, `indeterminate`, `ranks`) use **`[src, dst]`**
indexing: entry `[i, j]` corresponds to the directed influence from variable `i` (source)
to variable `j` (target). Continuous ODE Jacobians (`jacobian(real, x)`) and community
matrices (`LotkaVolterraRealization.A`, `SignedSigmoidRealization.W`) use standard
**`[target, source]`** indexing (``J_{ij} = \\partial f_i / \\partial x_j``).

## Ecosystem Integration

Every [`AbstractRealization`](@ref) lowers cleanly to `SciMLBase.ODEProblem` via
[`to_ode_problem`](@ref) without taking any hard dependency on an ODE solver package, and
bridges transparently to seven optional companions when loaded:

- `using CausalLoopDiagrams`: [`to_causal_loop_diagram`](@ref),
  [`compatible_boolean_networks`](@ref), [`realize_ode_ensemble`](@ref)
- `using ResilienceCore`: `ResilienceCore.linearise(real, xstar; inputs)`
- `using DynamicalResilience`: [`realization_resilience_profile`](@ref)
- `using DecisionAnalysis`: [`realization_conception_set`](@ref)
- `using EcologicalSensitivity`: [`realization_vuc_decomposition`](@ref)
- `using ModelProvenance`: [`realization_commitment_ledger`](@ref)
- `using ExpertElicitation`: [`ranked_network_from_elicitation`](@ref)
