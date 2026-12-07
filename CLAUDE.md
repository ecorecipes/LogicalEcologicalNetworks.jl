# LogicalEcologicalNetworks.jl

Pure-Julia, MIT-licensed, `Catlab`-free, `ACSets`-free, and hard-ODE-solver-free Julia 1.13
package (ecosystem package #66, UUID `4fa106bc-3dee-4a68-93ec-ef5d7faa808b`) for Boolean,
Thomas multilevel, and signed/ranked ecological networks and their continuous ODE
realizations.

## Architecture & Invariants

- **ADR 0009 purity**: Lean `[deps]` (`EcologicalInterfaces`, `ForwardDiff`,
  `LinearAlgebra`, `Random`, `SciMLBase`, `Statistics`, `Tables`), zero `Catlab`, zero
  `ACSets`, zero hard ODE solver dependencies.
- **Bit-ordering convention**: Every `BooleanRule.table` of length `2^d` is indexed by
  `1 + sum(Int(b[r]) << (r - 1) for r in 1:d)` (`regulators[1]` is bit 0).
- **Syntax vs truth-table separation**: `BooleanRule` preserves the unsimplified
  `BooleanExpr` AST alongside its canonical truth table. Function-level converters
  (`boole_cube`, `hill_cube`, `boolode_target`, `glass_switching`) read ONLY `rule.table`;
  syntax-level converters (`netflux_hill`, `recursive_logistic`, `fuzzy_minmax`) compile
  `rule.expr` directly.
- **Matrix orientation**: `influence_signs(bn)` and `SignedRankedNetwork` (`signs`,
  `indeterminate`, `ranks`) use `[src, dst]` orientation matching `CausalLoopDiagrams.jl`.
  Continuous Jacobians (`jacobian`) and ODE coefficient matrices (`SignedSigmoidRealization.W`,
  `LotkaVolterraRealization.A`) use `[target, source]` orientation.
- **Indeterminate edges are never silently zeroed**: `SignedRankedNetwork.indeterminate`
  keeps unknown/uncertain links distinct from confirmed zeros (`signs[i, j] == 0 && !indeterminate[i, j]`).
- **Zero-overwrite weak-dependency extensions**: All 7 companion bridges in `ext/` use
  either `Base.get_extension` dispatch stubs (`src/extensions.jl`) or non-pirating methods
  on `ResilienceCore.linearise(::AbstractRealization, ...)`.

## Verification Commands

- Tests (all 7 extensions + Aqua + JET + docstrings + zero `Core.Box`):
  `julia +1.13 --project -e 'using Pkg; Pkg.test()'`
- Formatter check:
  `Runic.main(["--check", "--diff", "."])`
- Vignette sync check:
  `julia +1.13 scripts/sync_vignettes.jl --check`
- Strict docs build:
  `julia +1.13 --project=docs docs/make.jl --no-deploy`
- Live Python parity validation:
  `julia +1.13 validation/run_parity.jl /tmp/parity.json && python3 validation/parity_boolean_ode.py /tmp/parity.json`
