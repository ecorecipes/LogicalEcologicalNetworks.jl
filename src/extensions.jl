# Shared result types and zero-overwrite weak-dependency extension stubs (`Base.get_extension`)
# for all seven optional ecosystem companions:
#   1. CausalLoopDiagrams.jl
#   2. ResilienceCore.jl (direct method on ResilienceCore.linearise in ext/)
#   3. DynamicalResilience.jl
#   4. DecisionAnalysis.jl
#   5. EcologicalSensitivity.jl
#   6. ModelProvenance.jl
#   7. ExpertElicitation.jl

"""
    RealizationResilienceProfile

Combined steady-state, local linearisation (`ResilienceCore.ContinuousJacobian`), optional
1D potential landscape, optional pulse basin stability, and optional transient functional
deficit profile for an [`AbstractRealization`](@ref), returned by
[`realization_resilience_profile`](@ref) (requires `using DynamicalResilience`).

# Fields
- `equilibrium::Vector{Float64}`: Newton-refined steady state from `DynamicalResilience.steady_state`.
- `converged::Bool`: whether steady-state refinement converged.
- `residual::Float64`: ``\\|f(x^*)\\|_\\infty`` at the refined equilibrium.
- `continuous_jacobian::Any`: `ResilienceCore.ContinuousJacobian` from `DynamicalResilience.linearise`.
- `resilience::Float64`: local asymptotic recovery rate ``r_\\infty``.
- `reactivity::Float64`: initial reactivity ``\\nu_0``.
- `is_stable::Bool`: whether `continuous_jacobian` is asymptotically stable.
- `potential::Any`: 1D potential landscape from `DynamicalResilience.potential_1d` when
  `nvars(real) == 1`, else `nothing`.
- `basin_stability::Any`: pulse basin-stability result when `sampler` is supplied, else `nothing`.
- `deficit::Union{Nothing, FunctionalDeficitResult}`: transient functional-deficit result
  when `h_fn` is supplied, else `nothing`.
"""
struct RealizationResilienceProfile
    equilibrium::Vector{Float64}
    converged::Bool
    residual::Float64
    continuous_jacobian::Any
    resilience::Float64
    reactivity::Float64
    is_stable::Bool
    potential::Any
    basin_stability::Any
    deficit::Union{Nothing, FunctionalDeficitResult}
end

function Base.show(io::IO, p::RealizationResilienceProfile)
    return print(
        io, "RealizationResilienceProfile(converged=", p.converged,
        ", stable=", p.is_stable,
        ", resilience=", round(p.resilience; digits = 4),
        ", reactivity=", round(p.reactivity; digits = 4), ")"
    )
end

"""
    to_causal_loop_diagram(bn::BooleanNetwork; include_inputs = false) -> CausalLoopDiagram

Forgetful projection from a [`BooleanNetwork`](@ref) to a
`CausalLoopDiagrams.CausalLoopDiagram` in the six-element `Polarity` rig: unate positive
influences map to `POSITIVE`, unate negative influences map to `NEGATIVE`, non-unate
(context-dependent, e.g. XOR) influences map to `INDETERMINATE`, and dummy / absent
influences (`:none`) are omitted.

Requires `using CausalLoopDiagrams` (extension `LogicalEcologicalNetworksCausalLoopDiagramsExt`).
"""
function to_causal_loop_diagram(args...; kwargs...)
    ext = Base.get_extension(
        LogicalEcologicalNetworks, :LogicalEcologicalNetworksCausalLoopDiagramsExt
    )
    ext === nothing &&
        throw(MissingLogicalExtensionError(:to_causal_loop_diagram, :CausalLoopDiagrams))
    return ext._to_causal_loop_diagram(args...; kwargs...)
end

"""
    compatible_boolean_networks(cld::AbstractCausalLoopDiagram;
                                max_networks = 64,
                                state_meaning = :functional_level,
                                boundary_mode = :open_immigration) -> Vector{BooleanNetwork}

Enumerate [`BooleanNetwork`](@ref) realizations whose influence signs are compatible with
the polarities of `cld`. Definite `POSITIVE`/`NEGATIVE` links restrict local rules to
matching unate functions, whereas `INDETERMINATE` links unlock non-unate (e.g. XOR) gates.

Requires `using CausalLoopDiagrams` (extension `LogicalEcologicalNetworksCausalLoopDiagramsExt`).
"""
function compatible_boolean_networks(args...; kwargs...)
    ext = Base.get_extension(
        LogicalEcologicalNetworks, :LogicalEcologicalNetworksCausalLoopDiagramsExt
    )
    ext === nothing &&
        throw(
        MissingLogicalExtensionError(:compatible_boolean_networks, :CausalLoopDiagrams)
    )
    return ext._compatible_boolean_networks(args...; kwargs...)
end

"""
    realize_ode_ensemble(cld::AbstractCausalLoopDiagram;
                         family = :sigmoid_additive,
                         n_samples = 50,
                         bounds = (0.1, 2.0),
                         indeterminate_bounds = (-2.0, 2.0),
                         rng = Xoshiro(1),
                         kwargs...)

Sample an ODE realization ensemble (`family = :sigmoid_additive`, `:glv`, or
`:generalized_model`) compatible with `cld`. When `cld` is a
`CausalLoopDiagrams.RankedCausalLoopDiagram`, delegates order-polytope weight sampling
directly to `CausalLoopDiagrams.sample_rank_magnitudes`.

Requires `using CausalLoopDiagrams` (extension `LogicalEcologicalNetworksCausalLoopDiagramsExt`).
"""
function realize_ode_ensemble(args...; kwargs...)
    ext = Base.get_extension(
        LogicalEcologicalNetworks, :LogicalEcologicalNetworksCausalLoopDiagramsExt
    )
    ext === nothing &&
        throw(MissingLogicalExtensionError(:realize_ode_ensemble, :CausalLoopDiagrams))
    return ext._realize_ode_ensemble(args...; kwargs...)
end

"""
    realization_resilience_profile(real::AbstractRealization,
                                   xstar::AbstractVector{<:Real},
                                   u0::AbstractVector{<:Real},
                                   tspan::Tuple{Real, Real};
                                   inputs = nothing,
                                   alg = nothing,
                                   h_fn = nothing,
                                   h_baseline = nothing,
                                   sampler = nothing,
                                   n_samples = 100,
                                   xrange = (0.0, 1.0),
                                   rng = Xoshiro(1),
                                   kwargs...) -> RealizationResilienceProfile

Wire [`to_ode_problem`](@ref)`(real, u0, tspan; inputs)` directly into
`DynamicalResilience.steady_state`, `DynamicalResilience.linearise`, `potential_1d` (for
1D realizations), optional pulse basin stability (`DynamicalResilience.basin_stability`
when an ODE algorithm `alg` is provided, or [`pulse_basin_stability`](@ref) otherwise), and
optional [`functional_deficit`](@ref).

Requires `using DynamicalResilience` (extension `LogicalEcologicalNetworksDynamicalResilienceExt`).
"""
function realization_resilience_profile(args...; kwargs...)
    ext = Base.get_extension(
        LogicalEcologicalNetworks, :LogicalEcologicalNetworksDynamicalResilienceExt
    )
    ext === nothing &&
        throw(
        MissingLogicalExtensionError(:realization_resilience_profile, :DynamicalResilience)
    )
    return ext._realization_resilience_profile(args...; kwargs...)
end

"""
    realization_conception_set(realizations_by_name,
                               actions::AbstractVector{Symbol},
                               states::AbstractVector{Symbol},
                               eval_fn;
                               layers = nothing,
                               metadata = nothing) -> DecisionAnalysis.ConceptionSet

Build a `DecisionAnalysis.ConceptionSet` treating rival continuous ODE realizations (for
example `BooleCube`, `NormalizedHillCube`, `NetfluxHill`, `RecursiveLogistic`) as distinct
representational conceptions over shared `actions` and `states`, evaluated via
`eval_fn(realization, action, state) -> Real`.

The resulting `ConceptionSet` passes directly to `DecisionAnalysis.conception_audit`,
`DecisionAnalysis.value_frame_voi`, and `DecisionAnalysis.conception_guardrail_audit`.

Requires `using DecisionAnalysis` (extension `LogicalEcologicalNetworksDecisionAnalysisExt`).
"""
function realization_conception_set(args...; kwargs...)
    ext = Base.get_extension(
        LogicalEcologicalNetworks, :LogicalEcologicalNetworksDecisionAnalysisExt
    )
    ext === nothing &&
        throw(MissingLogicalExtensionError(:realization_conception_set, :DecisionAnalysis))
    return ext._realization_conception_set(args...; kwargs...)
end

"""
    realization_vuc_decomposition(realizations_by_name,
                                  v_draws,
                                  u_draws,
                                  eval_fn;
                                  v_weights = nothing,
                                  u_weights = nothing,
                                  conception_weights = nothing) -> EcologicalSensitivity.ThreeAxisDecompositionResult

Delegate to `EcologicalSensitivity.vuc_decomposition` to decompose outcome variance via
exact three-way functional ANOVA and 3-player Shapley effects across:
- `:V` — aleatory disturbance variability (`v_draws`),
- `:U` — epistemic kinetic parameter uncertainty (`u_draws`), and
- `:C` — representational converter/realization choice (`realizations_by_name`),

evaluated via `eval_fn(realization, v, u) -> Real`.

Requires `using EcologicalSensitivity` (extension `LogicalEcologicalNetworksEcologicalSensitivityExt`).
"""
function realization_vuc_decomposition(args...; kwargs...)
    ext = Base.get_extension(
        LogicalEcologicalNetworks, :LogicalEcologicalNetworksEcologicalSensitivityExt
    )
    ext === nothing &&
        throw(
        MissingLogicalExtensionError(:realization_vuc_decomposition, :EcologicalSensitivity)
    )
    return ext._realization_vuc_decomposition(args...; kwargs...)
end

"""
    realization_commitment_ledger(real::AbstractRealization;
                                  model_name = nothing,
                                  citations = String[],
                                  notes = "") -> ModelProvenance.CommitmentLedger

Build and verify (`ModelProvenance.verify_commitments`) a `ModelProvenance.CommitmentLedger`
explicitly disclosing every substantive, representational, and technical assumption added
beyond the underlying logical network (state interpretation, boundary/immigration regime,
ODE realization family and syntax invariance, timescale separation, and response steepness
and thresholds).

Requires `using ModelProvenance` (extension `LogicalEcologicalNetworksModelProvenanceExt`).
"""
function realization_commitment_ledger(args...; kwargs...)
    ext = Base.get_extension(
        LogicalEcologicalNetworks, :LogicalEcologicalNetworksModelProvenanceExt
    )
    ext === nothing &&
        throw(MissingLogicalExtensionError(:realization_commitment_ledger, :ModelProvenance))
    return ext._realization_commitment_ledger(args...; kwargs...)
end

"""
    ranked_network_from_elicitation(edges,
                                    judgements;
                                    variables = nothing,
                                    max_rank = 3,
                                    scope = :target,
                                    target_confidence = 0.80,
                                    zero_tol = 0.05,
                                    name = "") -> SignedRankedNetwork

Convert elicited expert intervals or medians (`ExpertElicitation.IDEAEstimate`,
`RescaledIDEAEstimate`, `FittedElicitation`, `QuantileJudgement`, `(low, best, high)` /
`(low, high)` tuples, or scalar medians) for directed `edges` into a
[`SignedRankedNetwork`](@ref) with `semantics = :edge_rank`.

Intervals strictly above `zero_tol` or strictly below `-zero_tol` receive definite signs
and ordinal ranks in `1..max_rank`; intervals narrowly within `[-zero_tol, zero_tol]` become
confirmed zeros (`rank = 0`); and intervals straddling zero with wider uncertainty are
flagged `indeterminate = true` (`rank = nothing`) rather than silently zeroed.

Requires `using ExpertElicitation` (extension `LogicalEcologicalNetworksExpertElicitationExt`).
"""
function ranked_network_from_elicitation(args...; kwargs...)
    ext = Base.get_extension(
        LogicalEcologicalNetworks, :LogicalEcologicalNetworksExpertElicitationExt
    )
    ext === nothing &&
        throw(
        MissingLogicalExtensionError(:ranked_network_from_elicitation, :ExpertElicitation)
    )
    return ext._ranked_network_from_elicitation(args...; kwargs...)
end
