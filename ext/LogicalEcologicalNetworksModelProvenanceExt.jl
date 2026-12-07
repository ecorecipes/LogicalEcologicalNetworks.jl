module LogicalEcologicalNetworksModelProvenanceExt

using LogicalEcologicalNetworks: AbstractRealization, BooleCubeRealization, BooleanNetwork,
    FuzzyMinMaxRealization, GlassSwitchingRealization, HillCubeRealization,
    LotkaVolterraRealization, MendozaSQUADRealization, MultilevelNetwork,
    MultilevelRealization, NetfluxHillRealization, RecursiveLogisticRealization,
    SignedRankedNetwork, SignedSigmoidRealization, network
using ModelProvenance: CommitmentLedger, ConceptualCommitment, verify_commitments

function _realization_family_description(real::AbstractRealization)::Tuple{String, Vector{String}, String}
    if real isa BooleCubeRealization
        return (
            "BooleCube canonical multi-affine polynomial interpolation (Eq. 15, syntax-invariant)",
            ["NormalizedHillCube", "GlassSwitching", "NetfluxHill", "RecursiveLogistic"],
            "Preserves exact truth-table invariance and vertex correspondence without adding Hill steepness or clause-order dependence.",
        )
    elseif real isa HillCubeRealization
        kind = real.normalized ? "Endpoint-normalized HillCube (Eq. 18)" : "Ordinary unnormalized HillCube (Eq. 17)"
        return (
            "$kind canonical truth-table interpolation (syntax-invariant)",
            ["BooleCube", "GlassSwitching", "NetfluxHill", "RecursiveLogistic"],
            real.normalized ?
                "Endpoint-normalized Hill inputs preserve exact Boolean corners and trap-space face invariance while adding sigmoidal response steepness." :
                "Ordinary Hill inputs match BoolODE promoter occupancy (Eq. 28) while trading away exact corner interpolation at x = 1.",
        )
    elseif real isa GlassSwitchingRealization
        return (
            "Glass-Kauffman piecewise-affine threshold switching ODE (Eqs. 6-11)",
            ["BooleCube", "NormalizedHillCube", "RecursiveLogistic"],
            "Retains sharp logical thresholds and exact affine focal points; requires Gouze-Sari Filippov semantics on attracting switching walls.",
        )
    elseif real isa NetfluxHillRealization
        return (
            "Netflux normalized-Hill reaction-clause compilation (Eqs. 22-26; syntax-dependent)",
            ["NormalizedHillCube", "BooleCube", "RecursiveLogistic"],
            "Retains declared EC50 as exact half-response under ec50^n < 1/2 and exposes clause weights and capacities; depends on reaction-clause syntax.",
        )
    elseif real isa RecursiveLogisticRealization
        return (
            "Belgacem recursive product-of-logistics AST realization (Eqs. 32-34; syntax-dependent)",
            ["NormalizedHillCube", "NetfluxHill", "GlassSwitching"],
            "Uses globally smooth logistic literals avoiding negative-power singularities while depending on formula syntax between Boolean corners.",
        )
    elseif real isa MendozaSQUADRealization
        return (
            "Mendoza-Xenarios standardized signed-topology sigmoid ODE (Eq. 13, OR/veto convention)",
            ["FuzzyMinMax", "NormalizedHillCube", "SignedSigmoid"],
            "Standardises qualitative signed-graph dynamics under gamma >= 1 invariance; replaces arbitrary gates by an imposed OR/veto rule.",
        )
    elseif real isa FuzzyMinMaxRealization
        return (
            "Rule-aware fuzzy min/max SQUAD realization (Eq. 14)",
            ["NormalizedHillCube", "MendozaSQUAD", "NetfluxHill"],
            "Preserves arbitrary supplied Boolean rules using piecewise-smooth min/max gates inside a normalized outer sigmoid.",
        )
    elseif real isa MultilevelRealization
        return (
            "Multilevel Thomas $(real.mode) realization over ordered representatives (Eq. 58)",
            ["MultilevelSwitching", "MultilevelMultilinear", "BooleanHillCube"],
            "Extends multivalued ordinal states onto explicit numerical representatives with forward-invariant state bounds.",
        )
    elseif real isa SignedSigmoidRealization
        return (
            "Signed/ranked additive-sigmoid relaxation ODE (Eqs. 55-57)",
            ["LotkaVolterra", "GeneralizedModelEnsemble", "CompatibleBooleanEnsemble"],
            "Constructs a sign- and rank-compatible bounded response model from signed/ranked topology; additive architecture and biases are added assumptions.",
        )
    elseif real isa LotkaVolterraRealization
        return (
            "Generalized Lotka-Volterra literal-abundance ODE (Eq. 59)",
            ["SignedSigmoid", "ConsumerResourceODE", "GeneralizedModelEnsemble"],
            "Models nonnegative population abundances with an absorbing zero extinction boundary when immigration is absent.",
        )
    end
    return (
        string(typeof(real)),
        ["BooleCube", "NormalizedHillCube"],
        "Continuous ODE realization adding kinetic structure beyond discrete logical rules.",
    )
end

function _realization_commitment_ledger(
        real::AbstractRealization;
        model_name::Union{Nothing, AbstractString} = nothing,
        citations::AbstractVector{<:AbstractString} = String[],
        notes::AbstractString = ""
    )::CommitmentLedger
    net = network(real)
    mname = if model_name !== nothing
        String(model_name)
    elseif hasproperty(net, :name) && !isempty(getproperty(net, :name))
        string(getproperty(net, :name), " [", nameof(typeof(real)), "]")
    else
        string(nameof(typeof(real)))
    end
    cites = String[String(c) for c in citations]

    state_chosen, state_alts, boundary_chosen, boundary_alts = if net isa BooleanNetwork
        (
            "Boolean node state interpreted as :$(net.state_meaning)",
            [":functional_level", ":occupancy", ":abundance", ":process"],
            "Boundary regime set to :$(net.boundary_mode)",
            [":open_immigration", ":closed_survival", ":absorbing_lotka_volterra"],
        )
    elseif net isa MultilevelNetwork
        (
            "Multilevel ordered node state interpreted as :$(net.state_meaning) over numerical representatives",
            [":functional_level", ":occupancy", ":abundance", ":process"],
            "Bounded box relaxation over declared multilevel representatives",
            ["Threshold-interval switching", "Log-abundance coordinate transform"],
        )
    elseif net isa SignedRankedNetwork
        b_desc = real isa LotkaVolterraRealization ?
            (
                any(>(0.0), real.immigration) ?
                "Open Lotka-Volterra abundance boundary with explicit immigration" :
                "Closed Lotka-Volterra absorbing zero extinction boundary (I_i = 0)"
            ) :
            "Bounded target-relaxation box over signed/ranked topology"
        (
            "Signed/ranked network semantics declared as :$(net.semantics) (scope=:$(net.scope))",
            [":edge_sign", ":edge_rank", ":node_level", ":direction_field"],
            b_desc,
            ["Closed absorbing abundance boundary", "Open immigration relaxation"],
        )
    else
        (
            "Continuous ecological state variable",
            ["Functional level", "Population abundance"],
            "Declared ODE domain boundary",
            ["Open boundary", "Closed boundary"],
        )
    end

    fam_chosen, fam_alts, fam_just = _realization_family_description(real)

    commitments = ConceptualCommitment[
        ConceptualCommitment(
            :state_interpretation;
            concept = :ecological_state,
            layer = :substantive,
            dimension = :biological_dimension,
            chosen = state_chosen,
            alternatives = state_alts,
            justification = "Logical and signed networks do not uniquely specify whether nodes denote functional levels, thresholded occupancy, literal biomass, or ecosystem processes.",
            citations = cites
        ),
        ConceptualCommitment(
            :boundary_assumption;
            concept = :persistence_and_extinction,
            layer = :substantive,
            dimension = :unit_boundary,
            chosen = boundary_chosen,
            alternatives = boundary_alts,
            justification = "Target relaxation can regenerate variables from zero when targets are positive, whereas closed-community extinction requires an absorbing zero boundary.",
            citations = cites
        ),
        ConceptualCommitment(
            :continuous_realization_family;
            concept = :logical_to_ode_conversion,
            layer = :representational,
            dimension = :scale_representation,
            chosen = fam_chosen,
            alternatives = fam_alts,
            justification = fam_just,
            citations = cites
        ),
        ConceptualCommitment(
            :timescale_separation;
            concept = :response_dynamics,
            layer = :technical,
            dimension = :temporal_frame,
            chosen = "Explicit continuous relaxation timescales / decay rates assigned per variable",
            alternatives = ["Uniform unit timescales", "Empirically calibrated perturbation timescales"],
            justification = "Logical update ordering determines neither absolute physical time units nor relative timescale separation across ecological compartments.",
            citations = cites
        ),
        ConceptualCommitment(
            :response_steepness_and_thresholds;
            concept = :regulatory_kinetics,
            layer = :technical,
            dimension = :element_weighting,
            chosen = "Explicit numerical steepness, threshold, EC50, or order-polytope weight parameters",
            alternatives = ["Parameter ensemble over admissible steepness/thresholds", "Calibrated empirical dose-response curves"],
            justification = "Boolean rules leave numerical thresholds, transfer-function gains, and rank-consistent magnitudes underdetermined; empirical fitting or ensemble analysis is required.",
            citations = cites
        ),
    ]

    ledger = CommitmentLedger(mname, commitments; notes = String(notes))
    verify_commitments(ledger)
    return ledger
end

end # module LogicalEcologicalNetworksModelProvenanceExt
