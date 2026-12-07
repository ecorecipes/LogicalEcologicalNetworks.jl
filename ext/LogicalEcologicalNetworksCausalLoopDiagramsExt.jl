module LogicalEcologicalNetworksCausalLoopDiagramsExt

using CausalLoopDiagrams: AbstractCausalLoopDiagram, CausalLoopDiagram, INDETERMINATE,
    NEGATIVE, NONNEGATIVE, NONPOSITIVE, NO_EFFECT, POSITIVE, Polarity,
    RankedCausalLoopDiagram, add_factor!, add_link!, factor_names, nfactors,
    polarity_matrix, rank_matrix, sample_rank_magnitudes
using LogicalEcologicalNetworks: BooleanExpr, BooleanNetwork, BooleanRule,
    LogicalValidationError, RealizationError, SignedRankedNetwork,
    _build_ensemble_from_weights, _generalized_ensemble_from_weights, band, bconst, bnot,
    bor, bvar, dnf_expr, influence_signs, is_unate
using Random: AbstractRNG, Xoshiro

function _to_causal_loop_diagram(
        bn::BooleanNetwork;
        include_inputs::Bool = false
    )::CausalLoopDiagram
    cld = CausalLoopDiagram()
    srcs = include_inputs ? vcat(bn.variables, bn.inputs) : bn.variables
    for f in srcs
        add_factor!(cld, f)
    end
    M = influence_signs(bn; include_inputs = include_inputs)
    ns = length(srcs)
    nv = length(bn.variables)
    for i in 1:ns, j in 1:nv
        s = M[i, j]
        s === :none && continue
        pol = s === :positive ? POSITIVE :
            s === :negative ? NEGATIVE : INDETERMINATE
        add_link!(cld, srcs[i], bn.variables[j], pol)
    end
    return cld
end

function _polarity_compatible_unate(pol::Polarity, u::Symbol)::Bool
    pol == POSITIVE && return u === :positive
    pol == NEGATIVE && return u === :negative
    pol == NONNEGATIVE && return (u === :positive || u === :none)
    pol == NONPOSITIVE && return (u === :negative || u === :none)
    pol == NO_EFFECT && return u === :none
    # INDETERMINATE admits non-unate (context-dependent) or arbitrary dependence
    return true
end

function _candidate_rules_for_node(
        target::Symbol,
        regs::Vector{Symbol},
        pols::Vector{Polarity},
        limit::Int
    )::Vector{BooleanRule}
    d = length(regs)
    if d == 0
        return BooleanRule[
            BooleanRule(target, bconst(false)),
            BooleanRule(target, bconst(true)),
        ]
    end

    has_indet = any(==(INDETERMINATE), pols)
    if d <= 4
        # Exact enumeration of truth tables; prioritise non-unate rules when INDETERMINATE
        # links are present so XOR / context-dependent realizations are always surfaced.
        nrows = 1 << d
        ntables = 1 << nrows
        non_unate = BooleanRule[]
        unate = BooleanRule[]
        tbl = Vector{Bool}(undef, nrows)
        for tcode in 0:(ntables - 1)
            @inbounds for r in 1:nrows
                tbl[r] = ((tcode >> (r - 1)) & 1) == 1
            end
            cand = BooleanRule(target, regs, copy(tbl), nothing)
            ok = true
            has_non_unate_indet = false
            for k in 1:d
                u = is_unate(cand, regs[k])
                if !_polarity_compatible_unate(pols[k], u)
                    ok = false
                    break
                end
                if pols[k] == INDETERMINATE && u === :indeterminate
                    has_non_unate_indet = true
                end
            end
            ok || continue
            ex = dnf_expr(cand.table, regs)
            rule_with_expr = BooleanRule(target, regs, cand.table, ex)
            if has_non_unate_indet
                push!(non_unate, rule_with_expr)
            else
                push!(unate, rule_with_expr)
            end
            if has_indet
                length(non_unate) >= limit && length(unate) >= limit && break
            else
                length(unate) >= limit && break
            end
        end
        combined = vcat(non_unate, unate)
        return length(combined) <= limit ? combined : combined[1:limit]
    end

    # High in-degree fallback: canonical AND and OR rules matching definite signs
    lits = BooleanExpr[
        (pols[k] == NEGATIVE || pols[k] == NONPOSITIVE) ? bnot(bvar(regs[k])) : bvar(regs[k])
            for k in 1:d
    ]
    return BooleanRule[
        BooleanRule(target, band(lits); regulators = regs),
        BooleanRule(target, bor(lits); regulators = regs),
    ]
end

function _compatible_boolean_networks(
        cld::AbstractCausalLoopDiagram;
        max_networks::Integer = 64,
        state_meaning::Symbol = :functional_level,
        boundary_mode::Symbol = :open_immigration
    )::Vector{BooleanNetwork}
    mn = Int(max_networks)
    mn >= 1 || throw(LogicalValidationError("max_networks must be >= 1, got $max_networks"))
    fnames = Symbol[f for f in factor_names(cld)]
    n = length(fnames)
    n >= 1 || throw(LogicalValidationError("CLD must contain at least one factor"))
    P = polarity_matrix(cld)

    per_node = Vector{Vector{BooleanRule}}(undef, n)
    for j in 1:n
        regs = Symbol[]
        pols = Polarity[]
        for i in 1:n
            p = P[i, j]
            p == NO_EFFECT && continue
            push!(regs, fnames[i])
            push!(pols, p)
        end
        cands = _candidate_rules_for_node(fnames[j], regs, pols, max(16, mn))
        isempty(cands) && return BooleanNetwork[]
        per_node[j] = cands
    end

    # Cartesian product enumeration capped at `max_networks`
    results = BooleanNetwork[]
    counts = Int[length(c) for c in per_node]
    idxs = ones(Int, n)
    while length(results) < mn
        rvec = BooleanRule[per_node[j][idxs[j]] for j in 1:n]
        push!(
            results,
            BooleanNetwork(
                fnames, Symbol[], rvec;
                state_meaning = state_meaning, boundary_mode = boundary_mode
            )
        )
        # Advance mixed-radix counter
        pos = n
        while pos >= 1
            idxs[pos] += 1
            if idxs[pos] <= counts[pos]
                break
            else
                idxs[pos] = 1
                pos -= 1
            end
        end
        pos == 0 && break
    end
    return results
end

function _cld_to_signed_ranked(cld::AbstractCausalLoopDiagram)::SignedRankedNetwork
    fnames = Symbol[f for f in factor_names(cld)]
    n = length(fnames)
    P = polarity_matrix(cld)
    S = zeros(Int, n, n)
    ind = falses(n, n)
    for i in 1:n, j in 1:n
        p = P[i, j]
        if p == POSITIVE
            S[i, j] = 1
        elseif p == NEGATIVE
            S[i, j] = -1
        elseif p == NO_EFFECT
            S[i, j] = 0
        else
            # INDETERMINATE, NONNEGATIVE, NONPOSITIVE stay indeterminate rather than zeroed
            ind[i, j] = true
        end
    end
    if cld isa RankedCausalLoopDiagram
        R_raw = rank_matrix(cld)
        R = Matrix{Union{Nothing, Int}}(nothing, n, n)
        for i in 1:n, j in 1:n
            if !ind[i, j] && R_raw[i, j] !== nothing
                R[i, j] = R_raw[i, j]
            end
        end
        return SignedRankedNetwork(
            fnames, S;
            semantics = :edge_rank,
            indeterminate = ind,
            ranks = R,
            scope = cld.scope,
            max_rank = cld.max_rank
        )
    end
    return SignedRankedNetwork(fnames, S; semantics = :edge_sign, indeterminate = ind)
end

function _realize_ode_ensemble(
        cld::AbstractCausalLoopDiagram;
        family::Symbol = :sigmoid_additive,
        n_samples::Integer = 50,
        bounds::Tuple{Real, Real} = (0.1, 2.0),
        indeterminate_bounds::Tuple{Real, Real} = (-2.0, 2.0),
        tau_bounds::Tuple{Real, Real} = (0.5, 2.0),
        bias_bounds::Tuple{Real, Real} = (-0.5, 0.5),
        self_damping_bounds::Tuple{Real, Real} = (1.0, 2.5),
        growth_bounds::Tuple{Real, Real} = (0.2, 1.5),
        alpha_bounds::Tuple{Real, Real} = (0.2, 2.0),
        self_loss_bounds::Tuple{Real, Real} = (1.0, 2.5),
        immigration::Union{Nothing, AbstractVector{<:Real}} = nothing,
        rng::AbstractRNG = Xoshiro(1)
    )
    family in (:sigmoid_additive, :glv, :generalized_model) ||
        throw(
        RealizationError(
            "family must be :sigmoid_additive, :glv, or :generalized_model; got :$family"
        )
    )
    srn = _cld_to_signed_ranked(cld)
    n = nfactors(cld)
    imm = immigration === nothing ? zeros(Float64, n) : Float64[Float64(x) for x in immigration]
    if cld isa RankedCausalLoopDiagram
        Ws = sample_rank_magnitudes(
            cld;
            n_samples = Int(n_samples),
            scope = cld.scope,
            bounds = bounds,
            indeterminate_bounds = indeterminate_bounds,
            rng = rng
        )
        if family === :generalized_model
            return _generalized_ensemble_from_weights(
                srn, Ws,
                (Float64(alpha_bounds[1]), Float64(alpha_bounds[2])),
                (Float64(self_loss_bounds[1]), Float64(self_loss_bounds[2])),
                rng
            )
        end
        return _build_ensemble_from_weights(
            srn, Ws, family;
            tau_bounds = tau_bounds,
            bias_bounds = bias_bounds,
            self_damping_bounds = self_damping_bounds,
            growth_bounds = growth_bounds,
            immigration = imm,
            rng = rng
        )
    end
    return LogicalEcologicalNetworks.realize_signed_ensemble(
        srn;
        family = family,
        n_samples = n_samples,
        bounds = bounds,
        indeterminate_bounds = indeterminate_bounds,
        tau_bounds = tau_bounds,
        bias_bounds = bias_bounds,
        self_damping_bounds = self_damping_bounds,
        growth_bounds = growth_bounds,
        immigration = imm,
        rng = rng
    )
end

end # module LogicalEcologicalNetworksCausalLoopDiagramsExt
