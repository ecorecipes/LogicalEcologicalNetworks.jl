module LogicalEcologicalNetworksExpertElicitationExt

using ExpertElicitation: FittedElicitation, IDEAEstimate, QuantileJudgement,
    RescaledIDEAEstimate, idea_four_step_rescale
using LogicalEcologicalNetworks: LogicalValidationError, SignedRankedNetwork
using Statistics: median, quantile

function _extract_edge_interval(
        item,
        target_confidence::Float64
    )::Tuple{Float64, Float64, Float64}
    if item isa IDEAEstimate
        res = idea_four_step_rescale(item; target = target_confidence)
        return (Float64(res.low), Float64(res.best), Float64(res.high))
    elseif item isa RescaledIDEAEstimate
        return (Float64(item.low), Float64(item.best), Float64(item.high))
    elseif item isa FittedElicitation
        d = item.distribution
        alpha = 0.5 * (1.0 - target_confidence)
        lo = Float64(quantile(d, alpha))
        mid = Float64(median(d))
        hi = Float64(quantile(d, 1.0 - alpha))
        return (lo, mid, hi)
    elseif item isa QuantileJudgement
        ps = item.probs
        vs = item.values
        # Interpolate median at p = 0.5
        mid = if 0.5 <= ps[1]
            vs[1]
        elseif 0.5 >= ps[end]
            vs[end]
        else
            k = findlast(<=(0.5), ps)
            k = k === nothing ? 1 : min(k, length(ps) - 1)
            w = (0.5 - ps[k]) / (ps[k + 1] - ps[k])
            vs[k] + w * (vs[k + 1] - vs[k])
        end
        return (Float64(vs[1]), Float64(mid), Float64(vs[end]))
    elseif item isa Tuple{Real, Real, Real}
        lo, best, hi = Float64(item[1]), Float64(item[2]), Float64(item[3])
        lo <= best <= hi ||
            throw(
            LogicalValidationError(
                "elicited interval tuple must satisfy low <= best <= high, got $item"
            )
        )
        return (lo, best, hi)
    elseif item isa Tuple{Real, Real}
        lo, hi = Float64(item[1]), Float64(item[2])
        lo <= hi ||
            throw(LogicalValidationError("elicited interval tuple must satisfy low <= high, got $item"))
        return (lo, 0.5 * (lo + hi), hi)
    elseif item isa Real
        v = Float64(item)
        isfinite(v) || throw(LogicalValidationError("elicited scalar must be finite, got $item"))
        return (v, v, v)
    end
    throw(
        LogicalValidationError(
            "unsupported expert elicitation judgement type $(typeof(item)); expected " *
                "IDEAEstimate, RescaledIDEAEstimate, FittedElicitation, QuantileJudgement, " *
                "interval tuple, or Real scalar"
        )
    )
end

function _parse_edge(e)::Tuple{Symbol, Symbol}
    if e isa Pair{Symbol, Symbol}
        return (first(e), last(e))
    elseif e isa Tuple{Symbol, Symbol}
        return e
    end
    throw(
        LogicalValidationError(
            "edges must be (src, dst) tuples or src => dst pairs of Symbols; got $(repr(e))"
        )
    )
end

function _ranked_network_from_elicitation(
        edges::AbstractVector,
        judgements::AbstractVector;
        variables::Union{Nothing, AbstractVector{Symbol}} = nothing,
        max_rank::Integer = 3,
        scope::Symbol = :target,
        target_confidence::Real = 0.8,
        zero_tol::Real = 0.05,
        name::AbstractString = ""
    )::SignedRankedNetwork
    length(edges) == length(judgements) ||
        throw(
        LogicalValidationError(
            "edges length ($(length(edges))) must equal judgements length ($(length(judgements)))"
        )
    )
    mr = Int(max_rank)
    mr >= 1 || throw(LogicalValidationError("max_rank must be >= 1, got $max_rank"))
    tc = Float64(target_confidence)
    (0.0 < tc < 1.0) ||
        throw(LogicalValidationError("target_confidence must lie in (0, 1), got $target_confidence"))
    ztol = Float64(zero_tol)
    (isfinite(ztol) && ztol >= 0.0) ||
        throw(LogicalValidationError("zero_tol must be finite and non-negative, got $zero_tol"))

    parsed_edges = Tuple{Symbol, Symbol}[_parse_edge(e) for e in edges]
    vars = if variables !== nothing
        Symbol[v for v in variables]
    else
        vlist = Symbol[]
        seen = Set{Symbol}()
        for (s, d) in parsed_edges
            if !(s in seen)
                push!(seen, s)
                push!(vlist, s)
            end
            if !(d in seen)
                push!(seen, d)
                push!(vlist, d)
            end
        end
        vlist
    end
    n = length(vars)
    v_idx = Dict{Symbol, Int}(v => i for (i, v) in enumerate(vars))

    # Extract intervals and classify each edge as definite positive, definite negative,
    # confirmed zero, or indeterminate (straddling zero).
    signs = zeros(Int, n, n)
    indet = falses(n, n)
    ranks = Matrix{Union{Nothing, Int}}(nothing, n, n)
    mags = zeros(Float64, n, n)

    for k in eachindex(parsed_edges)
        s_sym, d_sym = parsed_edges[k]
        haskey(v_idx, s_sym) ||
            throw(LogicalValidationError("unknown source variable :$s_sym in edges"))
        haskey(v_idx, d_sym) ||
            throw(LogicalValidationError("unknown target variable :$d_sym in edges"))
        si, di = v_idx[s_sym], v_idx[d_sym]
        lo, best, hi = _extract_edge_interval(judgements[k], tc)
        if lo > ztol
            signs[si, di] = 1
            mags[si, di] = abs(best)
        elseif hi < -ztol
            signs[si, di] = -1
            mags[si, di] = abs(best)
        elseif abs(lo) <= ztol && abs(hi) <= ztol
            # Confirmed negligible / zero effect
            signs[si, di] = 0
            indet[si, di] = false
            ranks[si, di] = 0
        else
            # Credible interval straddles zero: preserve sign uncertainty as indeterminate
            signs[si, di] = 0
            indet[si, di] = true
            ranks[si, di] = nothing
        end
    end

    # Assign ordinal ranks 1..max_rank monotonically from |best| within `scope`
    if scope === :target
        for di in 1:n
            max_m = 0.0
            for si in 1:n
                signs[si, di] != 0 && mags[si, di] > max_m && (max_m = mags[si, di])
            end
            max_m == 0.0 && continue
            for si in 1:n
                s = signs[si, di]
                s == 0 && continue
                tier = clamp(ceil(Int, (mags[si, di] / max_m) * mr), 1, mr)
                ranks[si, di] = s * tier
            end
        end
    else
        max_m = 0.0
        for si in 1:n, di in 1:n
            signs[si, di] != 0 && mags[si, di] > max_m && (max_m = mags[si, di])
        end
        if max_m > 0.0
            for si in 1:n, di in 1:n
                s = signs[si, di]
                s == 0 && continue
                tier = clamp(ceil(Int, (mags[si, di] / max_m) * mr), 1, mr)
                ranks[si, di] = s * tier
            end
        end
    end

    return SignedRankedNetwork(
        vars, signs;
        semantics = :edge_rank,
        indeterminate = indet,
        ranks = ranks,
        scope = scope,
        max_rank = mr,
        name = name
    )
end

end # module LogicalEcologicalNetworksExpertElicitationExt
