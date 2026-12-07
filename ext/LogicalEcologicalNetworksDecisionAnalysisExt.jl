module LogicalEcologicalNetworksDecisionAnalysisExt

using DecisionAnalysis: ConceptionSet, PayoffTable
using LogicalEcologicalNetworks: AbstractRealization, LogicalValidationError

function _named_realizations(reals)::Tuple{Vector{Symbol}, Vector{AbstractRealization}}
    if reals isa NamedTuple
        ks = Symbol[k for k in keys(reals)]
        vs = AbstractRealization[v for v in values(reals)]
        return ks, vs
    elseif reals isa AbstractDict
        ks = Symbol[Symbol(k) for k in keys(reals)]
        vs = AbstractRealization[v for v in values(reals)]
        return ks, vs
    elseif reals isa AbstractVector{<:Pair}
        ks = Symbol[Symbol(first(p)) for p in reals]
        vs = AbstractRealization[last(p) for p in reals]
        return ks, vs
    end
    throw(
        LogicalValidationError(
            "realizations_by_name must be a NamedTuple, AbstractDict, or Vector{Pair}; " *
                "got $(typeof(reals))"
        )
    )
end

function _realization_conception_set(
        realizations_by_name,
        actions::AbstractVector{Symbol},
        states::AbstractVector{Symbol},
        eval_fn;
        layers = nothing,
        metadata = nothing
    )::ConceptionSet{Float64}
    names, reals = _named_realizations(realizations_by_name)
    isempty(names) &&
        throw(LogicalValidationError("realizations_by_name must be non-empty"))
    na = length(actions)
    ns = length(states)
    na >= 1 && ns >= 1 ||
        throw(LogicalValidationError("actions and states must be non-empty"))

    act_vec = Symbol[a for a in actions]
    st_vec = Symbol[s for s in states]
    tables = Vector{PayoffTable{Float64}}(undef, length(reals))
    for (k, real) in enumerate(reals)
        Q = Matrix{Float64}(undef, na, ns)
        for i in 1:na, j in 1:ns
            v = Float64(eval_fn(real, act_vec[i], st_vec[j]))
            isfinite(v) ||
                throw(
                LogicalValidationError(
                    "eval_fn returned non-finite payoff $v for conception :$(names[k]), " *
                        "action :$(act_vec[i]), state :$(st_vec[j])"
                )
            )
            Q[i, j] = v
        end
        tables[k] = PayoffTable(act_vec, st_vec, Q)
    end
    lay = layers === nothing ? fill(:representational, length(names)) : layers
    return ConceptionSet(names, tables; layers = lay, metadata = metadata)
end

end # module LogicalEcologicalNetworksDecisionAnalysisExt
