# Core logical ecological network representations:
# - BooleanRule and BooleanNetwork (with ecological state_meaning and boundary_mode metadata)
# - MultilevelNetwork (Thomas 1991 ordered multivalued logic with numerical representatives)
# - SignedRankedNetwork (strictly distinguishing edge-sign, edge-rank, node-level, and
#   direction-field semantics, with indeterminate edges never silently coerced to zero)

"""
    VALID_STATE_MEANINGS

Allowed ecological interpretations for logical node states:
`(:functional_level, :occupancy, :abundance, :process)`.
"""
const VALID_STATE_MEANINGS = (:functional_level, :occupancy, :abundance, :process)

"""
    VALID_BOUNDARY_MODES

Allowed persistence/colonisation boundary conventions for [`BooleanNetwork`](@ref):
`(:open_immigration, :closed_survival)`.
"""
const VALID_BOUNDARY_MODES = (:open_immigration, :closed_survival)

"""
    VALID_SIGNED_SEMANTICS

Allowed symbol semantics for [`SignedRankedNetwork`](@ref), strictly separating
`:edge_sign`, `:edge_rank`, `:node_level`, and `:direction_field`.
"""
const VALID_SIGNED_SEMANTICS = (:edge_sign, :edge_rank, :node_level, :direction_field)

"""
    VALID_RANK_SCOPES

Allowed ordinal-rank comparison scopes for [`SignedRankedNetwork`](@ref):
`:target` (compare only incoming edges to the same target) or `:global`.
"""
const VALID_RANK_SCOPES = (:target, :global)

function _check_state_meaning(s::Symbol)::Symbol
    s in VALID_STATE_MEANINGS || throw(
        LogicalValidationError(
            "state_meaning must be one of $VALID_STATE_MEANINGS, got :$s"
        )
    )
    return s
end

function _check_boundary_mode(s::Symbol)::Symbol
    s in VALID_BOUNDARY_MODES || throw(
        LogicalValidationError(
            "boundary_mode must be one of $VALID_BOUNDARY_MODES, got :$s"
        )
    )
    return s
end

function _check_signed_semantics(s::Symbol)::Symbol
    s in VALID_SIGNED_SEMANTICS || throw(
        LogicalValidationError(
            "semantics must be one of $VALID_SIGNED_SEMANTICS, got :$s"
        )
    )
    return s
end

function _check_rank_scope(s::Symbol)::Symbol
    s in VALID_RANK_SCOPES || throw(
        LogicalValidationError("scope must be one of $VALID_RANK_SCOPES, got :$s")
    )
    return s
end

# ==============================================================================
# 1. BooleanRule and BooleanNetwork
# ==============================================================================

"""
    BooleanRule(target, regulators, table, expr = nothing)
    BooleanRule(target, expr::BooleanExpr; regulators = expr_variables(expr))

Local Boolean update function ``B_i : \\{0, 1\\}^{d_i} \\to \\{0, 1\\}`` for node `target`.

# Fields
- `target::Symbol`: regulated state variable name.
- `regulators::Vector{Symbol}`: ordered, duplicate-free list of regulator symbols (drawn
  from network state variables and/or exogenous inputs).
- `table::Vector{Bool}`: canonical truth table of length ``2^{d_i}`` indexed by
  `1 + sum(Int(b[r]) << (r - 1) for r in 1:d_i)` (`regulators[1]` is bit 0).
- `expr::Union{Nothing, BooleanExpr}`: optional symbolic AST preserved verbatim so
  syntax-invariant and syntax-sensitive ODE converters can be compared directly.
"""
struct BooleanRule
    target::Symbol
    regulators::Vector{Symbol}
    table::Vector{Bool}
    expr::Union{Nothing, BooleanExpr}

    function BooleanRule(
            target::Symbol,
            regulators::AbstractVector{Symbol},
            table::AbstractVector{Bool},
            expr::Union{Nothing, BooleanExpr} = nothing
        )
        regs = Symbol[r for r in regulators]
        allunique(regs) ||
            throw(
            LogicalValidationError(
                "BooleanRule for :$target has duplicate regulators: $regs"
            )
        )
        d = length(regs)
        d <= 20 ||
            throw(
            LogicalValidationError(
                "BooleanRule for :$target has $d regulators (maximum supported is 20)"
            )
        )
        expected_len = 1 << d
        length(table) == expected_len ||
            throw(
            LogicalValidationError(
                "BooleanRule for :$target has truth table length $(length(table)), " *
                    "expected 2^$d = $expected_len"
            )
        )
        tbl = Bool[Bool(v) for v in table]
        if expr !== nothing
            expr_tbl = truth_table(expr, regs)
            expr_tbl == tbl ||
                throw(
                LogicalValidationError(
                    "BooleanRule for :$target: supplied AST truth table does not match `table`"
                )
            )
        end
        return new(target, regs, tbl, expr)
    end
end

function BooleanRule(
        target::Symbol,
        expr::BooleanExpr;
        regulators::AbstractVector{Symbol} = expr_variables(expr)
    )
    regs = Symbol[r for r in regulators]
    tbl = truth_table(expr, regs)
    return BooleanRule(target, regs, tbl, expr)
end

function Base.:(==)(a::BooleanRule, b::BooleanRule)
    return a.target === b.target &&
        a.regulators == b.regulators &&
        a.table == b.table &&
        a.expr == b.expr
end

function Base.hash(r::BooleanRule, h::UInt)
    return hash(r.expr, hash(r.table, hash(r.regulators, hash(r.target, hash(:BooleanRule, h)))))
end

function Base.show(io::IO, r::BooleanRule)
    print(io, "BooleanRule(:", r.target, " = ")
    if r.expr !== nothing
        show(io, r.expr)
    else
        print(io, "<table over ", r.regulators, ">")
    end
    return print(io, ")")
end

"""
    survival_rule(var::Symbol, G::BooleanExpr) -> BooleanRule

Construct the closed-system ecological survival template (Eq. 45):

```math
b_i^+ = b_i \\land G_i(b),
```

under which an absent species (`b_i = false`) cannot spontaneously regenerate without
external immigration.
"""
function survival_rule(var::Symbol, G::BooleanExpr)::BooleanRule
    return BooleanRule(var, bvar(var) & G)
end

"""
    establishment_rule(var::Symbol, G::BooleanExpr, imm::Symbol) -> BooleanRule

Construct the open-system ecological establishment template (Eq. 46):

```math
b_i^+ = G_i(b) \\land (b_i \\lor I_i),
```

under which a suitable environment `G_i(b)` sustains an established population (`b_i`) or
enables colonisation when propagule/immigration input `imm` (`I_i`) is active.
"""
function establishment_rule(var::Symbol, G::BooleanExpr, imm::Symbol)::BooleanRule
    return BooleanRule(var, G & (bvar(var) | bvar(imm)))
end

"""
    BooleanNetwork(variables, inputs, rules;
                   state_meaning = :functional_level,
                   boundary_mode = :open_immigration,
                   name = "")
    BooleanNetwork(rules::AbstractVector{BooleanRule};
                   inputs = nothing,
                   state_meaning = :functional_level,
                   boundary_mode = :open_immigration,
                   name = "")

Fully specified ecological Boolean network ``B : \\{0, 1\\}^N \\times \\{0, 1\\}^M \\to \\{0, 1\\}^N``
with explicit separation of endogenous state variables, exogenous environmental/management
inputs, ecological state meaning, and boundary semantics.

# Fields
- `variables::Vector{Symbol}`: ordered endogenous state variable names (length `N`).
- `inputs::Vector{Symbol}`: ordered exogenous driver / management input names (length `M`),
  disjoint from `variables`.
- `rules::Vector{BooleanRule}`: update rules aligned 1-to-1 with `variables`.
- `state_meaning::Symbol`: ecological interpretation of node states, one of
  `:functional_level`, `:occupancy`, `:abundance`, or `:process`.
- `boundary_mode::Symbol`: `:open_immigration` or `:closed_survival`.
- `name::String`: optional human-readable model identifier.
"""
struct BooleanNetwork
    variables::Vector{Symbol}
    inputs::Vector{Symbol}
    rules::Vector{BooleanRule}
    state_meaning::Symbol
    boundary_mode::Symbol
    name::String

    function BooleanNetwork(
            variables::AbstractVector{Symbol},
            inputs::AbstractVector{Symbol},
            rules::AbstractVector{BooleanRule},
            state_meaning::Symbol,
            boundary_mode::Symbol,
            name::AbstractString
        )
        vars = Symbol[v for v in variables]
        inps = Symbol[u for u in inputs]
        rls = BooleanRule[r for r in rules]
        isempty(vars) &&
            throw(LogicalValidationError("BooleanNetwork requires at least one state variable"))
        allunique(vars) ||
            throw(LogicalValidationError("BooleanNetwork variables must be unique: $vars"))
        allunique(inps) ||
            throw(LogicalValidationError("BooleanNetwork inputs must be unique: $inps"))
        overlap = intersect(vars, inps)
        isempty(overlap) ||
            throw(
            LogicalValidationError(
                "BooleanNetwork variables and inputs must be disjoint; overlap: $overlap"
            )
        )
        length(rls) == length(vars) ||
            throw(
            LogicalValidationError(
                "BooleanNetwork has $(length(rls)) rules for $(length(vars)) variables"
            )
        )
        known = Set{Symbol}(vars)
        union!(known, inps)
        for (i, r) in enumerate(rls)
            r.target === vars[i] ||
                throw(
                LogicalValidationError(
                    "rule $i targets :$(r.target), expected :$(vars[i])"
                )
            )
            for reg in r.regulators
                reg in known ||
                    throw(
                    LogicalValidationError(
                        "rule :$(r.target) references unknown regulator :$reg " *
                            "(not in variables or inputs)"
                    )
                )
            end
        end
        _check_state_meaning(state_meaning)
        _check_boundary_mode(boundary_mode)
        return new(vars, inps, rls, state_meaning, boundary_mode, String(name))
    end
end

function BooleanNetwork(
        variables::AbstractVector{Symbol},
        inputs::AbstractVector{Symbol},
        rules::AbstractVector{BooleanRule};
        state_meaning::Symbol = :functional_level,
        boundary_mode::Symbol = :open_immigration,
        name::AbstractString = ""
    )
    return BooleanNetwork(variables, inputs, rules, state_meaning, boundary_mode, name)
end

function BooleanNetwork(
        rules::AbstractVector{BooleanRule};
        inputs::Union{Nothing, AbstractVector{Symbol}} = nothing,
        state_meaning::Symbol = :functional_level,
        boundary_mode::Symbol = :open_immigration,
        name::AbstractString = ""
    )
    vars = Symbol[r.target for r in rules]
    var_set = Set(vars)
    inps = if inputs !== nothing
        Symbol[u for u in inputs]
    else
        inferred = Symbol[]
        seen = Set{Symbol}()
        for r in rules, reg in r.regulators
            if !(reg in var_set) && !(reg in seen)
                push!(seen, reg)
                push!(inferred, reg)
            end
        end
        inferred
    end
    return BooleanNetwork(vars, inps, rules, state_meaning, boundary_mode, name)
end

function Base.:(==)(a::BooleanNetwork, b::BooleanNetwork)
    return a.variables == b.variables &&
        a.inputs == b.inputs &&
        a.rules == b.rules &&
        a.state_meaning === b.state_meaning &&
        a.boundary_mode === b.boundary_mode &&
        a.name == b.name
end

function Base.hash(bn::BooleanNetwork, h::UInt)
    h = hash(bn.variables, hash(:BooleanNetwork, h))
    h = hash(bn.inputs, h)
    h = hash(bn.rules, h)
    h = hash(bn.state_meaning, h)
    h = hash(bn.boundary_mode, h)
    return hash(bn.name, h)
end

function Base.show(io::IO, bn::BooleanNetwork)
    label = isempty(bn.name) ? "" : repr(bn.name) * ", "
    return print(
        io, "BooleanNetwork(", label, length(bn.variables), " variables, ",
        length(bn.inputs), " inputs, state_meaning=:", bn.state_meaning,
        ", boundary_mode=:", bn.boundary_mode, ")"
    )
end

function Base.show(io::IO, ::MIME"text/plain", bn::BooleanNetwork)
    header = isempty(bn.name) ? "BooleanNetwork" : "BooleanNetwork — $(bn.name)"
    println(
        io, header, " (", length(bn.variables), " variables, ",
        length(bn.inputs), " inputs)"
    )
    println(
        io, "  state_meaning: :", bn.state_meaning,
        " | boundary_mode: :", bn.boundary_mode
    )
    isempty(bn.inputs) || println(io, "  inputs: ", join(bn.inputs, ", "))
    for r in bn.rules
        print(io, "  ", r.target, "+ = ")
        if r.expr !== nothing
            show(io, r.expr)
        else
            print(io, "<table(", join(r.regulators, ", "), ")>")
        end
        println(io)
    end
    return nothing
end

# State & input resolution helpers
# --------------------------------

function _resolve_bool_state(bn::BooleanNetwork, state)::Vector{Bool}
    n = length(bn.variables)
    if state isa AbstractVector{Bool}
        length(state) == n ||
            throw(
            LogicalValidationError(
                "state length ($(length(state))) must equal nvars ($n)"
            )
        )
        return Bool[v for v in state]
    elseif state isa AbstractVector{<:Integer}
        length(state) == n ||
            throw(
            LogicalValidationError(
                "state length ($(length(state))) must equal nvars ($n)"
            )
        )
        out = Vector{Bool}(undef, n)
        for i in 1:n
            v = state[i]
            (v == 0 || v == 1) ||
                throw(LogicalValidationError("Boolean state entry $i must be 0 or 1, got $v"))
            out[i] = v == 1
        end
        return out
    elseif state isa NamedTuple || state isa AbstractDict
        out = Vector{Bool}(undef, n)
        for (i, v) in enumerate(bn.variables)
            val = _lookup_bool(state, v)
            out[i] = val
        end
        return out
    end
    throw(
        LogicalValidationError(
            "Boolean state must be an AbstractVector{Bool/Integer}, NamedTuple, or AbstractDict; " *
                "got $(typeof(state))"
        )
    )
end

function _resolve_bool_inputs(bn::BooleanNetwork, inputs)::Vector{Bool}
    m = length(bn.inputs)
    if inputs === nothing
        return falses(m) |> collect
    elseif inputs isa AbstractVector{Bool}
        length(inputs) == m ||
            throw(
            LogicalValidationError(
                "inputs vector length ($(length(inputs))) must equal number of network inputs ($m)"
            )
        )
        return Bool[v for v in inputs]
    elseif inputs isa AbstractVector{<:Integer}
        length(inputs) == m ||
            throw(
            LogicalValidationError(
                "inputs vector length ($(length(inputs))) must equal number of network inputs ($m)"
            )
        )
        out = Vector{Bool}(undef, m)
        for i in 1:m
            v = inputs[i]
            (v == 0 || v == 1) ||
                throw(LogicalValidationError("Boolean input entry $i must be 0 or 1, got $v"))
            out[i] = v == 1
        end
        return out
    elseif inputs isa NamedTuple
        known = Set(bn.inputs)
        for k in keys(inputs)
            k in known ||
                throw(
                LogicalValidationError(
                    "unknown exogenous input :$k (expected subset of $(bn.inputs))"
                )
            )
        end
        return Bool[hasproperty(inputs, u) ? Bool(getproperty(inputs, u)) : false for u in bn.inputs]
    elseif inputs isa AbstractDict
        known = Set(bn.inputs)
        for k in keys(inputs)
            sym = Symbol(k)
            sym in known ||
                throw(
                LogicalValidationError(
                    "unknown exogenous input :$sym (expected subset of $(bn.inputs))"
                )
            )
        end
        out = Vector{Bool}(undef, m)
        for (i, u) in enumerate(bn.inputs)
            if haskey(inputs, u)
                out[i] = Bool(inputs[u])
            elseif haskey(inputs, String(u))
                out[i] = Bool(inputs[String(u)])
            else
                out[i] = false
            end
        end
        return out
    end
    throw(
        LogicalValidationError(
            "Boolean inputs must be nothing, an AbstractVector{Bool/Integer}, NamedTuple, " *
                "or AbstractDict; got $(typeof(inputs))"
        )
    )
end

function _build_regulator_indices(bn::BooleanNetwork)::Vector{Vector{Int}}
    # Positive index k in 1:N denotes state variable k; negative index -j denotes input j.
    lookup = Dict{Symbol, Int}()
    for (i, v) in enumerate(bn.variables)
        lookup[v] = i
    end
    for (j, u) in enumerate(bn.inputs)
        lookup[u] = -j
    end
    out = Vector{Vector{Int}}(undef, length(bn.rules))
    for (i, r) in enumerate(bn.rules)
        idxs = Vector{Int}(undef, length(r.regulators))
        for (k, reg) in enumerate(r.regulators)
            idxs[k] = lookup[reg]
        end
        out[i] = idxs
    end
    return out
end

@inline function _eval_rule_table(
        rule::BooleanRule,
        reg_idxs::Vector{Int},
        state::AbstractVector{Bool},
        inp::AbstractVector{Bool}
    )::Bool
    mask = 0
    @inbounds for k in eachindex(reg_idxs)
        idx = reg_idxs[k]
        bit = idx > 0 ? state[idx] : inp[-idx]
        bit && (mask |= (1 << (k - 1)))
    end
    return @inbounds rule.table[mask + 1]
end

"""
    evaluate_boolean(bn::BooleanNetwork, state; inputs = nothing) -> Vector{Bool}

Evaluate every local Boolean update rule ``B_i(b, u)`` of `bn` at Boolean `state` and
exogenous `inputs` (defaulting unspecified exogenous inputs to `false`).
"""
function evaluate_boolean(bn::BooleanNetwork, state; inputs = nothing)::Vector{Bool}
    b = _resolve_bool_state(bn, state)
    u = _resolve_bool_inputs(bn, inputs)
    reg_idxs = _build_regulator_indices(bn)
    n = length(bn.variables)
    out = Vector{Bool}(undef, n)
    @inbounds for i in 1:n
        out[i] = _eval_rule_table(bn.rules[i], reg_idxs[i], b, u)
    end
    return out
end

"""
    is_unate(rule::BooleanRule, reg::Symbol) -> Symbol

Classify the monotonicity (unateness) of `rule` with respect to regulator `reg` across all
``2^{d - 1}`` background configurations of the remaining regulators:

- `:positive`: toggling `reg` from `false` to `true` increases the output in at least one
  context and never decreases it.
- `:negative`: toggling `reg` from `false` to `true` decreases the output in at least one
  context and never increases it.
- `:none`: `rule` does not depend on `reg` (absent or dummy regulator).
- `:indeterminate`: non-unate (context-dependent sign, such as XOR), where toggling `reg`
  increases the output in some contexts and decreases it in others.
"""
function is_unate(rule::BooleanRule, reg::Symbol)::Symbol
    pos = findfirst(==(reg), rule.regulators)
    pos === nothing && return :none
    bit = 1 << (pos - 1)
    nrows = length(rule.table)
    inc = false
    dec = false
    @inbounds for mask in 0:(nrows - 1)
        (mask & bit) == 0 || continue
        v0 = rule.table[mask + 1]
        v1 = rule.table[(mask | bit) + 1]
        if v1 && !v0
            inc = true
        elseif v0 && !v1
            dec = true
        end
        (inc && dec) && return :indeterminate
    end
    inc && return :positive
    dec && return :negative
    return :none
end

"""
    influence_signs(bn::BooleanNetwork; include_inputs = false) -> Matrix{Symbol}

Extract the Boolean influence-sign matrix of `bn` in **`[src, dst]`** orientation (matching
`CausalLoopDiagrams.polarity_matrix`): entry `[i, j]` is `is_unate(bn.rules[j], src_i)`,
returning one of `:positive`, `:negative`, `:none`, or `:indeterminate`.

When `include_inputs = false` (default), returns an `N × N` matrix over `bn.variables`.
When `include_inputs = true`, returns an `(N + M) × N` matrix whose rows are
`vcat(bn.variables, bn.inputs)` and whose columns are `bn.variables`.
"""
function influence_signs(
        bn::BooleanNetwork;
        include_inputs::Bool = false
    )::Matrix{Symbol}
    n = length(bn.variables)
    srcs = include_inputs ? vcat(bn.variables, bn.inputs) : bn.variables
    ns = length(srcs)
    M = Matrix{Symbol}(undef, ns, n)
    for j in 1:n
        rule = bn.rules[j]
        for i in 1:ns
            M[i, j] = is_unate(rule, srcs[i])
        end
    end
    return M
end

# ==============================================================================
# 2. MultilevelNetwork (Thomas 1991)
# ==============================================================================

"""
    MultilevelNetwork(variables, max_levels, regulators, tables;
                      representatives = nothing,
                      state_meaning = :functional_level,
                      name = "")

Thomas (1991) multivalued logical network where each node `i` takes ordered discrete levels
``q_i \\in \\{0, 1, \\ldots, m_i\\}`` paired with strictly increasing numerical
representatives ``\\xi_{i, 0} < \\xi_{i, 1} < \\cdots < \\xi_{i, m_i}`` (Eq. 3 and Eq. 58).

# Fields
- `variables::Vector{Symbol}`: ordered variable names (`N`).
- `max_levels::Vector{Int}`: positive integer ceiling ``m_i \\ge 1`` per variable.
- `representatives::Vector{Vector{Float64}}`: strictly increasing representatives
  ``\\xi_{i, 0} < \\cdots < \\xi_{i, m_i}`` (length `m_i + 1` for each `i`). Defaults to
  uniformly spaced points on `[0.0, 1.0]`.
- `regulators::Vector{Vector{Symbol}}`: local regulator symbols for each node `i`.
- `tables::Vector{Array{Int}}`: local target-level tables; for node `i` with regulators
  `r_1, ..., r_d`, `tables[i]` has size `(m_{r_1} + 1, ..., m_{r_d} + 1)` (or length-1
  vector when `d == 0`) with entries in `0:m_i`.
- `state_meaning::Symbol`: one of `:functional_level`, `:occupancy`, `:abundance`, `:process`.
- `name::String`: optional model identifier.
"""
struct MultilevelNetwork
    variables::Vector{Symbol}
    max_levels::Vector{Int}
    representatives::Vector{Vector{Float64}}
    regulators::Vector{Vector{Symbol}}
    tables::Vector{Array{Int}}
    state_meaning::Symbol
    name::String

    function MultilevelNetwork(
            variables::AbstractVector{Symbol},
            max_levels::AbstractVector{<:Integer},
            representatives::AbstractVector{<:AbstractVector{<:Real}},
            regulators::AbstractVector{<:AbstractVector{Symbol}},
            tables::AbstractVector{<:AbstractArray{<:Integer}},
            state_meaning::Symbol,
            name::AbstractString
        )
        vars = Symbol[v for v in variables]
        n = length(vars)
        n >= 1 || throw(LogicalValidationError("MultilevelNetwork requires at least one variable"))
        allunique(vars) ||
            throw(LogicalValidationError("MultilevelNetwork variables must be unique: $vars"))
        length(max_levels) == n ||
            throw(LogicalValidationError("max_levels length must match number of variables"))
        length(representatives) == n ||
            throw(LogicalValidationError("representatives length must match number of variables"))
        length(regulators) == n ||
            throw(LogicalValidationError("regulators length must match number of variables"))
        length(tables) == n ||
            throw(LogicalValidationError("tables length must match number of variables"))
        _check_state_meaning(state_meaning)

        ml = Int[Int(m) for m in max_levels]
        reps = Vector{Vector{Float64}}(undef, n)
        for i in 1:n
            ml[i] >= 1 ||
                throw(LogicalValidationError("max_levels[$i] must be >= 1, got $(ml[i])"))
            rvec = Float64[Float64(x) for x in representatives[i]]
            length(rvec) == ml[i] + 1 ||
                throw(
                LogicalValidationError(
                    "representatives[$i] length ($(length(rvec))) must equal max_levels[$i] + 1 ($(ml[i] + 1))"
                )
            )
            all(isfinite, rvec) ||
                throw(LogicalValidationError("representatives[$i] must be finite"))
            for k in 2:length(rvec)
                rvec[k] > rvec[k - 1] ||
                    throw(
                    LogicalValidationError(
                        "representatives[$i] must be strictly increasing, got $rvec"
                    )
                )
            end
            reps[i] = rvec
        end

        var_idx = Dict{Symbol, Int}(v => i for (i, v) in enumerate(vars))
        regs_out = Vector{Vector{Symbol}}(undef, n)
        tbls_out = Vector{Array{Int}}(undef, n)
        for i in 1:n
            rv = Symbol[r for r in regulators[i]]
            allunique(rv) ||
                throw(
                LogicalValidationError(
                    "regulators for :$(vars[i]) contain duplicates: $rv"
                )
            )
            for r in rv
                haskey(var_idx, r) ||
                    throw(
                    LogicalValidationError(
                        "unknown regulator :$r in multilevel rule for :$(vars[i])"
                    )
                )
            end
            regs_out[i] = rv
            t_arr = Array{Int}(tables[i])
            if isempty(rv)
                length(t_arr) == 1 ||
                    throw(
                    LogicalValidationError(
                        "constant multilevel rule for :$(vars[i]) must have 1 entry"
                    )
                )
            else
                expected_shape = Tuple(ml[var_idx[r]] + 1 for r in rv)
                size(t_arr) == expected_shape ||
                    throw(
                    LogicalValidationError(
                        "table size $(size(t_arr)) for :$(vars[i]) does not match expected " *
                            "shape $expected_shape"
                    )
                )
            end
            for val in t_arr
                (0 <= val <= ml[i]) ||
                    throw(
                    LogicalValidationError(
                        "target level $val for :$(vars[i]) outside 0:$(ml[i])"
                    )
                )
            end
            tbls_out[i] = t_arr
        end
        return new(vars, ml, reps, regs_out, tbls_out, state_meaning, String(name))
    end
end

function MultilevelNetwork(
        variables::AbstractVector{Symbol},
        max_levels::AbstractVector{<:Integer},
        regulators::AbstractVector{<:AbstractVector{Symbol}},
        tables::AbstractVector{<:AbstractArray{<:Integer}};
        representatives::Union{Nothing, AbstractVector{<:AbstractVector{<:Real}}} = nothing,
        state_meaning::Symbol = :functional_level,
        name::AbstractString = ""
    )
    reps = if representatives === nothing
        [collect(range(0.0, 1.0; length = Int(m) + 1)) for m in max_levels]
    else
        representatives
    end
    return MultilevelNetwork(
        variables, max_levels, reps, regulators, tables, state_meaning, name
    )
end

function Base.show(io::IO, mn::MultilevelNetwork)
    label = isempty(mn.name) ? "" : repr(mn.name) * ", "
    return print(
        io, "MultilevelNetwork(", label, length(mn.variables), " variables, max_levels=",
        mn.max_levels, ", state_meaning=:", mn.state_meaning, ")"
    )
end

"""
    evaluate_multilevel(mn::MultilevelNetwork, state::AbstractVector{<:Integer}) -> Vector{Int}

Evaluate every local multilevel target function ``F_i(q) \\in \\{0, \\ldots, m_i\\}`` at
discrete level vector `state`.
"""
function evaluate_multilevel(
        mn::MultilevelNetwork,
        state::AbstractVector{<:Integer}
    )::Vector{Int}
    n = length(mn.variables)
    length(state) == n ||
        throw(LogicalValidationError("state length ($(length(state))) must equal $n"))
    for i in 1:n
        (0 <= state[i] <= mn.max_levels[i]) ||
            throw(
            LogicalValidationError(
                "state[$i] = $(state[i]) outside 0:$(mn.max_levels[i])"
            )
        )
    end
    var_idx = Dict{Symbol, Int}(v => i for (i, v) in enumerate(mn.variables))
    out = Vector{Int}(undef, n)
    for i in 1:n
        rv = mn.regulators[i]
        if isempty(rv)
            out[i] = mn.tables[i][1]
        else
            coords = ntuple(k -> Int(state[var_idx[rv[k]]]) + 1, length(rv))
            out[i] = mn.tables[i][coords...]
        end
    end
    return out
end

# ==============================================================================
# 3. SignedRankedNetwork
# ==============================================================================

"""
    SignedRankedNetwork(variables, signs;
                        semantics = :edge_sign,
                        indeterminate = falses(length(variables), length(variables)),
                        ranks = nothing,
                        scope = :target,
                        max_rank = nothing,
                        name = "")

Signed and optionally ordinally ranked ecological interaction network that explicitly
distinguishes the four symbol semantics identified in Section 16 of the ecosystem review:

- `:edge_sign`: `-1, 0, +1` label direct edge signs ``\\mathrm{sgn}(\\partial f_i / \\partial x_j)``.
- `:edge_rank`: signed integers (e.g. `-3..+3`) label ordinal edge-strength rankings
  satisfying ``0 < a_e < a_f`` whenever ``0 < |r_e| < |r_f|`` (Eq. 57), not cardinal weights.
- `:node_level`: ordered discrete node states (use [`MultilevelNetwork`](@ref) for full
  target tables).
- `:direction_field`: signs constrain instantaneous derivative signs ``\\mathrm{sgn}(\\dot x_i)``.

# Orientation convention
`signs`, `indeterminate`, and `ranks` all use **`[src, dst]`** indexing matching
`CausalLoopDiagrams.polarity_matrix` and `CausalLoopDiagrams.rank_matrix`: entry `[i, j]`
represents the directed link from `variables[i]` (source) to `variables[j]` (target).
Transpose to obtain Jacobian / community-matrix `[target, source]` orientation.

Confirmed zeros (`signs[i, j] == 0 && !indeterminate[i, j]`) remain strictly distinct from
unknown / indeterminate links (`indeterminate[i, j] == true`), which are never silently
zeroed.
"""
struct SignedRankedNetwork
    variables::Vector{Symbol}
    semantics::Symbol
    signs::Matrix{Int}
    indeterminate::BitMatrix
    ranks::Union{Nothing, Matrix{Union{Nothing, Int}}}
    scope::Symbol
    max_rank::Int
    name::String

    function SignedRankedNetwork(
            variables::AbstractVector{Symbol},
            semantics::Symbol,
            signs::AbstractMatrix{<:Integer},
            indeterminate::AbstractMatrix{Bool},
            ranks::Union{Nothing, AbstractMatrix},
            scope::Symbol,
            max_rank::Union{Nothing, Integer},
            name::AbstractString
        )
        vars = Symbol[v for v in variables]
        n = length(vars)
        n >= 1 ||
            throw(LogicalValidationError("SignedRankedNetwork requires at least one variable"))
        allunique(vars) ||
            throw(LogicalValidationError("SignedRankedNetwork variables must be unique: $vars"))
        _check_signed_semantics(semantics)
        _check_rank_scope(scope)
        size(signs) == (n, n) ||
            throw(
            LogicalValidationError(
                "signs matrix size $(size(signs)) must equal ($n, $n)"
            )
        )
        size(indeterminate) == (n, n) ||
            throw(
            LogicalValidationError(
                "indeterminate matrix size $(size(indeterminate)) must equal ($n, $n)"
            )
        )

        S = Matrix{Int}(undef, n, n)
        ind = BitMatrix(undef, n, n)
        for i in 1:n, j in 1:n
            s = Int(signs[i, j])
            s in (-1, 0, 1) ||
                throw(
                LogicalValidationError(
                    "signs[$i, $j] must be in (-1, 0, 1), got $s"
                )
            )
            is_ind = Bool(indeterminate[i, j])
            if is_ind && s != 0
                throw(
                    LogicalValidationError(
                        "entry ($i, $j) cannot simultaneously be indeterminate and carry definite sign $s"
                    )
                )
            end
            S[i, j] = s
            ind[i, j] = is_ind
        end

        R_out = nothing
        obs_max = 0
        if ranks !== nothing
            size(ranks) == (n, n) ||
                throw(
                LogicalValidationError(
                    "ranks matrix size $(size(ranks)) must equal ($n, $n)"
                )
            )
            R = Matrix{Union{Nothing, Int}}(nothing, n, n)
            for i in 1:n, j in 1:n
                raw = ranks[i, j]
                if raw === nothing
                    R[i, j] = nothing
                elseif raw isa Integer
                    r = Int(raw)
                    ind[i, j] && throw(
                        LogicalValidationError(
                            "indeterminate link ($i, $j) cannot carry definite rank $r"
                        )
                    )
                    sign(r) == S[i, j] ||
                        throw(
                        LogicalValidationError(
                            "ranks[$i, $j] = $r contradicts signs[$i, $j] = $(S[i, j])"
                        )
                    )
                    R[i, j] = r
                    abs(r) > obs_max && (obs_max = abs(r))
                else
                    throw(
                        LogicalValidationError(
                            "ranks[$i, $j] must be Integer or nothing, got $(typeof(raw))"
                        )
                    )
                end
            end
            R_out = R
        end

        mr = max_rank === nothing ? max(3, obs_max) : Int(max_rank)
        mr >= 1 || throw(LogicalValidationError("max_rank must be >= 1, got $mr"))
        obs_max <= mr ||
            throw(
            LogicalValidationError(
                "observed maximum |rank| ($obs_max) exceeds max_rank ($mr)"
            )
        )
        return new(vars, semantics, S, ind, R_out, scope, mr, String(name))
    end
end

function SignedRankedNetwork(
        variables::AbstractVector{Symbol},
        signs::AbstractMatrix{<:Integer};
        semantics::Symbol = :edge_sign,
        indeterminate::AbstractMatrix{Bool} = falses(length(variables), length(variables)),
        ranks::Union{Nothing, AbstractMatrix} = nothing,
        scope::Symbol = :target,
        max_rank::Union{Nothing, Integer} = nothing,
        name::AbstractString = ""
    )
    return SignedRankedNetwork(
        variables, semantics, signs, indeterminate, ranks, scope, max_rank, name
    )
end

function Base.:(==)(a::SignedRankedNetwork, b::SignedRankedNetwork)
    return a.variables == b.variables &&
        a.semantics === b.semantics &&
        a.signs == b.signs &&
        a.indeterminate == b.indeterminate &&
        a.ranks == b.ranks &&
        a.scope === b.scope &&
        a.max_rank == b.max_rank &&
        a.name == b.name
end

function Base.show(io::IO, srn::SignedRankedNetwork)
    label = isempty(srn.name) ? "" : repr(srn.name) * ", "
    n_ind = count(srn.indeterminate)
    return print(
        io, "SignedRankedNetwork(", label, length(srn.variables), " variables, semantics=:",
        srn.semantics, ", ranked=", srn.ranks !== nothing,
        ", indeterminate=", n_ind, ", scope=:", srn.scope, ")"
    )
end
