# Discrete Boolean dynamics: synchronous and unitary asynchronous transitions (Eq. 5),
# full state-transition graphs, exact Tarjan SCC attractors, trap spaces, and stable motifs.

"""
    sync_step(bn::BooleanNetwork, state; inputs = nothing) -> Vector{Bool}

Perform one synchronous Boolean update ``b \\mapsto B(b, u)``, updating all state
variables simultaneously.
"""
function sync_step(bn::BooleanNetwork, state; inputs = nothing)::Vector{Bool}
    return evaluate_boolean(bn, state; inputs = inputs)
end

"""
    async_successors(bn::BooleanNetwork, state; inputs = nothing) -> Vector{Vector{Bool}}

Return all unitary asynchronous successors of `state` under Thomas's update scheme (Eq. 5):
one successor per coordinate `i` with ``B_i(b, u) \\ne b_i``, flipping coordinate `i` alone.
Returns an empty vector when `state` is a Boolean fixed point.
"""
function async_successors(
        bn::BooleanNetwork,
        state;
        inputs = nothing
    )::Vector{Vector{Bool}}
    b = _resolve_bool_state(bn, state)
    nxt = evaluate_boolean(bn, b; inputs = inputs)
    succs = Vector{Bool}[]
    for i in eachindex(b)
        if nxt[i] != b[i]
            s = copy(b)
            s[i] = nxt[i]
            push!(succs, s)
        end
    end
    return succs
end

function _mask_to_boolvec(mask::Int, n::Int)::Vector{Bool}
    v = Vector{Bool}(undef, n)
    @inbounds for i in 1:n
        v[i] = ((mask >> (i - 1)) & 1) == 1
    end
    return v
end

function _boolvec_to_mask(b::AbstractVector{Bool})::Int
    mask = 0
    @inbounds for i in eachindex(b)
        b[i] && (mask |= (1 << (i - 1)))
    end
    return mask
end

"""
    StateTransitionGraph

Explicit state-transition graph (STG) of a [`BooleanNetwork`](@ref) under synchronous
(`:sync`) or unitary asynchronous (`:async`) updating, returned by
[`state_transition_graph`](@ref).

# Fields
- `variables::Vector{Symbol}`: ordered network variables.
- `mode::Symbol`: `:async` or `:sync`.
- `states::Vector{Vector{Bool}}`: all ``2^N`` Boolean states indexed by `1 + mask`.
- `edges::Vector{Tuple{Int, Int}}`: directed transitions `(from_idx, to_idx)`.
- `adjacency::Vector{Vector{Int}}`: outgoing neighbour indices per state.
"""
struct StateTransitionGraph
    variables::Vector{Symbol}
    mode::Symbol
    states::Vector{Vector{Bool}}
    edges::Vector{Tuple{Int, Int}}
    adjacency::Vector{Vector{Int}}
end

function Base.show(io::IO, stg::StateTransitionGraph)
    return print(
        io, "StateTransitionGraph(mode=:", stg.mode, ", ", length(stg.states),
        " states, ", length(stg.edges), " edges)"
    )
end

"""
    state_transition_graph(bn::BooleanNetwork;
                           mode = :async,
                           inputs = nothing,
                           max_vars = 16) -> StateTransitionGraph

Construct the full state-transition graph over all ``2^N`` Boolean states of `bn` under
`mode = :async` (unitary Thomas Eq. 5, default) or `mode = :sync`.
"""
function state_transition_graph(
        bn::BooleanNetwork;
        mode::Symbol = :async,
        inputs = nothing,
        max_vars::Integer = 16
    )::StateTransitionGraph
    mode in (:async, :sync) ||
        throw(LogicalValidationError("mode must be :async or :sync, got :$mode"))
    n = length(bn.variables)
    n <= max_vars ||
        throw(
        LogicalValidationError(
            "state_transition_graph has $n variables (exceeds max_vars=$max_vars)"
        )
    )
    u = _resolve_bool_inputs(bn, inputs)
    reg_idxs = _build_regulator_indices(bn)
    nstates = 1 << n
    states = Vector{Vector{Bool}}(undef, nstates)
    adj = [Int[] for _ in 1:nstates]
    edges = Tuple{Int, Int}[]
    buf = Vector{Bool}(undef, n)

    for mask in 0:(nstates - 1)
        s = _mask_to_boolvec(mask, n)
        states[mask + 1] = s
        @inbounds for i in 1:n
            buf[i] = _eval_rule_table(bn.rules[i], reg_idxs[i], s, u)
        end
        if mode === :sync
            tgt = _boolvec_to_mask(buf) + 1
            push!(adj[mask + 1], tgt)
            push!(edges, (mask + 1, tgt))
        else
            moved = false
            for i in 1:n
                if buf[i] != s[i]
                    tgt = xor(mask, 1 << (i - 1)) + 1
                    push!(adj[mask + 1], tgt)
                    push!(edges, (mask + 1, tgt))
                    moved = true
                end
            end
            if !moved
                push!(adj[mask + 1], mask + 1)
                push!(edges, (mask + 1, mask + 1))
            end
        end
    end
    return StateTransitionGraph(copy(bn.variables), mode, states, edges, adj)
end

"""
    fixed_points(bn::BooleanNetwork; inputs = nothing, max_vars = 18) -> Vector{Vector{Bool}}

Enumerate all Boolean fixed points ``b \\in \\{0, 1\\}^N`` satisfying ``B(b, u) = b``.
Fixed points are invariant across synchronous, asynchronous, and most-permissive update
semantics.
"""
function fixed_points(
        bn::BooleanNetwork;
        inputs = nothing,
        max_vars::Integer = 18
    )::Vector{Vector{Bool}}
    n = length(bn.variables)
    n <= max_vars ||
        throw(
        LogicalValidationError(
            "fixed_points exact enumeration has $n variables (exceeds max_vars=$max_vars)"
        )
    )
    u = _resolve_bool_inputs(bn, inputs)
    reg_idxs = _build_regulator_indices(bn)
    nstates = 1 << n
    fps = Vector{Bool}[]
    s = Vector{Bool}(undef, n)
    for mask in 0:(nstates - 1)
        @inbounds for i in 1:n
            s[i] = ((mask >> (i - 1)) & 1) == 1
        end
        is_fp = true
        @inbounds for i in 1:n
            if _eval_rule_table(bn.rules[i], reg_idxs[i], s, u) != s[i]
                is_fp = false
                break
            end
        end
        is_fp && push!(fps, copy(s))
    end
    return fps
end

# Iterative Tarjan's SCC algorithm (zero closures, zero Core.Box, stack-safe on large graphs).
function _tarjan_scc(adj::Vector{Vector{Int}})::Vector{Vector{Int}}
    nv = length(adj)
    index_of = zeros(Int, nv)
    lowlink = zeros(Int, nv)
    on_stack = falses(nv)
    tarjan_stack = Int[]
    call_v = Int[]
    call_edge = Int[]
    sccs = Vector{Int}[]
    cur_index = 0

    for start in 1:nv
        index_of[start] == 0 || continue
        push!(call_v, start)
        push!(call_edge, 1)
        cur_index += 1
        index_of[start] = cur_index
        lowlink[start] = cur_index
        push!(tarjan_stack, start)
        on_stack[start] = true

        while !isempty(call_v)
            v = call_v[end]
            ei = call_edge[end]
            nbrs = adj[v]
            if ei <= length(nbrs)
                call_edge[end] = ei + 1
                w = nbrs[ei]
                if index_of[w] == 0
                    cur_index += 1
                    index_of[w] = cur_index
                    lowlink[w] = cur_index
                    push!(tarjan_stack, w)
                    on_stack[w] = true
                    push!(call_v, w)
                    push!(call_edge, 1)
                elseif on_stack[w]
                    lowlink[v] = min(lowlink[v], index_of[w])
                end
            else
                pop!(call_v)
                pop!(call_edge)
                if !isempty(call_v)
                    p = call_v[end]
                    lowlink[p] = min(lowlink[p], lowlink[v])
                end
                if lowlink[v] == index_of[v]
                    comp = Int[]
                    while true
                        w = pop!(tarjan_stack)
                        on_stack[w] = false
                        push!(comp, w)
                        w == v && break
                    end
                    sort!(comp)
                    push!(sccs, comp)
                end
            end
        end
    end
    return sccs
end

"""
    DiscreteAttractor

Terminal strongly connected component (attractor) of a discrete Boolean
[`StateTransitionGraph`](@ref), returned by [`attractors`](@ref).

# Fields
- `states::Vector{Vector{Bool}}`: member Boolean states of the attractor.
- `kind::Symbol`: `:fixed_point` (single state), `:limit_cycle` (deterministic cycle where
  every member has out-degree 1), or `:complex_attractor` (asynchronous branching trap).
- `basin_size::Int`: number of states in ``\\{0, 1\\}^N`` from which a directed path reaches
  this attractor (weak basin under `:async`; exact disjoint basin under `:sync`).
"""
struct DiscreteAttractor
    states::Vector{Vector{Bool}}
    kind::Symbol
    basin_size::Int
end

function Base.show(io::IO, a::DiscreteAttractor)
    return print(
        io, "DiscreteAttractor(:", a.kind, ", ", length(a.states),
        " state(s), basin_size=", a.basin_size, ")"
    )
end

"""
    attractors(bn::BooleanNetwork;
               mode = :async,
               inputs = nothing,
               max_vars = 14) -> Vector{DiscreteAttractor}

Compute all terminal strongly connected components (attractors) of `bn` under `mode = :async`
(default) or `mode = :sync`, together with their classification (`:fixed_point`,
`:limit_cycle`, or `:complex_attractor`) and basin sizes.
"""
function attractors(
        bn::BooleanNetwork;
        mode::Symbol = :async,
        inputs = nothing,
        max_vars::Integer = 14
    )::Vector{DiscreteAttractor}
    stg = state_transition_graph(bn; mode = mode, inputs = inputs, max_vars = max_vars)
    nv = length(stg.states)
    sccs = _tarjan_scc(stg.adjacency)

    # Build reverse adjacency once to compute reachability basins cleanly.
    rev_adj = [Int[] for _ in 1:nv]
    for (u, v) in stg.edges
        push!(rev_adj[v], u)
    end

    comp_id = zeros(Int, nv)
    for (cid, comp) in enumerate(sccs), v in comp
        comp_id[v] = cid
    end

    out = DiscreteAttractor[]
    for (cid, comp) in enumerate(sccs)
        is_terminal = true
        for v in comp
            for w in stg.adjacency[v]
                if comp_id[w] != cid
                    is_terminal = false
                    break
                end
            end
            is_terminal || break
        end
        is_terminal || continue

        kind = if length(comp) == 1
            :fixed_point
        elseif all(v -> length(stg.adjacency[v]) == 1, comp)
            :limit_cycle
        else
            :complex_attractor
        end

        # Reverse BFS for basin size
        visited = falses(nv)
        queue = Int[]
        for v in comp
            visited[v] = true
            push!(queue, v)
        end
        head = 1
        while head <= length(queue)
            cur = queue[head]
            head += 1
            for prev in rev_adj[cur]
                if !visited[prev]
                    visited[prev] = true
                    push!(queue, prev)
                end
            end
        end
        push!(
            out,
            DiscreteAttractor(Vector{Bool}[stg.states[v] for v in comp], kind, length(queue))
        )
    end
    sort!(out; by = a -> (length(a.states), _boolvec_to_mask(a.states[1])))
    return out
end

# ==============================================================================
# Trap Spaces & Stable Motifs
# ==============================================================================

"""
    TrapSpace

Subspace ``S \\in \\{0, 1, *\\}^N`` of a [`BooleanNetwork`](@ref) that is closed under the
update rules: for every fixed coordinate ``i`` (`fixed[vars[i]] = c_i`), every Boolean state
``b \\in S`` satisfies ``B_i(b, u) = c_i``.

# Fields
- `variables::Vector{Symbol}`: ordered variable names of the network.
- `fixed::Dict{Symbol, Bool}`: fixed coordinates defining the subspace (omitted variables
  are free `*`).
- `is_minimal::Bool`: `true` if no strictly smaller trap space is contained in this subspace
  (minimal trap spaces coincide exactly with Most-Permissive attractors, Paulevé et al. 2020).
- `is_maximal::Bool`: `true` if no strictly larger non-trivial trap space contains this
  subspace (corresponding to inclusion-minimal self-sustaining stable motifs).
"""
struct TrapSpace
    variables::Vector{Symbol}
    fixed::Dict{Symbol, Bool}
    is_minimal::Bool
    is_maximal::Bool
end

function Base.:(==)(a::TrapSpace, b::TrapSpace)
    return a.variables == b.variables &&
        a.fixed == b.fixed &&
        a.is_minimal == b.is_minimal &&
        a.is_maximal == b.is_maximal
end

function Base.show(io::IO, ts::TrapSpace)
    parts = String[]
    for v in ts.variables
        if haskey(ts.fixed, v)
            push!(parts, string(v, "=", ts.fixed[v] ? "1" : "0"))
        else
            push!(parts, string(v, "=*"))
        end
    end
    tags = String[]
    ts.is_minimal && push!(tags, "minimal")
    ts.is_maximal && push!(tags, "maximal")
    tag_str = isempty(tags) ? "" : " [" * join(tags, ", ") * "]"
    return print(io, "TrapSpace(", join(parts, ", "), ")", tag_str)
end

# Check if subspace `sub::Vector{Int8}` (-1 = *, 0 = false, 1 = true) is a trap space.
function _is_trap_space(
        bn::BooleanNetwork,
        reg_idxs::Vector{Vector{Int}},
        u::Vector{Bool},
        sub::Vector{Int8}
    )::Bool
    n = length(bn.variables)
    for i in 1:n
        target_val = sub[i]
        target_val == Int8(-1) && continue
        desired = target_val == Int8(1)
        r = bn.rules[i]
        ridx = reg_idxs[i]
        d = length(ridx)
        # Identify free regulator bit positions and fixed base mask
        base_mask = 0
        free_bits = Int[]
        for k in 1:d
            idx = ridx[k]
            if idx < 0
                u[-idx] && (base_mask |= (1 << (k - 1)))
            else
                sv = sub[idx]
                if sv == Int8(1)
                    base_mask |= (1 << (k - 1))
                elseif sv == Int8(-1)
                    push!(free_bits, k - 1)
                end
            end
        end
        nfree = length(free_bits)
        combos = 1 << nfree
        @inbounds for c in 0:(combos - 1)
            mask = base_mask
            for f in 1:nfree
                if ((c >> (f - 1)) & 1) == 1
                    mask |= (1 << free_bits[f])
                end
            end
            r.table[mask + 1] == desired || return false
        end
    end
    return true
end

# Subspace inclusion: `a ⊆ b` iff every coordinate fixed in `b` has the same value in `a`.
function _subspace_subset(a::Vector{Int8}, b::Vector{Int8})::Bool
    @inbounds for i in eachindex(a)
        if b[i] != Int8(-1) && a[i] != b[i]
            return false
        end
    end
    return true
end

"""
    trap_spaces(bn::BooleanNetwork;
                inputs = nothing,
                include_trivial = false,
                max_vars = 12) -> Vector{TrapSpace}

Enumerate all trap spaces of `bn` over ``\\{0, 1, *\\}^N`` and tag minimal trap spaces
(`is_minimal = true`) and inclusion-maximal non-trivial trap spaces (`is_maximal = true`).

By default the trivial full-cube trap space ``\\{*\\}^N`` is excluded unless
`include_trivial = true`.
"""
function trap_spaces(
        bn::BooleanNetwork;
        inputs = nothing,
        include_trivial::Bool = false,
        max_vars::Integer = 12
    )::Vector{TrapSpace}
    n = length(bn.variables)
    n <= max_vars ||
        throw(
        LogicalValidationError(
            "trap_spaces exact enumeration has $n variables (exceeds max_vars=$max_vars)"
        )
    )
    u = _resolve_bool_inputs(bn, inputs)
    reg_idxs = _build_regulator_indices(bn)

    total = 3^n
    raw = Vector{Int8}[]
    sub = Vector{Int8}(undef, n)
    for code in 0:(total - 1)
        x = code
        n_fixed = 0
        @inbounds for i in 1:n
            rem = x % 3
            x = div(x, 3)
            if rem == 0
                sub[i] = Int8(-1)
            elseif rem == 1
                sub[i] = Int8(0)
                n_fixed += 1
            else
                sub[i] = Int8(1)
                n_fixed += 1
            end
        end
        (n_fixed == 0 && !include_trivial) && continue
        if _is_trap_space(bn, reg_idxs, u, sub)
            push!(raw, copy(sub))
        end
    end

    m = length(raw)
    is_min = trues(m)
    is_max = trues(m)
    for i in 1:m
        i_triv = all(==(Int8(-1)), raw[i])
        if i_triv
            is_max[i] = false
        end
        for j in 1:m
            i == j && continue
            if _subspace_subset(raw[j], raw[i])
                is_min[i] = false
            end
            j_triv = all(==(Int8(-1)), raw[j])
            if !i_triv && !j_triv && _subspace_subset(raw[i], raw[j])
                is_max[i] = false
            end
        end
    end

    out = Vector{TrapSpace}(undef, m)
    for i in 1:m
        fixed = Dict{Symbol, Bool}()
        for k in 1:n
            v = raw[i][k]
            if v != Int8(-1)
                fixed[bn.variables[k]] = (v == Int8(1))
            end
        end
        out[i] = TrapSpace(copy(bn.variables), fixed, is_min[i], is_max[i])
    end
    sort!(out; by = ts -> (length(ts.fixed), sort!(collect(keys(ts.fixed)))))
    return out
end

"""
    stable_motifs(bn::BooleanNetwork;
                  inputs = nothing,
                  active_only = false,
                  max_vars = 12) -> Vector{TrapSpace}

Return the self-sustaining **stable motifs** (inclusion-maximal non-trivial trap spaces,
i.e., minimal fixed-variable subsets closed under the update rules; Zañudo & Albert 2013;
Fatemi Nasrollahi, Campbell & Albert 2023).

Set `active_only = true` to retain only motifs whose fixed nodes are all active (`true`),
identifying core positive-feedback restoration targets in ecological assembly networks.
"""
function stable_motifs(
        bn::BooleanNetwork;
        inputs = nothing,
        active_only::Bool = false,
        max_vars::Integer = 12
    )::Vector{TrapSpace}
    ts = trap_spaces(bn; inputs = inputs, include_trivial = false, max_vars = max_vars)
    motifs = TrapSpace[t for t in ts if t.is_maximal]
    if active_only
        filter!(t -> all(values(t.fixed)), motifs)
    end
    return motifs
end
