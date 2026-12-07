# Most-Permissive (MP) Boolean semantics (Paulevé et al. 2020, Eqs. 42-43) and
# fixed-threshold-consistent semantics (Dague 2026, Eq. 44).

# ==============================================================================
# 1. Most-Permissive Semantics (Paulevé et al. 2020, Nature Comms 11:4256)
# ==============================================================================

# Internal MP state encoding per coordinate (Int8):
#   0 = 0 (definite false)
#   1 = 1 (definite true)
#   2 = ↑ (increasing toward 1; concretises to {0, 1})
#   3 = ↓ (decreasing toward 0; concretises to {0, 1})

function _mp_rule_range(
        rule::BooleanRule,
        reg_idxs::Vector{Int},
        u_mp::Vector{Int8},
        inp::Vector{Bool}
    )::Tuple{Bool, Bool}
    # Returns (can_be_0, can_be_1) over β(u_mp) restricted to rule's regulators.
    d = length(reg_idxs)
    base_mask = 0
    dyn_bits = Int[]
    for k in 1:d
        idx = reg_idxs[k]
        if idx < 0
            inp[-idx] && (base_mask |= (1 << (k - 1)))
        else
            v = u_mp[idx]
            if v == Int8(1)
                base_mask |= (1 << (k - 1))
            elseif v == Int8(2) || v == Int8(3)
                push!(dyn_bits, k - 1)
            end
        end
    end
    ndyn = length(dyn_bits)
    combos = 1 << ndyn
    can0 = false
    can1 = false
    @inbounds for c in 0:(combos - 1)
        mask = base_mask
        for f in 1:ndyn
            if ((c >> (f - 1)) & 1) == 1
                mask |= (1 << dyn_bits[f])
            end
        end
        if rule.table[mask + 1]
            can1 = true
        else
            can0 = true
        end
        (can0 && can1) && return (true, true)
    end
    return (can0, can1)
end

function _encode_mp_state(u::Vector{Int8})::Int
    code = 0
    @inbounds for i in eachindex(u)
        code |= (Int(u[i]) << (2 * (i - 1)))
    end
    return code
end

"""
    mp_reachable(bn::BooleanNetwork, init;
                 inputs = nothing,
                 max_states = 100_000) -> Vector{Vector{Bool}}

Compute the exact set of Boolean states reachable from `init` under **Most-Permissive (MP)**
semantics (Paulevé, Kolčák, Chatain & Haar 2020, Eqs. 42–43) over ``\\{0, \\uparrow, \\downarrow, 1\\}^N``.

Under MP semantics, intermediate states ``\\uparrow, \\downarrow`` may be read as either `0`
or `1` by downstream regulators:
- ``u_i \\in \\{0, \\downarrow\\} \\land (\\exists b \\in \\beta(u): B_i(b) = 1) \\implies u_i \\to \\uparrow``,
- ``u_i \\in \\{1, \\uparrow\\} \\land (\\exists b \\in \\beta(u): B_i(b) = 0) \\implies u_i \\to \\downarrow``,
- ``u_i = \\uparrow \\implies u_i \\to 1``, and ``u_i = \\downarrow \\implies u_i \\to 0``.

MP reachability soundly over-approximates every sign-compatible multivalued and continuous
refinement of `bn`.
"""
function mp_reachable(
        bn::BooleanNetwork,
        init;
        inputs = nothing,
        max_states::Integer = 100_000
    )::Vector{Vector{Bool}}
    n = length(bn.variables)
    n <= 30 ||
        throw(LogicalValidationError("mp_reachable bit-packing supports at most 30 variables"))
    b0 = _resolve_bool_state(bn, init)
    inp = _resolve_bool_inputs(bn, inputs)
    reg_idxs = _build_regulator_indices(bn)

    start = Int8[v ? Int8(1) : Int8(0) for v in b0]
    start_code = _encode_mp_state(start)
    visited = Set{Int}((start_code,))
    queue = Vector{Int8}[start]
    bool_masks = Set{Int}((_boolvec_to_mask(b0),))

    head = 1
    while head <= length(queue)
        u = queue[head]
        head += 1
        for i in 1:n
            ui = u[i]
            can0, can1 = _mp_rule_range(bn.rules[i], reg_idxs[i], u, inp)
            # Up to 2 possible single-coordinate transitions
            n_cand = 0
            c1 = Int8(-1)
            c2 = Int8(-1)
            if (ui == Int8(0) || ui == Int8(3)) && can1
                n_cand += 1
                c1 = Int8(2)
            elseif (ui == Int8(1) || ui == Int8(2)) && can0
                n_cand += 1
                c1 = Int8(3)
            end
            if ui == Int8(2)
                n_cand += 1
                if n_cand == 1
                    c1 = Int8(1)
                else
                    c2 = Int8(1)
                end
            elseif ui == Int8(3)
                n_cand += 1
                if n_cand == 1
                    c1 = Int8(0)
                else
                    c2 = Int8(0)
                end
            end

            for ci in 1:n_cand
                nv = ci == 1 ? c1 : c2
                nu = copy(u)
                nu[i] = nv
                code = _encode_mp_state(nu)
                if !(code in visited)
                    length(visited) < max_states ||
                        throw(
                        LogicalValidationError(
                            "mp_reachable exceeded max_states=$max_states"
                        )
                    )
                    push!(visited, code)
                    push!(queue, nu)
                    if all(x -> x == Int8(0) || x == Int8(1), nu)
                        mask = 0
                        @inbounds for k in 1:n
                            nu[k] == Int8(1) && (mask |= (1 << (k - 1)))
                        end
                        push!(bool_masks, mask)
                    end
                end
            end
        end
    end

    sorted_masks = sort!(collect(bool_masks))
    return Vector{Bool}[_mask_to_boolvec(m, n) for m in sorted_masks]
end

"""
    mp_attractors(bn::BooleanNetwork;
                  inputs = nothing,
                  max_vars = 12) -> Vector{TrapSpace}

Compute the exact attractors of Most-Permissive Boolean dynamics for `bn`, which coincide
with the minimal trap spaces of `bn` (Paulevé et al. 2020, Theorem 2). If no proper trap
space exists (as in `X+ = !X`), returns the full cube trap space ``\\{*\\}^N``.
"""
function mp_attractors(
        bn::BooleanNetwork;
        inputs = nothing,
        max_vars::Integer = 12
    )::Vector{TrapSpace}
    ts = trap_spaces(bn; inputs = inputs, include_trivial = true, max_vars = max_vars)
    return TrapSpace[t for t in ts if t.is_minimal]
end

# ==============================================================================
# 2. Fixed-Threshold-Consistent Semantics (Dague 2026, Eq. 44)
# ==============================================================================

"""
    ThresholdReachabilityResult

Result of exact fixed-threshold-consistent reachability analysis (Dague 2026, Eq. 44),
returned by [`threshold_consistent_reachable`](@ref).

# Fields
- `reachable::Vector{Vector{Bool}}`: all Boolean states reachable from `init` under at least
  one globally fixed regulator-to-target threshold map ``t_{j, i}``.
- `n_threshold_maps::Int`: total number of distinct weak-order threshold maps evaluated.
- `witness_maps::Dict{Vector{Bool}, Dict{Tuple{Symbol, Symbol}, Int}}`: for each reachable
  Boolean state, an explicit witnessing threshold map `(src, dst) => threshold_rank`.
"""
struct ThresholdReachabilityResult
    reachable::Vector{Vector{Bool}}
    n_threshold_maps::Int
    witness_maps::Dict{Vector{Bool}, Dict{Tuple{Symbol, Symbol}, Int}}
end

function Base.show(io::IO, r::ThresholdReachabilityResult)
    return print(
        io, "ThresholdReachabilityResult(", length(r.reachable),
        " reachable Boolean state(s) across ", r.n_threshold_maps, " threshold map(s))"
    )
end

# Enumerate all weak orders (ordered partitions) of `k` outgoing edges into `m in 1:k`
# surjective threshold ranks in `1:m`.
function _weak_orders_for_edges(targets::Vector{Int})::Vector{Tuple{Int, Vector{Tuple{Int, Int}}}}
    k = length(targets)
    k == 0 && return Tuple{Int, Vector{Tuple{Int, Int}}}[(1, Tuple{Int, Int}[])]
    out = Tuple{Int, Vector{Tuple{Int, Int}}}[]
    for m in 1:k
        # Enumerate all m^k functions `1:k -> 1:m` that are surjective onto `1:m`
        total = m^k
        assign = Vector{Int}(undef, k)
        seen = falses(m)
        for code in 0:(total - 1)
            x = code
            fill!(seen, false)
            for p in 1:k
                r = (x % m) + 1
                x = div(x, m)
                assign[p] = r
                seen[r] = true
            end
            all(seen) || continue
            pairs_vec = Tuple{Int, Int}[(targets[p], assign[p]) for p in 1:k]
            push!(out, (m, pairs_vec))
        end
    end
    return out
end

function _encode_mv_state(u::Vector{Int}, radices::Vector{Int})::Int
    code = 0
    mult = 1
    @inbounds for i in eachindex(u)
        code += u[i] * mult
        mult *= radices[i]
    end
    return code
end

function _bfs_fixed_threshold(
        bn::BooleanNetwork,
        reg_idxs::Vector{Vector{Int}},
        inp::Vector{Bool},
        b0::Vector{Bool},
        ms::Vector{Int},
        tmat::Matrix{Int}
    )::Vector{Int}
    n = length(bn.variables)
    radices = Int[m + 1 for m in ms]
    u0 = Int[b0[i] ? ms[i] : 0 for i in 1:n]
    visited = Set{Int}((_encode_mv_state(u0, radices),))
    queue = Vector{Int}[u0]
    reached_corners = Set{Int}((_boolvec_to_mask(b0),))

    head = 1
    while head <= length(queue)
        u = queue[head]
        head += 1
        for i in 1:n
            # Evaluate G_i(u) = m_i * B_i((u_j >= t_{j, i})_j, inp) (Eq. 44)
            r = bn.rules[i]
            ridx = reg_idxs[i]
            mask = 0
            @inbounds for k in eachindex(ridx)
                idx = ridx[k]
                bit = if idx < 0
                    inp[-idx]
                else
                    u[idx] >= tmat[idx, i]
                end
                bit && (mask |= (1 << (k - 1)))
            end
            gi = r.table[mask + 1] ? ms[i] : 0
            if gi != u[i]
                nu = copy(u)
                nu[i] = gi > u[i] ? u[i] + 1 : u[i] - 1
                code = _encode_mv_state(nu, radices)
                if !(code in visited)
                    push!(visited, code)
                    push!(queue, nu)
                    is_corner = true
                    bmask = 0
                    @inbounds for j in 1:n
                        if nu[j] == ms[j]
                            bmask |= (1 << (j - 1))
                        elseif nu[j] != 0
                            is_corner = false
                            break
                        end
                    end
                    is_corner && push!(reached_corners, bmask)
                end
            end
        end
    end
    return collect(reached_corners)
end

"""
    threshold_consistent_reachable(bn::BooleanNetwork, init;
                                   inputs = nothing,
                                   max_maps = 10_000) -> ThresholdReachabilityResult

Compute exact fixed-threshold-consistent Boolean reachability from `init` following Dague
(2026, Eq. 44).

Every essential regulator ``j`` with outgoing targets ``T_j`` is assigned a globally fixed
weak-order threshold map ``t_{j, i} \\in \\{1, \\ldots, m_j\\}`` across the entire
trajectory, with multivalued update

```math
G_i(u) = m_i B_i\\bigl((\\mathbf{1}\\{u_j \\ge t_{j, i}\\})_j\\bigr), \\qquad
V_i(u) = \\operatorname{sgn}(G_i(u) - u_i).
```

A Boolean state is reachable if its corner ``(m_1 b_1, \\ldots, m_N b_N)`` is reachable under
at least one consistent fixed threshold map. On [`dague_threshold_network`](@ref) from
`[false, false, false]`, this yields exactly 5 Boolean states, strictly between unitary
asynchronous semantics (3) and Most-Permissive semantics (8).
"""
function threshold_consistent_reachable(
        bn::BooleanNetwork,
        init;
        inputs = nothing,
        max_maps::Integer = 10_000
    )::ThresholdReachabilityResult
    n = length(bn.variables)
    b0 = _resolve_bool_state(bn, init)
    inp = _resolve_bool_inputs(bn, inputs)
    reg_idxs = _build_regulator_indices(bn)

    # Identify essential outgoing targets per endogenous regulator j
    out_targets = [Int[] for _ in 1:n]
    for i in 1:n
        r = bn.rules[i]
        for j in 1:n
            if is_unate(r, bn.variables[j]) !== :none
                push!(out_targets[j], i)
            end
        end
    end

    per_node_orders = [_weak_orders_for_edges(out_targets[j]) for j in 1:n]
    counts = Int[length(po) for po in per_node_orders]
    total_maps = 1
    for c in counts
        total_maps *= c
        total_maps <= max_maps ||
            throw(
            LogicalValidationError(
                "number of distinct weak-order threshold maps exceeds max_maps=$max_maps"
            )
        )
    end

    witnesses = Dict{Int, Dict{Tuple{Symbol, Symbol}, Int}}()
    ms = Vector{Int}(undef, n)
    tmat = ones(Int, n, n)

    for map_idx in 0:(total_maps - 1)
        x = map_idx
        fill!(tmat, 1)
        for j in 1:n
            choice = (x % counts[j]) + 1
            x = div(x, counts[j])
            mj, pairs_vec = per_node_orders[j][choice]
            ms[j] = mj
            for (tgt, thr) in pairs_vec
                tmat[j, tgt] = thr
            end
        end

        corners = _bfs_fixed_threshold(bn, reg_idxs, inp, b0, ms, tmat)
        for cmask in corners
            if !haskey(witnesses, cmask)
                wdict = Dict{Tuple{Symbol, Symbol}, Int}()
                for j in 1:n, tgt in out_targets[j]
                    wdict[(bn.variables[j], bn.variables[tgt])] = tmat[j, tgt]
                end
                witnesses[cmask] = wdict
            end
        end
    end

    sorted_masks = sort!(collect(keys(witnesses)))
    reachable = Vector{Bool}[_mask_to_boolvec(m, n) for m in sorted_masks]
    w_by_vec = Dict{Vector{Bool}, Dict{Tuple{Symbol, Symbol}, Int}}()
    for (idx, m) in enumerate(sorted_masks)
        w_by_vec[reachable[idx]] = witnesses[m]
    end
    return ThresholdReachabilityResult(reachable, total_maps, w_by_vec)
end
