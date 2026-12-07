# DSGRN-style qualitative switching wall labelings and Morse graphs
# (Cummins, Gedeon, Harker, Mischaikow & Mok 2016-2026, Eqs. 40-41).

"""
    DSGRNWallLabeling

Qualitative switching-domain partition, focal points, wall-crossing transitions, and
wall classifications (`:transparent`, `:attracting`, `:repelling`) for a
[`BooleanNetwork`](@ref), returned by [`dsgrn_wall_labeling`](@ref).

# Fields
- `variables::Vector{Symbol}`: ordered variable names.
- `thresholds::Vector{Vector{Float64}}`: sorted strictly positive switching thresholds per
  variable (partitioning axis `i` into `length(thresholds[i]) + 1` intervals indexed
  `0:length(thresholds[i])`).
- `cells::Vector{Vector{Int}}`: domain coordinate tuples for all switching cells.
- `focal_points::Vector{Vector{Float64}}`: focal point ``\\phi(D) = p(D) / \\gamma`` for each cell.
- `adjacency::Vector{Vector{Int}}`: directed wall-transition graph between adjacent cells.
- `wall_types::Dict{Tuple{Int, Int, Int}, Symbol}`: wall classification keyed by
  `(cell_minus, cell_plus, coord)` as `:transparent`, `:attracting` (potential Filippov
  sliding interface), or `:repelling`.
"""
struct DSGRNWallLabeling
    variables::Vector{Symbol}
    thresholds::Vector{Vector{Float64}}
    cells::Vector{Vector{Int}}
    focal_points::Vector{Vector{Float64}}
    adjacency::Vector{Vector{Int}}
    wall_types::Dict{Tuple{Int, Int, Int}, Symbol}
end

function Base.show(io::IO, wl::DSGRNWallLabeling)
    n_edges = sum(length, wl.adjacency)
    n_attr = count(==(:attracting), values(wl.wall_types))
    return print(
        io, "DSGRNWallLabeling(", length(wl.variables), " variables, ",
        length(wl.cells), " cells, ", n_edges, " transitions, ",
        n_attr, " attracting wall(s))"
    )
end

function _resolve_dsgrn_thresholds(
        bn::BooleanNetwork,
        thresholds
    )::Tuple{Vector{Vector{Float64}}, Matrix{Int}}
    n = length(bn.variables)
    var_idx = Dict{Symbol, Int}(v => i for (i, v) in enumerate(bn.variables))
    # Returns per-variable sorted unique thresholds and `thr_rank[src, dst]` (1-based rank
    # in `thresholds[src]`, i.e., `cell[src] >= thr_rank[src, dst]` means switch is ON).
    if thresholds === nothing
        thrs = [Float64[0.5] for _ in 1:n]
        return thrs, ones(Int, n, n)
    elseif thresholds isa AbstractVector{<:Real}
        length(thresholds) == n ||
            throw(LogicalValidationError("thresholds length ($(length(thresholds))) must equal $n"))
        thrs = Vector{Vector{Float64}}(undef, n)
        for i in 1:n
            t = Float64(thresholds[i])
            (isfinite(t) && t > 0.0) ||
                throw(LogicalValidationError("thresholds[$i] must be finite and positive, got $t"))
            thrs[i] = Float64[t]
        end
        return thrs, ones(Int, n, n)
    elseif thresholds isa AbstractDict
        per_src = [Float64[] for _ in 1:n]
        edge_vals = Dict{Tuple{Int, Int}, Float64}()
        for (k, v) in pairs(thresholds)
            (k isa Tuple{Symbol, Symbol} || k isa Pair{Symbol, Symbol}) ||
                throw(
                LogicalValidationError(
                    "threshold Dict keys must be (src, dst) tuples or src => dst pairs"
                )
            )
            src_s, dst_s = k isa Pair ? (first(k), last(k)) : (k[1], k[2])
            haskey(var_idx, src_s) ||
                throw(LogicalValidationError("unknown source variable :$src_s in thresholds"))
            haskey(var_idx, dst_s) ||
                throw(LogicalValidationError("unknown target variable :$dst_s in thresholds"))
            t = Float64(v)
            (isfinite(t) && t > 0.0) ||
                throw(LogicalValidationError("threshold for ($src_s, $dst_s) must be positive"))
            si, di = var_idx[src_s], var_idx[dst_s]
            edge_vals[(si, di)] = t
            push!(per_src[si], t)
        end
        thrs = Vector{Vector{Float64}}(undef, n)
        for i in 1:n
            if isempty(per_src[i])
                thrs[i] = Float64[0.5]
            else
                thrs[i] = sort!(unique(per_src[i]))
            end
        end
        trank = ones(Int, n, n)
        for ((si, di), t) in edge_vals
            pos = findfirst(==(t), thrs[si])
            trank[si, di] = pos === nothing ? 1 : pos
        end
        return thrs, trank
    end
    throw(
        LogicalValidationError(
            "thresholds must be nothing, an AbstractVector{<:Real}, or a Dict of edge thresholds"
        )
    )
end

"""
    dsgrn_wall_labeling(bn::BooleanNetwork;
                        thresholds = nothing,
                        low = zeros(length(bn.variables)),
                        high = ones(length(bn.variables)),
                        decays = ones(length(bn.variables)),
                        inputs = nothing) -> DSGRNWallLabeling

Construct the DSGRN-style switching-domain wall labeling for `bn` (Cummins et al. 2016–2026,
Eqs. 40–41).

Supports either a uniform per-variable threshold vector `thresholds::AbstractVector{<:Real}`
(default `fill(0.5, N)`) or edge-specific thresholds via a dictionary mapping
`(src, dst)` or `src => dst` to positive threshold values, enabling multi-threshold ordering
along each regulator axis.
"""
function dsgrn_wall_labeling(
        bn::BooleanNetwork;
        thresholds = nothing,
        low::AbstractVector{<:Real} = zeros(Float64, length(bn.variables)),
        high::AbstractVector{<:Real} = ones(Float64, length(bn.variables)),
        decays::AbstractVector{<:Real} = ones(Float64, length(bn.variables)),
        inputs = nothing
    )::DSGRNWallLabeling
    n = length(bn.variables)
    length(low) == n || throw(LogicalValidationError("low length must equal $n"))
    length(high) == n || throw(LogicalValidationError("high length must equal $n"))
    length(decays) == n || throw(LogicalValidationError("decays length must equal $n"))
    lo = Float64[Float64(x) for x in low]
    hi = Float64[Float64(x) for x in high]
    gam = Float64[Float64(x) for x in decays]
    for i in 1:n
        (isfinite(lo[i]) && isfinite(hi[i]) && 0.0 <= lo[i] < hi[i]) ||
            throw(LogicalValidationError("require 0 <= low[$i] < high[$i]"))
        (isfinite(gam[i]) && gam[i] > 0.0) ||
            throw(LogicalValidationError("decays[$i] must be finite and positive"))
    end

    thrs, trank = _resolve_dsgrn_thresholds(bn, thresholds)
    inp = _resolve_bool_inputs(bn, inputs)
    reg_idxs = _build_regulator_indices(bn)
    radices = Int[length(thrs[i]) + 1 for i in 1:n]
    ncells = prod(radices)
    ncells <= 65_536 ||
        throw(LogicalValidationError("DSGRN grid has $ncells cells (exceeds limit 65536)"))

    cells = Vector{Vector{Int}}(undef, ncells)
    focals = Vector{Vector{Float64}}(undef, ncells)
    for idx in 1:ncells
        x = idx - 1
        c = Vector{Int}(undef, n)
        for i in 1:n
            c[i] = x % radices[i]
            x = div(x, radices[i])
        end
        cells[idx] = c
        phi = Vector{Float64}(undef, n)
        for i in 1:n
            r = bn.rules[i]
            ridx = reg_idxs[i]
            mask = 0
            @inbounds for k in eachindex(ridx)
                sidx = ridx[k]
                bit = sidx < 0 ? inp[-sidx] : (c[sidx] >= trank[sidx, i])
                bit && (mask |= (1 << (k - 1)))
            end
            prod_rate = r.table[mask + 1] ? hi[i] : lo[i]
            phi[i] = prod_rate / gam[i]
        end
        focals[idx] = phi
    end

    # Strides for O(1) neighbour lookup
    strides = Vector{Int}(undef, n)
    s_acc = 1
    for i in 1:n
        strides[i] = s_acc
        s_acc *= radices[i]
    end

    adj = [Int[] for _ in 1:ncells]
    wall_types = Dict{Tuple{Int, Int, Int}, Symbol}()
    for idx in 1:ncells
        c = cells[idx]
        phi = focals[idx]
        in_own_cell = true
        for i in 1:n
            ci = c[i]
            # Check lower boundary (wall ci - 1 -> ci at threshold thrs[i][ci])
            if ci > 0
                theta_lo = thrs[i][ci]
                if phi[i] < theta_lo
                    in_own_cell = false
                    nbr = idx - strides[i]
                    push!(adj[idx], nbr)
                end
            end
            # Check upper boundary (wall ci -> ci + 1 at threshold thrs[i][ci + 1])
            if ci < radices[i] - 1
                theta_hi = thrs[i][ci + 1]
                nbr = idx + strides[i]
                v_minus = phi[i] - theta_hi
                v_plus = focals[nbr][i] - theta_hi
                if v_minus > 0.0
                    in_own_cell = false
                    push!(adj[idx], nbr)
                end
                wtype = if v_minus > 0.0 && v_plus < 0.0
                    :attracting
                elseif v_minus < 0.0 && v_plus > 0.0
                    :repelling
                else
                    :transparent
                end
                wall_types[(idx, nbr, i)] = wtype
            end
        end
        if in_own_cell
            push!(adj[idx], idx)
        end
    end

    return DSGRNWallLabeling(copy(bn.variables), thrs, cells, focals, adj, wall_types)
end

"""
    MorseNode

Recurrent component in a DSGRN-style [`MorseGraph`](@ref).

# Fields
- `id::Int`: 1-based node identifier.
- `cells::Vector{Vector{Int}}`: switching cells belonging to the strongly connected component.
- `annotation::Symbol`: qualitative classification:
  - `:FP`: fixed point (single cell whose focal point lies inside the cell),
  - `:FC`: full cycle (recurrent SCC spanning changes along every coordinate),
  - `:PC`: partial cycle (recurrent SCC spanning a proper subset of coordinates),
  - `:XC`: singular / attracting-wall switching cycle (size 2 across an attracting wall).
"""
struct MorseNode
    id::Int
    cells::Vector{Vector{Int}}
    annotation::Symbol
end

function Base.show(io::IO, mn::MorseNode)
    return print(
        io, "MorseNode(#", mn.id, ", :", mn.annotation, ", ",
        length(mn.cells), " cell(s))"
    )
end

"""
    MorseGraph

Condensed partial-order reachability graph of recurrent components (Morse sets) of a
[`DSGRNWallLabeling`](@ref), returned by [`morse_graph`](@ref).

# Fields
- `nodes::Vector{MorseNode}`: recurrent Morse nodes.
- `edges::Vector{Tuple{Int, Int}}`: directed reachability edges `(from_id, to_id)` between
  distinct Morse nodes.
- `wall_labeling::DSGRNWallLabeling`: underlying wall labeling.
"""
struct MorseGraph
    nodes::Vector{MorseNode}
    edges::Vector{Tuple{Int, Int}}
    wall_labeling::DSGRNWallLabeling
end

function Base.show(io::IO, mg::MorseGraph)
    annots = join([string(":", n.annotation) for n in mg.nodes], ", ")
    return print(
        io, "MorseGraph(", length(mg.nodes), " Morse node(s) [", annots, "], ",
        length(mg.edges), " reachability edge(s))"
    )
end

"""
    morse_graph(wl::DSGRNWallLabeling) -> MorseGraph
    morse_graph(bn::BooleanNetwork; kwargs...) -> MorseGraph

Compute the Morse graph (recurrent strongly connected components and their reachability
partial order) of a DSGRN-style wall-transition graph.
"""
function morse_graph(wl::DSGRNWallLabeling)::MorseGraph
    sccs = _tarjan_scc(wl.adjacency)
    ncells = length(wl.cells)
    nvars_local = length(wl.variables)

    comp_of = zeros(Int, ncells)
    for (cid, comp) in enumerate(sccs), v in comp
        comp_of[v] = cid
    end

    # Identify recurrent SCCs: size > 1, OR size == 1 with a self-loop in `wl.adjacency`.
    morse_cids = Int[]
    morse_nodes = MorseNode[]
    cid_to_mid = Dict{Int, Int}()
    for (cid, comp) in enumerate(sccs)
        is_rec = length(comp) > 1 || (comp[1] in wl.adjacency[comp[1]])
        is_rec || continue
        mid = length(morse_nodes) + 1
        cid_to_mid[cid] = mid
        push!(morse_cids, cid)
        comp_cells = Vector{Int}[wl.cells[v] for v in comp]
        annot = if length(comp) == 1
            :FP
        else
            # Check whether all coordinates vary across the component
            varying = 0
            for k in 1:nvars_local
                c0 = comp_cells[1][k]
                any(c -> c[k] != c0, comp_cells) && (varying += 1)
            end
            if length(comp) == 2 && varying == 1
                # Two adjacent cells oscillating across a single attracting wall
                :XC
            elseif varying == nvars_local
                :FC
            else
                :PC
            end
        end
        push!(morse_nodes, MorseNode(mid, comp_cells, annot))
    end

    # Compute reachability between Morse nodes via BFS on the cell graph
    edges = Tuple{Int, Int}[]
    for (i, src_cid) in enumerate(morse_cids)
        visited = falses(ncells)
        queue = Int[]
        for v in sccs[src_cid]
            visited[v] = true
            push!(queue, v)
        end
        head = 1
        reached_mids = Set{Int}()
        while head <= length(queue)
            u = queue[head]
            head += 1
            for w in wl.adjacency[u]
                if !visited[w]
                    visited[w] = true
                    push!(queue, w)
                    wc = comp_of[w]
                    if haskey(cid_to_mid, wc) && cid_to_mid[wc] != i
                        push!(reached_mids, cid_to_mid[wc])
                    end
                end
            end
        end
        for tgt_mid in sort!(collect(reached_mids))
            push!(edges, (i, tgt_mid))
        end
    end

    return MorseGraph(morse_nodes, edges, wl)
end

function morse_graph(bn::BooleanNetwork; kwargs...)::MorseGraph
    return morse_graph(dsgrn_wall_labeling(bn; kwargs...))
end
