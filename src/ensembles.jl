# Signed/ranked ODE realizations and ensembles (Eqs. 55-57, Eq. 59):
#   - SignedSigmoidRealization (Eqs. 55-56) + discrete vs continuous FCM stability comparison
#   - LotkaVolterraRealization (Eq. 59; literal abundances with absorbing zero boundary)
#   - Order-polytope sampling & RankedEnsemble (Eq. 57)
#   - GeneralizedModelEnsemble (Gross & Feudel 2006 elasticity Jacobians)

# ==============================================================================
# 1. SignedSigmoidRealization (Eqs. 55-56) & FCM Stability Comparison
# ==============================================================================

"""
    SignedSigmoidRealization <: AbstractRealization

Sign- and rank-compatible additive-sigmoid ecological ODE realization (Eqs. 55–56):

```math
\\tau_i \\dot x_i = \\sigma_i\\!\\left(b_i + \\sum_j W_{ij} h_j(x_j)\\right) - x_i,
```

where ``\\sigma_i(u) = L_i + (U_i - L_i) / (1 + e^{-s_i u})`` maps into ``[L_i, U_i]``
(making the box ``\\prod_i [L_i, U_i]`` forward invariant) and ``W_{ij}`` uses **`[target, source]`**
matrix orientation (`j -> i`, matching the ODE Jacobian Eq. 56). Construct via
[`signed_sigmoid_ode`](@ref).
"""
struct SignedSigmoidRealization <: AbstractRealization
    network::SignedRankedNetwork
    W::Matrix{Float64}           # [target, source] ODE orientation
    b::Vector{Float64}
    tau::Vector{Float64}
    steepness::Vector{Float64}
    lower::Vector{Float64}
    upper::Vector{Float64}
    transform::Symbol            # :identity or :hill
    hill_n::Float64
    hill_k::Float64
end

function Base.show(io::IO, r::SignedSigmoidRealization)
    return print(
        io, "SignedSigmoidRealization(", nvars(r), " variables, transform=:",
        r.transform, ")"
    )
end

function _orient_weight_matrix(
        W::AbstractMatrix{<:Real},
        n::Int,
        orientation::Symbol
    )::Matrix{Float64}
    orientation in (:src_dst, :target_src) ||
        throw(RealizationError("orientation must be :src_dst or :target_src, got :$orientation"))
    size(W) == (n, n) ||
        throw(RealizationError("weight matrix size $(size(W)) must equal ($n, $n)"))
    Wf = Float64.(Matrix(W))
    all(isfinite, Wf) || throw(RealizationError("weight matrix must contain finite entries"))
    return orientation === :src_dst ? permutedims(Wf) : Wf
end

function _verify_weight_sign_compatibility(
        srn::SignedRankedNetwork,
        W_target_src::Matrix{Float64};
        atol::Float64 = 1.0e-12
    )
    n = length(srn.variables)
    for src in 1:n, dst in 1:n
        srn.indeterminate[src, dst] && continue
        s = srn.signs[src, dst]
        w = W_target_src[dst, src]
        if s == 0
            abs(w) <= atol ||
                throw(
                RealizationError(
                    "weight for confirmed-zero edge ($(srn.variables[src]) -> $(srn.variables[dst])) " *
                        "must be 0, got $w"
                )
            )
        elseif s > 0
            w > 0.0 ||
                throw(
                RealizationError(
                    "weight for positive edge ($(srn.variables[src]) -> $(srn.variables[dst])) " *
                        "must be > 0, got $w"
                )
            )
        else
            w < 0.0 ||
                throw(
                RealizationError(
                    "weight for negative edge ($(srn.variables[src]) -> $(srn.variables[dst])) " *
                        "must be < 0, got $w"
                )
            )
        end
    end
    return nothing
end

"""
    signed_sigmoid_ode(srn::SignedRankedNetwork;
                       W,
                       b = zeros(length(srn.variables)),
                       tau = ones(length(srn.variables)),
                       steepness = ones(length(srn.variables)),
                       lower = zeros(length(srn.variables)),
                       upper = ones(length(srn.variables)),
                       orientation = :src_dst,
                       transform = :identity,
                       hill_n = 2.0,
                       hill_k = 0.5,
                       check_signs = true) -> SignedSigmoidRealization

Construct a [`SignedSigmoidRealization`](@ref) (Eqs. 55–56) from `srn` and weight matrix `W`.

By default `orientation = :src_dst` matches [`SignedRankedNetwork`](@ref) and
`CausalLoopDiagrams.sample_rank_magnitudes` (entry `W[src, dst]` is link `src -> dst`,
internally transposed to ODE `[target, source]` form); pass `orientation = :target_src` if
`W[i, j]` is already ordered as `j -> i`.
"""
function signed_sigmoid_ode(
        srn::SignedRankedNetwork;
        W::AbstractMatrix{<:Real},
        b::AbstractVector{<:Real} = zeros(Float64, length(srn.variables)),
        tau::AbstractVector{<:Real} = ones(Float64, length(srn.variables)),
        steepness = ones(Float64, length(srn.variables)),
        lower::AbstractVector{<:Real} = zeros(Float64, length(srn.variables)),
        upper::AbstractVector{<:Real} = ones(Float64, length(srn.variables)),
        orientation::Symbol = :src_dst,
        transform::Symbol = :identity,
        hill_n::Real = 2.0,
        hill_k::Real = 0.5,
        check_signs::Bool = true
    )::SignedSigmoidRealization
    n = length(srn.variables)
    transform in (:identity, :hill) ||
        throw(RealizationError("transform must be :identity or :hill, got :$transform"))
    W_ts = _orient_weight_matrix(W, n, orientation)
    check_signs && _verify_weight_sign_compatibility(srn, W_ts)

    length(b) == n || throw(RealizationError("b length must equal $n"))
    bf = Float64[Float64(x) for x in b]
    all(isfinite, bf) || throw(RealizationError("b must contain finite values"))
    tau_vec = _check_positive_vec(tau, n, "tau")
    st_vec = if steepness isa Real
        v = Float64(steepness)
        (isfinite(v) && v > 0.0) || throw(RealizationError("steepness must be > 0"))
        fill(v, n)
    else
        _check_positive_vec(steepness, n, "steepness")
    end
    length(lower) == n && length(upper) == n ||
        throw(RealizationError("lower and upper lengths must equal $n"))
    lo = Float64[Float64(x) for x in lower]
    hi = Float64[Float64(x) for x in upper]
    for i in 1:n
        (isfinite(lo[i]) && isfinite(hi[i]) && lo[i] < hi[i]) ||
            throw(RealizationError("require lower[$i] < upper[$i]"))
    end
    hn = Float64(hill_n)
    hk = Float64(hill_k)
    (isfinite(hn) && hn > 0.0 && isfinite(hk) && hk > 0.0) ||
        throw(RealizationError("hill_n and hill_k must be positive"))
    return SignedSigmoidRealization(
        srn, W_ts, bf, tau_vec, st_vec, lo, hi, transform, hn, hk
    )
end

function evaluate_target(
        real::SignedSigmoidRealization,
        x::AbstractVector{<:Real};
        inputs = nothing
    )
    nv = _check_state_length(real, x)
    T = promote_type(eltype(x), Float64)
    hx = Vector{T}(undef, nv)
    @inbounds for j in 1:nv
        xj = convert(T, x[j])
        hx[j] = real.transform === :identity ? xj :
            _hill_transform(xj, real.hill_n, real.hill_k, false)
    end
    out = Vector{T}(undef, nv)
    @inbounds for i in 1:nv
        acc = convert(T, real.b[i])
        for j in 1:nv
            acc += real.W[i, j] * hx[j]
        end
        sig = _logistic_stable(real.steepness[i] * acc)
        out[i] = real.lower[i] + (real.upper[i] - real.lower[i]) * sig
    end
    return out
end

function rhs(
        real::SignedSigmoidRealization,
        x::AbstractVector{<:Real};
        inputs = nothing
    )
    T = promote_type(eltype(x), Float64)
    F = evaluate_target(real, x; inputs = inputs)
    nv = length(F)
    out = Vector{T}(undef, nv)
    @inbounds for i in 1:nv
        out[i] = (F[i] - convert(T, x[i])) / real.tau[i]
    end
    return out
end

"""
    FCMStabilityComparison

Side-by-side local stability comparison between a discrete-time Fuzzy Cognitive Map
``x^{k+1} = T(x^k)`` and its continuous-time relaxation ODE
``\\tau \\dot x = T(x) - x`` at a shared equilibrium ``x^*`` (Section 16.4 of the ecosystem
review), returned by [`fcm_stability_comparison`](@ref).

For common ``\\tau``, every discrete eigenvalue ``\\mu`` of ``DT(x^*)`` maps exactly to
``\\lambda = (\\mu - 1) / \\tau`` in the ODE Jacobian, so discrete instability via
``\\mu < -1`` can coexist with continuous asymptotic stability (``\\operatorname{Re}\\lambda < 0``).
"""
struct FCMStabilityComparison
    xstar::Vector{Float64}
    dt_jacobian::Matrix{Float64}
    ode_jacobian::Matrix{Float64}
    discrete_eigenvalues::Vector{ComplexF64}
    continuous_eigenvalues::Vector{ComplexF64}
    discrete_spectral_radius::Float64
    continuous_spectral_abscissa::Float64
    discrete_stable::Bool
    continuous_stable::Bool
    stability_disagrees::Bool
end

function Base.show(io::IO, r::FCMStabilityComparison)
    return print(
        io, "FCMStabilityComparison(discrete_stable=", r.discrete_stable,
        " [ρ=", round(r.discrete_spectral_radius; digits = 4), "], continuous_stable=",
        r.continuous_stable, " [α=", round(r.continuous_spectral_abscissa; digits = 4),
        "], disagrees=", r.stability_disagrees, ")"
    )
end

"""
    fcm_stability_comparison(real::SignedSigmoidRealization,
                             xstar::AbstractVector{<:Real}) -> FCMStabilityComparison

Compare the discrete-time Fuzzy Cognitive Map iteration ``x^{k+1} = T(x^k)`` against the
continuous relaxation ODE ``\\tau_i \\dot x_i = T_i(x) - x_i`` at equilibrium `xstar`.
"""
function fcm_stability_comparison(
        real::SignedSigmoidRealization,
        xstar::AbstractVector{<:Real}
    )::FCMStabilityComparison
    _check_state_length(real, xstar)
    xf = Float64[Float64(v) for v in xstar]
    f_T = let r = real
        z -> evaluate_target(r, z)
    end
    DT = Float64.(ForwardDiff.jacobian(f_T, xf))
    J = jacobian(real, xf)
    e_disc = ComplexF64.(eigvals(DT))
    e_cont = ComplexF64.(eigvals(J))
    rho = maximum(abs, e_disc)
    alpha = maximum(Base.real, e_cont)
    d_stab = rho < 1.0
    c_stab = alpha < 0.0
    return FCMStabilityComparison(
        xf, DT, J, e_disc, e_cont, rho, alpha, d_stab, c_stab, d_stab != c_stab
    )
end

# ==============================================================================
# 2. LotkaVolterraRealization (Eq. 59; Absorbing Zero Boundary)
# ==============================================================================

"""
    LotkaVolterraRealization <: AbstractRealization

Generalized Lotka–Volterra (gLV) population-abundance realization (Eq. 59):

```math
\\dot N_i = N_i \\left(r_i + \\sum_j A_{ij} N_j\\right) + I_i, \\qquad N_i \\ge 0,
```

where `A` uses **`[target, source]`** community-matrix orientation (`A[i, j]` is effect of
species `j` on per-capita growth rate of species `i`). When immigration ``I_i = 0``, the
extinction boundary ``N_i = 0`` is strictly absorbing (``\\dot N_i = 0``), preventing
spontaneous resurrection of an extinct population. Construct with
[`lotka_volterra_realization`](@ref).
"""
struct LotkaVolterraRealization <: AbstractRealization
    network::SignedRankedNetwork
    r::Vector{Float64}
    A::Matrix{Float64}           # [target, source] community matrix
    immigration::Vector{Float64}
end

function Base.show(io::IO, lv::LotkaVolterraRealization)
    open_flag = any(>(0.0), lv.immigration)
    return print(
        io, "LotkaVolterraRealization(", nvars(lv), " species, ",
        open_flag ? "open immigration" : "absorbing zero boundary", ")"
    )
end

"""
    lotka_volterra_realization(srn::SignedRankedNetwork;
                               r,
                               A,
                               immigration = zeros(length(srn.variables)),
                               orientation = :target_src,
                               check_signs = true) -> LotkaVolterraRealization

Construct a [`LotkaVolterraRealization`](@ref) (Eq. 59) with intrinsic growth rates `r`,
interaction matrix `A`, and non-negative immigration rates `immigration`.

By default `orientation = :target_src` treats `A[i, j]` as the standard community-matrix
effect of species `j` on species `i`; pass `orientation = :src_dst` if `A` follows
`SignedRankedNetwork` `[src, dst]` indexing. When `check_signs = true`, verifies that every
off-diagonal entry `A[i, j]` (`i != j`) matches `srn.signs[j, i]` (skipping indeterminate
links).
"""
function lotka_volterra_realization(
        srn::SignedRankedNetwork;
        r::AbstractVector{<:Real},
        A::AbstractMatrix{<:Real},
        immigration::AbstractVector{<:Real} = zeros(Float64, length(srn.variables)),
        orientation::Symbol = :target_src,
        check_signs::Bool = true
    )::LotkaVolterraRealization
    n = length(srn.variables)
    length(r) == n || throw(RealizationError("r length ($(length(r))) must equal $n"))
    rf = Float64[Float64(x) for x in r]
    all(isfinite, rf) || throw(RealizationError("r must contain finite values"))
    length(immigration) == n ||
        throw(RealizationError("immigration length ($(length(immigration))) must equal $n"))
    imm = Float64[Float64(x) for x in immigration]
    all(x -> isfinite(x) && x >= 0.0, imm) ||
        throw(RealizationError("immigration rates must be finite and non-negative"))

    A_ts = _orient_weight_matrix(A, n, orientation)
    if check_signs
        for src in 1:n, dst in 1:n
            src == dst && continue
            srn.indeterminate[src, dst] && continue
            s = srn.signs[src, dst]
            a = A_ts[dst, src]
            if s == 0
                abs(a) <= 1.0e-12 ||
                    throw(
                    RealizationError(
                        "off-diagonal A[$(srn.variables[dst]), $(srn.variables[src])] must be 0 " *
                            "for confirmed-zero link, got $a"
                    )
                )
            elseif s > 0
                a > 0.0 ||
                    throw(
                    RealizationError(
                        "off-diagonal A[$(srn.variables[dst]), $(srn.variables[src])] must be > 0, got $a"
                    )
                )
            else
                a < 0.0 ||
                    throw(
                    RealizationError(
                        "off-diagonal A[$(srn.variables[dst]), $(srn.variables[src])] must be < 0, got $a"
                    )
                )
            end
        end
    end
    return LotkaVolterraRealization(srn, rf, A_ts, imm)
end

function evaluate_target(
        lv::LotkaVolterraRealization,
        x::AbstractVector{<:Real};
        inputs = nothing
    )
    nv = _check_state_length(lv, x)
    T = promote_type(eltype(x), Float64)
    # Per-capita growth rate r_i + sum_j A_{ij} N_j
    out = Vector{T}(undef, nv)
    @inbounds for i in 1:nv
        acc = convert(T, lv.r[i])
        for j in 1:nv
            acc += lv.A[i, j] * convert(T, x[j])
        end
        out[i] = acc
    end
    return out
end

function rhs(
        lv::LotkaVolterraRealization,
        x::AbstractVector{<:Real};
        inputs = nothing
    )
    nv = _check_state_length(lv, x)
    T = promote_type(eltype(x), Float64)
    pc = evaluate_target(lv, x; inputs = inputs)
    out = Vector{T}(undef, nv)
    @inbounds for i in 1:nv
        out[i] = convert(T, x[i]) * pc[i] + lv.immigration[i]
    end
    return out
end

# ==============================================================================
# 3. Order-Polytope Sampling (Eq. 57) & RankedEnsemble
# ==============================================================================

struct _RankTierGroup
    edges::Vector{Tuple{Int, Int, Int, Int}}   # (src, dst, abs_rank, sign)
    tiers::Vector{UnitRange{Int}}
end

function _make_tier_group(raw::Vector{Tuple{Int, Int, Int, Int}})::_RankTierGroup
    sorted = sort(raw; by = e -> (e[3], e[1], e[2]))
    tiers = UnitRange{Int}[]
    m = length(sorted)
    if m > 0
        s_idx = 1
        cur = sorted[1][3]
        for k in 2:m
            if sorted[k][3] != cur
                push!(tiers, s_idx:(k - 1))
                s_idx = k
                cur = sorted[k][3]
            end
        end
        push!(tiers, s_idx:m)
    end
    return _RankTierGroup(sorted, tiers)
end

function _sample_order_polytope_weights(
        srn::SignedRankedNetwork,
        n_samples::Int,
        bounds::Tuple{Float64, Float64},
        ind_bounds::Tuple{Float64, Float64},
        rng::AbstractRNG
    )::Vector{Matrix{Float64}}
    n = length(srn.variables)
    lo, hi = bounds
    span = hi - lo
    ilo, ihi = ind_bounds
    ispan = ihi - ilo

    groups = _RankTierGroup[]
    unranked_signed = Tuple{Int, Int, Int}[]
    indet = Tuple{Int, Int}[]

    if srn.ranks === nothing
        for i in 1:n, j in 1:n
            if srn.indeterminate[i, j]
                push!(indet, (i, j))
            elseif srn.signs[i, j] != 0
                push!(unranked_signed, (i, j, srn.signs[i, j]))
            end
        end
    elseif srn.scope === :target
        R = srn.ranks
        for dst in 1:n
            grp = Tuple{Int, Int, Int, Int}[]
            for src in 1:n
                if srn.indeterminate[src, dst]
                    push!(indet, (src, dst))
                elseif srn.signs[src, dst] != 0
                    rv = R[src, dst]
                    if rv !== nothing && rv != 0
                        push!(grp, (src, dst, abs(rv), srn.signs[src, dst]))
                    else
                        push!(unranked_signed, (src, dst, srn.signs[src, dst]))
                    end
                end
            end
            isempty(grp) || push!(groups, _make_tier_group(grp))
        end
    else
        R = srn.ranks
        grp = Tuple{Int, Int, Int, Int}[]
        for src in 1:n, dst in 1:n
            if srn.indeterminate[src, dst]
                push!(indet, (src, dst))
            elseif srn.signs[src, dst] != 0
                rv = R[src, dst]
                if rv !== nothing && rv != 0
                    push!(grp, (src, dst, abs(rv), srn.signs[src, dst]))
                else
                    push!(unranked_signed, (src, dst, srn.signs[src, dst]))
                end
            end
        end
        isempty(grp) || push!(groups, _make_tier_group(grp))
    end

    samples = Vector{Matrix{Float64}}(undef, n_samples)
    buf = Float64[]
    for s_idx in 1:n_samples
        W = zeros(Float64, n, n)    # [src, dst] orientation
        for g in groups
            m = length(g.edges)
            resize!(buf, m)
            separated = false
            for _ in 1:128
                @inbounds for k in 1:m
                    buf[k] = lo + span * rand(rng)
                end
                sort!(buf)
                ok = true
                for t in 1:(length(g.tiers) - 1)
                    if !(buf[last(g.tiers[t])] < buf[first(g.tiers[t + 1])])
                        ok = false
                        break
                    end
                end
                if ok
                    separated = true
                    break
                end
            end
            separated ||
                throw(RealizationError("bounds ($lo, $hi) too narrow to strictly separate rank tiers"))
            # Uniformly permute magnitudes within tied |rank| tiers
            for r in g.tiers
                f_i, l_i = first(r), last(r)
                if l_i > f_i
                    for idx in l_i:-1:(f_i + 1)
                        j = rand(rng, f_i:idx)
                        buf[idx], buf[j] = buf[j], buf[idx]
                    end
                end
            end
            @inbounds for k in 1:m
                src, dst, _, sgn = g.edges[k]
                W[src, dst] = sgn > 0 ? buf[k] : -buf[k]
            end
        end
        for (src, dst, sgn) in unranked_signed
            a = lo + span * rand(rng)
            W[src, dst] = sgn > 0 ? a : -a
        end
        for (src, dst) in indet
            W[src, dst] = ilo + ispan * rand(rng)
        end
        samples[s_idx] = W
    end
    return samples
end

"""
    RankedEnsemble{R <: AbstractRealization}

Ensemble of continuous ODE realizations sampled uniformly from the sign- and
ordinal-rank-compatible order polytope (Eq. 57) of a [`SignedRankedNetwork`](@ref) or
`RankedCausalLoopDiagram`.

# Fields
- `network::SignedRankedNetwork`: underlying signed/ranked specification.
- `family::Symbol`: realization family (`:sigmoid_additive` or `:glv`).
- `realizations::Vector{R}`: sampled ODE realizations.
- `weight_matrices::Vector{Matrix{Float64}}`: sampled `[src, dst]` weight matrices.
"""
struct RankedEnsemble{R <: AbstractRealization}
    network::SignedRankedNetwork
    family::Symbol
    realizations::Vector{R}
    weight_matrices::Vector{Matrix{Float64}}
end

Base.length(ens::RankedEnsemble) = length(ens.realizations)
Base.getindex(ens::RankedEnsemble, i::Integer) = ens.realizations[i]
Base.iterate(ens::RankedEnsemble) = iterate(ens.realizations)
Base.iterate(ens::RankedEnsemble, state) = iterate(ens.realizations, state)

function Base.show(io::IO, ens::RankedEnsemble)
    return print(
        io, "RankedEnsemble(family=:", ens.family, ", ", length(ens.realizations),
        " realizations, ", length(ens.network.variables), " variables)"
    )
end

"""
    realize_signed_ensemble(srn::SignedRankedNetwork;
                            family = :sigmoid_additive,
                            n_samples = 50,
                            bounds = (0.1, 2.0),
                            indeterminate_bounds = (-2.0, 2.0),
                            tau_bounds = (0.5, 2.0),
                            bias_bounds = (-0.5, 0.5),
                            self_damping_bounds = (1.0, 2.5),
                            growth_bounds = (0.2, 1.5),
                            immigration = zeros(length(srn.variables)),
                            rng = Xoshiro(1))

Sample an ensemble of `n_samples` sign- and ordinal-rank-compatible ODE realizations from
`srn` satisfying Eq. 57 (``0 < a_e < a_f`` whenever ``0 < |r_e| < |r_f|``, equal ranks
varying freely, indeterminate links drawn across `indeterminate_bounds`).

Supported `family` values:
- `:sigmoid_additive` -> `RankedEnsemble{SignedSigmoidRealization}` (Eq. 55)
- `:glv` -> `RankedEnsemble{LotkaVolterraRealization}` (Eq. 59)
- `:generalized_model` -> delegates to [`generalized_model_ensemble`](@ref)
"""
function realize_signed_ensemble(
        srn::SignedRankedNetwork;
        family::Symbol = :sigmoid_additive,
        n_samples::Integer = 50,
        bounds::Tuple{Real, Real} = (0.1, 2.0),
        indeterminate_bounds::Tuple{Real, Real} = (-2.0, 2.0),
        tau_bounds::Tuple{Real, Real} = (0.5, 2.0),
        bias_bounds::Tuple{Real, Real} = (-0.5, 0.5),
        self_damping_bounds::Tuple{Real, Real} = (1.0, 2.5),
        growth_bounds::Tuple{Real, Real} = (0.2, 1.5),
        immigration::AbstractVector{<:Real} = zeros(Float64, length(srn.variables)),
        rng::AbstractRNG = Xoshiro(1)
    )
    family in (:sigmoid_additive, :glv, :generalized_model) ||
        throw(
        RealizationError(
            "family must be :sigmoid_additive, :glv, or :generalized_model; got :$family"
        )
    )
    ns = Int(n_samples)
    ns >= 1 || throw(RealizationError("n_samples must be >= 1, got $n_samples"))
    b_f = (Float64(bounds[1]), Float64(bounds[2]))
    (isfinite(b_f[1]) && isfinite(b_f[2]) && 0.0 < b_f[1] < b_f[2]) ||
        throw(RealizationError("bounds must satisfy 0 < lo < hi, got $bounds"))
    ib_f = (Float64(indeterminate_bounds[1]), Float64(indeterminate_bounds[2]))
    (isfinite(ib_f[1]) && isfinite(ib_f[2]) && ib_f[1] < ib_f[2]) ||
        throw(RealizationError("indeterminate_bounds must satisfy lo < hi, got $indeterminate_bounds"))

    if family === :generalized_model
        return generalized_model_ensemble(
            srn; n_samples = ns, elasticity_bounds = b_f,
            indeterminate_bounds = ib_f, rng = rng
        )
    end

    Ws = _sample_order_polytope_weights(srn, ns, b_f, ib_f, rng)
    return _build_ensemble_from_weights(
        srn, Ws, family;
        tau_bounds = tau_bounds,
        bias_bounds = bias_bounds,
        self_damping_bounds = self_damping_bounds,
        growth_bounds = growth_bounds,
        immigration = immigration,
        rng = rng
    )
end

function _build_ensemble_from_weights(
        srn::SignedRankedNetwork,
        Ws::Vector{Matrix{Float64}},
        family::Symbol;
        tau_bounds::Tuple{Real, Real} = (0.5, 2.0),
        bias_bounds::Tuple{Real, Real} = (-0.5, 0.5),
        self_damping_bounds::Tuple{Real, Real} = (1.0, 2.5),
        growth_bounds::Tuple{Real, Real} = (0.2, 1.5),
        immigration::AbstractVector{<:Real} = zeros(Float64, length(srn.variables)),
        rng::AbstractRNG = Xoshiro(1)
    )
    n = length(srn.variables)
    ns = length(Ws)
    if family === :sigmoid_additive
        tlo, thi = Float64(tau_bounds[1]), Float64(tau_bounds[2])
        blo, bhi = Float64(bias_bounds[1]), Float64(bias_bounds[2])
        reals = Vector{SignedSigmoidRealization}(undef, ns)
        for k in 1:ns
            tau_k = Float64[tlo + (thi - tlo) * rand(rng) for _ in 1:n]
            b_k = Float64[blo + (bhi - blo) * rand(rng) for _ in 1:n]
            reals[k] = signed_sigmoid_ode(
                srn; W = Ws[k], b = b_k, tau = tau_k,
                orientation = :src_dst, check_signs = false
            )
        end
        return RankedEnsemble{SignedSigmoidRealization}(srn, :sigmoid_additive, reals, Ws)
    elseif family === :glv
        dlo, dhi = Float64(self_damping_bounds[1]), Float64(self_damping_bounds[2])
        glo, ghi = Float64(growth_bounds[1]), Float64(growth_bounds[2])
        reals = Vector{LotkaVolterraRealization}(undef, ns)
        for k in 1:ns
            A_ts = permutedims(Ws[k])
            for i in 1:n
                if srn.signs[i, i] == 0 && !srn.indeterminate[i, i]
                    A_ts[i, i] = -(dlo + (dhi - dlo) * rand(rng))
                end
            end
            r_k = Float64[glo + (ghi - glo) * rand(rng) for _ in 1:n]
            reals[k] = lotka_volterra_realization(
                srn; r = r_k, A = A_ts, immigration = immigration,
                orientation = :target_src, check_signs = false
            )
        end
        return RankedEnsemble{LotkaVolterraRealization}(srn, :glv, reals, Ws)
    end
    throw(RealizationError("unsupported ensemble family :$family"))
end

# ==============================================================================
# 4. Gross-Feudel (2006) Generalized-Model Elasticity Jacobian Ensemble
# ==============================================================================

"""
    GeneralizedModelEnsemble

Ensemble of Gross & Feudel (2006) generalized-model local Jacobians
``J = \\mathrm{diag}(\\alpha) (G - L)`` constructed directly from equilibrium turnover
scales ``\\alpha_i > 0`` and sign-/rank-constrained response elasticities without choosing a
global nonlinear ODE formula (Section 16.4 of the ecosystem review).

# Fields
- `network::SignedRankedNetwork`: underlying signed/ranked network.
- `jacobians::Vector{Matrix{Float64}}`: sampled `[target, source]` Jacobians.
- `turnovers::Vector{Vector{Float64}}`: sampled turnover scales ``\\alpha``.
- `spectral_abscissas::Vector{Float64}`: ``\\max_k \\operatorname{Re} \\lambda_k(J)`` per sample.
- `reactivities::Vector{Float64}`: ``\\lambda_{\\max}((J + J^\\top)/2)`` per sample.
- `stable_fraction::Float64`: proportion of samples with ``\\max_k \\operatorname{Re}\\lambda_k(J) < 0``.
- `reactive_fraction::Float64`: proportion of samples with initial reactivity ``\\nu_0 > 0``.
"""
struct GeneralizedModelEnsemble
    network::SignedRankedNetwork
    jacobians::Vector{Matrix{Float64}}
    turnovers::Vector{Vector{Float64}}
    spectral_abscissas::Vector{Float64}
    reactivities::Vector{Float64}
    stable_fraction::Float64
    reactive_fraction::Float64
end

Base.length(gm::GeneralizedModelEnsemble) = length(gm.jacobians)

function Base.show(io::IO, gm::GeneralizedModelEnsemble)
    return print(
        io, "GeneralizedModelEnsemble(", length(gm.jacobians), " Jacobians, ",
        "stable=", round(100.0 * gm.stable_fraction; digits = 1), "%, ",
        "reactive=", round(100.0 * gm.reactive_fraction; digits = 1), "%)"
    )
end

"""
    generalized_model_ensemble(srn::SignedRankedNetwork;
                               n_samples = 100,
                               alpha_bounds = (0.2, 2.0),
                               elasticity_bounds = (0.1, 2.0),
                               self_loss_bounds = (1.0, 2.5),
                               indeterminate_bounds = (-2.0, 2.0),
                               rng = Xoshiro(1)) -> GeneralizedModelEnsemble

Generate a Gross & Feudel (2006) generalized-model ensemble of local Jacobians
``J_{ij} = \\alpha_i e_{ij}`` (`[target, source]`) whose off-diagonal elasticities respect
the edge signs and ordinal rank partial order of `srn`, paired with positive turnover scales
``\\alpha_i`` and self-loss elasticities ``\\mu_i``.
"""
function generalized_model_ensemble(
        srn::SignedRankedNetwork;
        n_samples::Integer = 100,
        alpha_bounds::Tuple{Real, Real} = (0.2, 2.0),
        elasticity_bounds::Tuple{Real, Real} = (0.1, 2.0),
        self_loss_bounds::Tuple{Real, Real} = (1.0, 2.5),
        indeterminate_bounds::Tuple{Real, Real} = (-2.0, 2.0),
        rng::AbstractRNG = Xoshiro(1)
    )::GeneralizedModelEnsemble
    ns = Int(n_samples)
    ns >= 1 || throw(RealizationError("n_samples must be >= 1, got $n_samples"))
    alo, ahi = Float64(alpha_bounds[1]), Float64(alpha_bounds[2])
    elo, ehi = Float64(elasticity_bounds[1]), Float64(elasticity_bounds[2])
    slo, shi = Float64(self_loss_bounds[1]), Float64(self_loss_bounds[2])
    ilo, ihi = Float64(indeterminate_bounds[1]), Float64(indeterminate_bounds[2])
    (0.0 < alo < ahi && 0.0 < elo < ehi && 0.0 < slo < shi && ilo < ihi) ||
        throw(RealizationError("invalid parameter bounds for generalized_model_ensemble"))

    Ws = _sample_order_polytope_weights(srn, ns, (elo, ehi), (ilo, ihi), rng)
    return _generalized_ensemble_from_weights(srn, Ws, (alo, ahi), (slo, shi), rng)
end

function _generalized_ensemble_from_weights(
        srn::SignedRankedNetwork,
        Ws::Vector{Matrix{Float64}},
        alpha_bounds::Tuple{Float64, Float64},
        self_loss_bounds::Tuple{Float64, Float64},
        rng::AbstractRNG
    )::GeneralizedModelEnsemble
    n = length(srn.variables)
    ns = length(Ws)
    alo, ahi = alpha_bounds
    slo, shi = self_loss_bounds

    jacs = Vector{Matrix{Float64}}(undef, ns)
    turns = Vector{Vector{Float64}}(undef, ns)
    absc = Vector{Float64}(undef, ns)
    reacts = Vector{Float64}(undef, ns)
    n_stab = 0
    n_react = 0

    for k in 1:ns
        alpha = Float64[alo + (ahi - alo) * rand(rng) for _ in 1:n]
        E_ts = permutedims(Ws[k])    # [target, source] elasticities
        for i in 1:n
            mu_i = slo + (shi - slo) * rand(rng)
            E_ts[i, i] = E_ts[i, i] - mu_i
        end
        J = Diagonal(alpha) * E_ts
        ev = eigvals(J)
        sa = maximum(real, ev)
        nu0 = maximum(eigvals(Symmetric(0.5 .* (J .+ J'))))
        jacs[k] = J
        turns[k] = alpha
        absc[k] = sa
        reacts[k] = nu0
        sa < 0.0 && (n_stab += 1)
        nu0 > 0.0 && (n_react += 1)
    end
    return GeneralizedModelEnsemble(
        srn, jacs, turns, absc, reacts, n_stab / ns, n_react / ns
    )
end
