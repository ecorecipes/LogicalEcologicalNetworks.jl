# Complete continuous ODE realization family for Boolean and multilevel ecological networks:
#   1. BooleCubeRealization (Eq. 15; Wittmann et al. 2009)
#   2. HillCubeRealization (Eqs. 17-18; ordinary & endpoint-normalized, plus BoolODE Eq. 27-29)
#   3. GlassSwitchingRealization (Eqs. 6-11; focal points, crossing times, Gouzé-Sari Filippov)
#   4. NetfluxHillRealization (Eqs. 22-26; Kraeutler-Saucerman with strict c^n < 1/2 check)
#   5. RecursiveLogisticRealization (Eqs. 32-34; Belgacem 2026 AST logistic + margin bound)
#   6. MendozaSQUADRealization (Eq. 13) & FuzzyMinMaxRealization (Eq. 14)
#   7. MultilevelRealization (Eq. 58; piecewise-multilinear & Thomas switching)
# Plus SciMLBase.ODEProblem lowering, ForwardDiff Jacobians, and pure-Julia RK4 / DP45 /
# event-driven switching integrators (strictly hard-ODE-solver-free, ADR 0009).

"""
    AbstractRealization

Abstract supertype for all continuous-time ODE realizations of logical, multilevel, signed,
or ranked ecological networks.

Every concrete realization implements:
- [`variable_names`](@ref)`(real) -> Vector{Symbol}`
- [`input_names`](@ref)`(real) -> Vector{Symbol}`
- [`nvars`](@ref)`(real) -> Int`
- [`evaluate_target`](@ref)`(real, x; inputs = nothing)`
- [`rhs`](@ref)`(real, x; inputs = nothing)`
- [`rhs!`](@ref)`(du, u, p, t)`
- [`jacobian`](@ref)`(real, x; inputs = nothing)`
- [`to_ode_problem`](@ref)`(real, u0, tspan; inputs = nothing) -> SciMLBase.ODEProblem`
- [`simulate_realization`](@ref)`(real, u0, tspan; ...) -> RealizationTrajectory`
"""
abstract type AbstractRealization end

"""
    network(real::AbstractRealization)

Return the underlying discrete/logical/signed network (`BooleanNetwork`,
`MultilevelNetwork`, or `SignedRankedNetwork`) associated with `real`.
"""
network(real::AbstractRealization) = real.network

"""
    variable_names(real::AbstractRealization) -> Vector{Symbol}

Return the ordered vector of continuous state variable symbols for `real`.
"""
variable_names(real::AbstractRealization)::Vector{Symbol} = real.network.variables

"""
    input_names(real::AbstractRealization) -> Vector{Symbol}

Return the ordered vector of exogenous input symbols for `real` (empty when no exogenous
inputs are present).
"""
input_names(real::AbstractRealization)::Vector{Symbol} = Symbol[]

"""
    nvars(real::AbstractRealization) -> Int

Return the number of continuous state variables in `real`.
"""
nvars(real::AbstractRealization)::Int = length(variable_names(real))

# Generic continuous-input resolution preserving element type (Float64, Rational, Dual)
function _resolve_cont_inputs(
        inp_names::Vector{Symbol},
        inputs,
        ::Type{T}
    )::Vector{T} where {T <: Real}
    m = length(inp_names)
    m == 0 && return T[]
    if inputs === nothing
        return zeros(T, m)
    elseif inputs isa AbstractVector{<:Real}
        length(inputs) == m ||
            throw(
            RealizationError(
                "inputs length ($(length(inputs))) must equal number of exogenous inputs ($m)"
            )
        )
        return T[convert(T, x) for x in inputs]
    elseif inputs isa NamedTuple
        known = Set(inp_names)
        for k in keys(inputs)
            k in known ||
                throw(RealizationError("unknown exogenous input :$k (expected subset of $inp_names)"))
        end
        return T[
            hasproperty(inputs, u) ? convert(T, getproperty(inputs, u)) : zero(T)
                for u in inp_names
        ]
    elseif inputs isa AbstractDict
        known = Set(inp_names)
        for k in keys(inputs)
            sym = Symbol(k)
            sym in known ||
                throw(RealizationError("unknown exogenous input :$sym (expected subset of $inp_names)"))
        end
        out = Vector{T}(undef, m)
        for (i, u) in enumerate(inp_names)
            if haskey(inputs, u)
                out[i] = convert(T, inputs[u])
            elseif haskey(inputs, String(u))
                out[i] = convert(T, inputs[String(u)])
            else
                out[i] = zero(T)
            end
        end
        return out
    end
    throw(
        RealizationError(
            "continuous inputs must be nothing, AbstractVector{<:Real}, NamedTuple, or AbstractDict; " *
                "got $(typeof(inputs))"
        )
    )
end

function _check_positive_vec(v::AbstractVector{<:Real}, n::Int, label::AbstractString)::Vector{Float64}
    length(v) == n ||
        throw(RealizationError("$label length ($(length(v))) must equal $n"))
    out = Vector{Float64}(undef, n)
    for i in 1:n
        val = Float64(v[i])
        (isfinite(val) && val > 0.0) ||
            throw(RealizationError("$label[$i] must be finite and strictly positive, got $(v[i])"))
        out[i] = val
    end
    return out
end

function _check_state_length(real::AbstractRealization, x::AbstractVector)
    n = nvars(real)
    length(x) == n ||
        throw(RealizationError("state vector length ($(length(x))) must equal nvars ($n)"))
    return n
end

# Exact O(2^d) multilinear folding of Eq. 15:
#   P(u) = sum_{b in {0,1}^d} B(b) * prod_{r=1}^d [b_r * u_r + (1 - b_r) * (1 - u_r)]
# Works exactly on Float64, Rational{BigInt}, and ForwardDiff.Dual.
function _multiaffine_eval(table::Vector{Bool}, vals::AbstractVector{T})::T where {T <: Real}
    d = length(vals)
    if d == 0
        return table[1] ? one(T) : zero(T)
    end
    len = length(table)
    buf = Vector{T}(undef, len)
    @inbounds for k in 1:len
        buf[k] = table[k] ? one(T) : zero(T)
    end
    cur = len
    @inbounds for r in 1:d
        u = vals[r]
        om = one(T) - u
        half = cur >> 1
        for m in 1:half
            buf[m] = om * buf[2 * m - 1] + u * buf[2 * m]
        end
        cur = half
    end
    return @inbounds buf[1]
end

@inline function _logistic_stable(z::T) where {T <: Real}
    zv = ForwardDiff.value(z)
    if zv >= 0.0
        return inv(one(T) + exp(-z))
    else
        ez = exp(z)
        return ez / (one(T) + ez)
    end
end

@inline function _normalized_squad_sigmoid(w::T, h::Float64) where {T <: Real}
    # Eq. 13 outer normalized sigmoid Phi_h(w) = (L_h(w) - L_h(0)) / (L_h(1) - L_h(0))
    l0 = _logistic_stable(-0.5 * h)
    l1 = _logistic_stable(0.5 * h)
    lw = _logistic_stable(h * (w - 0.5))
    return (lw - l0) / (l1 - l0)
end

# ==============================================================================
# 1. BooleCubeRealization (Eq. 15)
# ==============================================================================

"""
    BooleCubeRealization <: AbstractRealization

Canonical multi-affine polynomial ODE realization (Wittmann et al. 2009, Eq. 15):

```math
\\tau_i \\dot x_i = P_i(x, u) - x_i, \\qquad
P_i(u) = \\sum_{b \\in \\{0, 1\\}^{d_i}} B_i(b) \\prod_{r=1}^{d_i}
\\bigl[b_r u_r + (1 - b_r)(1 - u_r)\\bigr].
```

Syntax-invariant (depends solely on each rule's canonical truth table) and exact on
`Rational` / `Rational{BigInt}` inputs as well as `Float64` and `ForwardDiff.Dual`.
Construct with [`boole_cube`](@ref).
"""
struct BooleCubeRealization{T <: Real} <: AbstractRealization
    network::BooleanNetwork
    tau::Vector{T}
    reg_idxs::Vector{Vector{Int}}
end

input_names(r::BooleCubeRealization)::Vector{Symbol} = r.network.inputs

"""
    boole_cube(bn::BooleanNetwork; tau = ones(length(bn.variables))) -> BooleCubeRealization

Construct the canonical multi-affine [`BooleCubeRealization`](@ref) (Eq. 15) of `bn` with
relaxation time constants `tau` (positive real or rational vector of length `N`).
"""
function boole_cube(
        bn::BooleanNetwork;
        tau::AbstractVector{<:Real} = ones(Float64, length(bn.variables))
    )
    n = length(bn.variables)
    length(tau) == n ||
        throw(RealizationError("tau length ($(length(tau))) must equal nvars ($n)"))
    for i in 1:n
        (isfinite(tau[i]) && tau[i] > 0) ||
            throw(RealizationError("tau[$i] must be finite and strictly positive, got $(tau[i])"))
    end
    T = typeof(first(tau))
    tvec = T[t for t in tau]
    return BooleCubeRealization{T}(bn, tvec, _build_regulator_indices(bn))
end

function Base.show(io::IO, r::BooleCubeRealization)
    return print(io, "BooleCubeRealization(", nvars(r), " variables, tau=", r.tau, ")")
end

function evaluate_target(
        real::BooleCubeRealization,
        x::AbstractVector{<:Real};
        inputs = nothing
    )
    n = _check_state_length(real, x)
    T = eltype(x)
    u = _resolve_cont_inputs(real.network.inputs, inputs, T)
    out = Vector{T}(undef, n)
    for i in 1:n
        ridx = real.reg_idxs[i]
        d = length(ridx)
        vals = Vector{T}(undef, d)
        @inbounds for k in 1:d
            idx = ridx[k]
            vals[k] = idx > 0 ? x[idx] : u[-idx]
        end
        out[i] = _multiaffine_eval(real.network.rules[i].table, vals)
    end
    return out
end

function rhs(
        real::BooleCubeRealization{S},
        x::AbstractVector{T};
        inputs = nothing
    ) where {S <: Real, T <: Real}
    P = promote_type(S, T)
    xp = P[convert(P, v) for v in x]
    F = evaluate_target(real, xp; inputs = inputs)
    n = length(xp)
    out = Vector{P}(undef, n)
    @inbounds for i in 1:n
        out[i] = (F[i] - xp[i]) / real.tau[i]
    end
    return out
end

# ==============================================================================
# 2. HillCubeRealization (Eqs. 17-18) & BoolODE Promoter-Occupancy (Eqs. 27-29)
# ==============================================================================

function _resolve_edge_matrix_param(
        bn::BooleanNetwork,
        param,
        label::AbstractString
    )::Vector{Vector{Float64}}
    n = length(bn.variables)
    out = Vector{Vector{Float64}}(undef, n)
    if param isa Real
        v = Float64(param)
        (isfinite(v) && v > 0.0) ||
            throw(RealizationError("$label must be finite and positive, got $param"))
        for i in 1:n
            out[i] = fill(v, length(bn.rules[i].regulators))
        end
        return out
    elseif param isa AbstractDict
        default_val = get(param, :default, nothing)
        for i in 1:n
            tgt = bn.variables[i]
            regs = bn.rules[i].regulators
            vec = Vector{Float64}(undef, length(regs))
            for (k, reg) in enumerate(regs)
                raw = if haskey(param, (reg, tgt))
                    param[(reg, tgt)]
                elseif haskey(param, reg => tgt)
                    param[reg => tgt]
                elseif default_val !== nothing
                    default_val
                else
                    throw(
                        RealizationError(
                            "$label dict is missing entry for ($reg, $tgt) and no :default was supplied"
                        )
                    )
                end
                v = Float64(raw)
                (isfinite(v) && v > 0.0) ||
                    throw(RealizationError("$label for ($reg, $tgt) must be finite and positive, got $raw"))
                vec[k] = v
            end
            out[i] = vec
        end
        return out
    elseif param isa AbstractVector{<:AbstractVector{<:Real}}
        length(param) == n ||
            throw(RealizationError("$label outer length ($(length(param))) must equal $n"))
        for i in 1:n
            d = length(bn.rules[i].regulators)
            length(param[i]) == d ||
                throw(
                RealizationError(
                    "$label[$i] length ($(length(param[i]))) must equal in-degree $d of :$(bn.variables[i])"
                )
            )
            out[i] = _check_positive_vec(param[i], d, "$label[$i]")
        end
        return out
    end
    throw(
        RealizationError(
            "$label must be a positive scalar, Dict of edge parameters, or Vector{Vector{<:Real}}"
        )
    )
end

@inline function _hill_transform(z::T, n::Float64, k::Float64, normalized::Bool) where {T <: Real}
    zv = ForwardDiff.value(z)
    if zv < 0.0
        return zero(T)
    elseif zv == 0.0
        if n == 1.0
            base = z / (z + k)
            return normalized ? (1.0 + k) * base : base
        end
        return zero(T)
    end
    zn = z^n
    kn = k^n
    if normalized
        return ((1.0 + kn) * zn) / (zn + kn)
    else
        return zn / (zn + kn)
    end
end

"""
    HillCubeRealization <: AbstractRealization

Wittmann et al. (2009) ordinary (`normalized = false`, Eq. 17) or endpoint-normalized
(`normalized = true`, Eq. 18) HillCube realization:

```math
\\tau_i \\dot x_i = P_i\\bigl((h_{ij}(x_j))_{j \\in R_i}\\bigr) - x_i,
```

where ``h_{ij}(z) = z^{n_{ij}} / (z^{n_{ij}} + k_{ij}^{n_{ij}})`` (unnormalized) or
``\\widehat h_{ij}(z) = (1 + k_{ij}^{n_{ij}}) z^{n_{ij}} / (z^{n_{ij}} + k_{ij}^{n_{ij}})``
(endpoint-normalized so ``\\widehat h_{ij}(0) = 0`` and ``\\widehat h_{ij}(1) = 1``).

By default (`transform_inputs = false`), exogenous continuous inputs ``u_m \\in [0, 1]``
enter the multi-affine polynomial ``P_i`` linearly (matching Eq. 53 for the dryland
vegetation–soil–water model); set `transform_inputs = true` to apply the Hill transfer
function to exogenous inputs as well. Construct with [`hill_cube`](@ref).
"""
struct HillCubeRealization <: AbstractRealization
    network::BooleanNetwork
    n::Vector{Vector{Float64}}
    k::Vector{Vector{Float64}}
    tau::Vector{Float64}
    normalized::Bool
    transform_inputs::Bool
    reg_idxs::Vector{Vector{Int}}
end

input_names(r::HillCubeRealization)::Vector{Symbol} = r.network.inputs

"""
    hill_cube(bn::BooleanNetwork;
              n = 3.0,
              k = 0.5,
              tau = ones(length(bn.variables)),
              normalized = true,
              transform_inputs = false) -> HillCubeRealization

Construct a [`HillCubeRealization`](@ref) (Eq. 17 when `normalized = false`, Eq. 18 when
`normalized = true`) of `bn`. `n` and `k` may be positive scalars, dictionaries mapping
`(reg, target)` (with optional `:default`), or nested `Vector{Vector{<:Real}}` aligned with
each rule's `regulators`.
"""
function hill_cube(
        bn::BooleanNetwork;
        n = 3.0,
        k = 0.5,
        tau::AbstractVector{<:Real} = ones(Float64, length(bn.variables)),
        normalized::Bool = true,
        transform_inputs::Bool = false
    )::HillCubeRealization
    nv = length(bn.variables)
    n_vec = _resolve_edge_matrix_param(bn, n, "n")
    k_vec = _resolve_edge_matrix_param(bn, k, "k")
    tau_vec = _check_positive_vec(tau, nv, "tau")
    return HillCubeRealization(
        bn, n_vec, k_vec, tau_vec, normalized, transform_inputs, _build_regulator_indices(bn)
    )
end

function Base.show(io::IO, r::HillCubeRealization)
    kind = r.normalized ? "normalized" : "ordinary"
    return print(io, "HillCubeRealization(", kind, ", ", nvars(r), " variables)")
end

function evaluate_target(
        real::HillCubeRealization,
        x::AbstractVector{<:Real};
        inputs = nothing
    )
    nv = _check_state_length(real, x)
    T = promote_type(eltype(x), Float64)
    u = _resolve_cont_inputs(real.network.inputs, inputs, T)
    out = Vector{T}(undef, nv)
    for i in 1:nv
        ridx = real.reg_idxs[i]
        d = length(ridx)
        vals = Vector{T}(undef, d)
        ni = real.n[i]
        ki = real.k[i]
        @inbounds for j in 1:d
            idx = ridx[j]
            if idx > 0
                vals[j] = _hill_transform(convert(T, x[idx]), ni[j], ki[j], real.normalized)
            else
                uv = u[-idx]
                vals[j] = real.transform_inputs ?
                    _hill_transform(uv, ni[j], ki[j], real.normalized) : uv
            end
        end
        out[i] = _multiaffine_eval(real.network.rules[i].table, vals)
    end
    return out
end

function rhs(
        real::HillCubeRealization,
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
    boolode_target(bn::BooleanNetwork, p::AbstractVector{<:Real};
                   n = 3.0, k = 0.5, inputs = nothing,
                   transform_inputs = true) -> Vector

Evaluate the direct BoolODE thermodynamic promoter-occupancy transcriptional target
(Pratapa et al. 2020, Eq. 27):

```math
F_i(p) = \\frac{\\sum_{S \\subseteq R_i} B_i(\\mathbf{1}_S) \\prod_{j \\in S} a_{ij}}
{\\sum_{T \\subseteq R_i} \\prod_{j \\in T} a_{ij}}, \\qquad
a_{ij} = (p_j / K_{ij})^{n_{ij}}.
```

By Eq. 28, this expression is **algebraically identical** to the unnormalized HillCube
target [`hill_cube`](@ref)`(bn; n, k, normalized = false, transform_inputs = true)` at
every positive state vector `p`.
"""
function boolode_target(
        bn::BooleanNetwork,
        p::AbstractVector{<:Real};
        n = 3.0,
        k = 0.5,
        inputs = nothing,
        transform_inputs::Bool = true
    )
    nv = length(bn.variables)
    length(p) == nv ||
        throw(RealizationError("protein vector length ($(length(p))) must equal $nv"))
    n_vec = _resolve_edge_matrix_param(bn, n, "n")
    k_vec = _resolve_edge_matrix_param(bn, k, "k")
    reg_idxs = _build_regulator_indices(bn)
    T = promote_type(eltype(p), Float64)
    u = _resolve_cont_inputs(bn.inputs, inputs, T)
    out = Vector{T}(undef, nv)

    for i in 1:nv
        ridx = reg_idxs[i]
        d = length(ridx)
        tbl = bn.rules[i].table
        if d == 0
            out[i] = tbl[1] ? one(T) : zero(T)
            continue
        end
        a = Vector{T}(undef, d)
        use_ratio = trues(d)
        @inbounds for j in 1:d
            idx = ridx[j]
            if idx > 0
                val = convert(T, p[idx])
                a[j] = ForwardDiff.value(val) <= 0.0 ? zero(T) : (val / k_vec[i][j])^n_vec[i][j]
            else
                uv = u[-idx]
                if transform_inputs
                    a[j] = ForwardDiff.value(uv) <= 0.0 ? zero(T) : (uv / k_vec[i][j])^n_vec[i][j]
                else
                    # For untransformed linear input u in [0, 1], weight a = u / (1 - u)
                    use_ratio[j] = false
                    a[j] = uv
                end
            end
        end
        num = zero(T)
        den = zero(T)
        nrows = 1 << d
        @inbounds for mask in 0:(nrows - 1)
            prod_w = one(T)
            for j in 1:d
                bit = ((mask >> (j - 1)) & 1) == 1
                if use_ratio[j]
                    bit && (prod_w *= a[j])
                else
                    prod_w *= (bit ? a[j] : (one(T) - a[j]))
                end
            end
            den += prod_w
            tbl[mask + 1] && (num += prod_w)
        end
        out[i] = num / den
    end
    return out
end

# ==============================================================================
# 3. GlassSwitchingRealization (Eqs. 6-11) & Gouzé-Sari (2002) Filippov Diagnostics
# ==============================================================================

"""
    GlassSwitchingRealization <: AbstractRealization

Piecewise-affine Glass–Kauffman switching ODE realization (Eqs. 6–11):

```math
s_j(x_j) = H(x_j - \\theta_j), \\qquad
\\dot x_i = \\ell_i + (u_i - \\ell_i) B_i(s(x)) - \\gamma_i x_i.
```

Supports analytical focal points ([`focal_point`](@ref)), exact analytical threshold
crossing times ([`next_threshold_crossing`](@ref), Eq. 9), event-driven integration, and
Gouzé–Sari (2002) Filippov singular-interface / sliding-mode diagnostics
([`filippov_check`](@ref)). Construct with [`glass_switching`](@ref).
"""
struct GlassSwitchingRealization <: AbstractRealization
    network::BooleanNetwork
    low::Vector{Float64}
    high::Vector{Float64}
    decay::Vector{Float64}
    threshold::Vector{Float64}
    reg_idxs::Vector{Vector{Int}}
end

input_names(r::GlassSwitchingRealization)::Vector{Symbol} = r.network.inputs

"""
    glass_switching(bn::BooleanNetwork;
                    low = zeros(length(bn.variables)),
                    high = ones(length(bn.variables)),
                    decay = ones(length(bn.variables)),
                    threshold = fill(0.5, length(bn.variables))) -> GlassSwitchingRealization

Construct a [`GlassSwitchingRealization`](@ref) (Eq. 6) requiring
``0 \\le \\ell_i < u_i``, ``\\gamma_i > 0``, and ``\\theta_i > 0`` for every node `i`.
"""
function glass_switching(
        bn::BooleanNetwork;
        low::AbstractVector{<:Real} = zeros(Float64, length(bn.variables)),
        high::AbstractVector{<:Real} = ones(Float64, length(bn.variables)),
        decay::AbstractVector{<:Real} = ones(Float64, length(bn.variables)),
        threshold::AbstractVector{<:Real} = fill(0.5, length(bn.variables))
    )::GlassSwitchingRealization
    nv = length(bn.variables)
    length(low) == nv || throw(RealizationError("low length must equal $nv"))
    length(high) == nv || throw(RealizationError("high length must equal $nv"))
    lo = Float64[Float64(x) for x in low]
    hi = Float64[Float64(x) for x in high]
    for i in 1:nv
        (isfinite(lo[i]) && isfinite(hi[i]) && 0.0 <= lo[i] < hi[i]) ||
            throw(RealizationError("require 0 <= low[$i] < high[$i], got ($(lo[i]), $(hi[i]))"))
    end
    dec = _check_positive_vec(decay, nv, "decay")
    thr = _check_positive_vec(threshold, nv, "threshold")
    return GlassSwitchingRealization(bn, lo, hi, dec, thr, _build_regulator_indices(bn))
end

function Base.show(io::IO, r::GlassSwitchingRealization)
    return print(io, "GlassSwitchingRealization(", nvars(r), " variables)")
end

function _glass_domain(real::GlassSwitchingRealization, x::AbstractVector{<:Real})::Vector{Bool}
    nv = nvars(real)
    return Bool[ForwardDiff.value(x[i]) >= real.threshold[i] for i in 1:nv]
end

"""
    focal_point(real::GlassSwitchingRealization, domain::AbstractVector{Bool};
                inputs = nothing) -> Vector{Float64}

Compute the exact affine focal point ``\\phi_i(D) = (\\ell_i + (u_i - \\ell_i) B_i(D)) / \\gamma_i``
(Eqs. 8 & 11) in switching domain `domain`.
"""
function focal_point(
        real::GlassSwitchingRealization,
        domain::AbstractVector{Bool};
        inputs = nothing
    )::Vector{Float64}
    nv = nvars(real)
    length(domain) == nv ||
        throw(RealizationError("domain length ($(length(domain))) must equal $nv"))
    inp = _resolve_bool_inputs(real.network, inputs)
    phi = Vector{Float64}(undef, nv)
    @inbounds for i in 1:nv
        b = _eval_rule_table(real.network.rules[i], real.reg_idxs[i], domain, inp)
        prod_rate = b ? real.high[i] : real.low[i]
        phi[i] = prod_rate / real.decay[i]
    end
    return phi
end

function evaluate_target(
        real::GlassSwitchingRealization,
        x::AbstractVector{<:Real};
        inputs = nothing
    )
    _check_state_length(real, x)
    dom = _glass_domain(real, x)
    return focal_point(real, dom; inputs = inputs)
end

function rhs(
        real::GlassSwitchingRealization,
        x::AbstractVector{<:Real};
        inputs = nothing
    )
    nv = _check_state_length(real, x)
    T = promote_type(eltype(x), Float64)
    dom = _glass_domain(real, x)
    phi = focal_point(real, dom; inputs = inputs)
    out = Vector{T}(undef, nv)
    @inbounds for i in 1:nv
        out[i] = real.decay[i] * (phi[i] - convert(T, x[i]))
    end
    return out
end

"""
    next_threshold_crossing(real::GlassSwitchingRealization,
                            x0::AbstractVector{<:Real},
                            domain::AbstractVector{Bool};
                            inputs = nothing) -> NamedTuple

Compute the exact analytical earliest threshold-crossing time (Eq. 9):

```math
T_i = \\frac{1}{\\gamma_i} \\log\\frac{x_i(t_0) - \\phi_i(D)}{\\theta_i - \\phi_i(D)},
```

across all coordinates `i` whose threshold ``\\theta_i`` lies strictly between ``x_i(t_0)``
and focal point ``\\phi_i(D)``. Returns `(time, coord, new_bit, state, focal_point)`; when
the focal point lies within `domain`, `time == Inf` and `coord == 0`.
"""
function next_threshold_crossing(
        real::GlassSwitchingRealization,
        x0::AbstractVector{<:Real},
        domain::AbstractVector{Bool};
        inputs = nothing
    )
    nv = _check_state_length(real, x0)
    x = Float64[Float64(v) for v in x0]
    phi = focal_point(real, domain; inputs = inputs)
    best_t = Inf
    best_i = 0
    best_bit = false
    for i in 1:nv
        th = real.threshold[i]
        xi = x[i]
        pi = phi[i]
        if !domain[i] && pi > th && xi <= th
            ratio = (xi - pi) / (th - pi)
            t_cand = ratio <= 1.0 ? 0.0 : log(ratio) / real.decay[i]
            if t_cand < best_t
                best_t = t_cand
                best_i = i
                best_bit = true
            end
        elseif domain[i] && pi < th && xi >= th
            ratio = (xi - pi) / (th - pi)
            t_cand = ratio <= 1.0 ? 0.0 : log(ratio) / real.decay[i]
            if t_cand < best_t
                best_t = t_cand
                best_i = i
                best_bit = false
            end
        end
    end
    x_cross = if isfinite(best_t)
        Float64[
            phi[j] + (x[j] - phi[j]) * exp(-real.decay[j] * best_t) for j in 1:nv
        ]
    else
        copy(phi)
    end
    if best_i > 0
        x_cross[best_i] = real.threshold[best_i]
    end
    return (
        time = best_t,
        coord = best_i,
        new_bit = best_bit,
        state = x_cross,
        focal_point = phi,
    )
end

"""
    FilippovWallReport

Gouzé–Sari (2002) Filippov differential-inclusion diagnostic for a switching hyperplane
``x_k = \\theta_k`` separating adjacent domains ``D^-`` (`s_k = false`) and ``D^+``
(`s_k = true`) of a [`GlassSwitchingRealization`](@ref).

# Fields
- `coord::Int`: switching variable index `k`.
- `variable::Symbol`: switching variable symbol.
- `domain_minus::Vector{Bool}`, `domain_plus::Vector{Bool}`: adjacent Boolean domains.
- `v_minus::Float64`, `v_plus::Float64`: normal velocities on each side of the interface.
- `classification::Symbol`: `:transparent`, `:attracting` (sliding surface), or `:repelling`.
- `filippov_weight::Union{Nothing, Float64}`: convex-hull weight ``\\alpha \\in (0, 1)``
  satisfying ``(1 - \\alpha) v_k^- + \\alpha v_k^+ = 0`` on attracting/repelling walls.
- `sliding_focal::Union{Nothing, Vector{Float64}}`: Filippov convex-hull focal point
  ``(1 - \\alpha)\\phi(D^-) + \\alpha\\phi(D^+)`` on the switching hyperplane.
- `has_singular_equilibrium::Bool`: `true` if `sliding_focal` lies inside the wall facet,
  certifying a threshold-located Filippov singular equilibrium.
"""
struct FilippovWallReport
    coord::Int
    variable::Symbol
    domain_minus::Vector{Bool}
    domain_plus::Vector{Bool}
    v_minus::Float64
    v_plus::Float64
    classification::Symbol
    filippov_weight::Union{Nothing, Float64}
    sliding_focal::Union{Nothing, Vector{Float64}}
    has_singular_equilibrium::Bool
end

function Base.show(io::IO, r::FilippovWallReport)
    return print(
        io, "FilippovWallReport(:", r.variable, ", :", r.classification,
        ", singular_eq=", r.has_singular_equilibrium, ")"
    )
end

"""
    filippov_check(real::GlassSwitchingRealization, domain_minus, domain_plus, coord;
                   inputs = nothing) -> FilippovWallReport
    filippov_check(real::GlassSwitchingRealization;
                   inputs = nothing, max_vars = 12) -> Vector{FilippovWallReport}

Perform a Gouzé–Sari (2002) Filippov singular-interface and sliding-mode check on a single
switching wall or across all ``N 2^{N-1}`` walls of `real`.
"""
function filippov_check(
        real::GlassSwitchingRealization,
        domain_minus::AbstractVector{Bool},
        domain_plus::AbstractVector{Bool},
        coord::Integer;
        inputs = nothing
    )::FilippovWallReport
    nv = nvars(real)
    k = Int(coord)
    (1 <= k <= nv) || throw(RealizationError("coord $k out of bounds 1:$nv"))
    dm = Bool[v for v in domain_minus]
    dp = Bool[v for v in domain_plus]
    (!dm[k] && dp[k]) ||
        throw(RealizationError("domain_minus[$k] must be false and domain_plus[$k] must be true"))
    phi_m = focal_point(real, dm; inputs = inputs)
    phi_p = focal_point(real, dp; inputs = inputs)
    th = real.threshold[k]
    vm = real.decay[k] * (phi_m[k] - th)
    vp = real.decay[k] * (phi_p[k] - th)

    cls = if vm > 0.0 && vp < 0.0
        :attracting
    elseif vm < 0.0 && vp > 0.0
        :repelling
    else
        :transparent
    end

    if cls === :transparent
        return FilippovWallReport(
            k, real.network.variables[k], dm, dp, vm, vp, cls, nothing, nothing, false
        )
    end
    alpha = vm / (vm - vp)
    sf = Float64[(1.0 - alpha) * phi_m[j] + alpha * phi_p[j] for j in 1:nv]
    sf[k] = th
    in_facet = true
    for j in 1:nv
        j == k && continue
        if (!dm[j] && sf[j] > real.threshold[j]) || (dm[j] && sf[j] < real.threshold[j])
            in_facet = false
            break
        end
    end
    return FilippovWallReport(
        k, real.network.variables[k], dm, dp, vm, vp, cls, alpha, sf, in_facet
    )
end

function filippov_check(
        real::GlassSwitchingRealization;
        inputs = nothing,
        max_vars::Integer = 12
    )::Vector{FilippovWallReport}
    nv = nvars(real)
    nv <= max_vars ||
        throw(RealizationError("filippov_check all-walls audit exceeds max_vars=$max_vars"))
    reports = FilippovWallReport[]
    nstates = 1 << nv
    for k in 1:nv
        bit = 1 << (k - 1)
        for mask in 0:(nstates - 1)
            (mask & bit) == 0 || continue
            dm = _mask_to_boolvec(mask, nv)
            dp = _mask_to_boolvec(mask | bit, nv)
            push!(reports, filippov_check(real, dm, dp, k; inputs = inputs))
        end
    end
    return reports
end

# ==============================================================================
# 4. NetfluxHillRealization (Eqs. 22-26; Kraeutler, Soltis & Saucerman 2010)
# ==============================================================================

function _netflux_hill_params(n::Float64, ec50::Float64)::Tuple{Float64, Float64}
    (isfinite(n) && n > 0.0) ||
        throw(RealizationError("Netflux Hill exponent n must be finite and positive, got $n"))
    (isfinite(ec50) && 0.0 < ec50 < 1.0) ||
        throw(RealizationError("Netflux ec50 must lie strictly in (0, 1), got $ec50"))
    cn = ec50^n
    cn < 0.5 ||
        throw(
        RealizationError(
            "Netflux normalized-Hill parameterization requires ec50^n < 1/2 (Eq. 23); " *
                "got ec50=$ec50, n=$n => ec50^n=$cn >= 0.5"
        )
    )
    beta = (cn - 1.0) / (2.0 * cn - 1.0)
    kn = beta - 1.0
    return beta, kn
end

@inline function _netflux_H(x::T, n::Float64, beta::Float64, kn::Float64) where {T <: Real}
    xv = ForwardDiff.value(x)
    if xv <= 0.0
        return zero(T)
    end
    xn = x^n
    raw = (beta * xn) / (kn + xn)
    return ForwardDiff.value(raw) > 1.0 ? one(T) : raw
end

# Extract top-level OR reaction clauses from an AST without simplifying duplicates/tautologies.
function _netflux_clauses(e::BooleanExpr)::Vector{BooleanExpr}
    if e isa BoolOr
        out = BooleanExpr[]
        for a in e.args
            append!(out, _netflux_clauses(a))
        end
        return out
    end
    return BooleanExpr[e]
end

# Flatten a conjunction clause into its factors (preserving duplicates like A & A).
function _netflux_conjuncts(e::BooleanExpr)::Vector{BooleanExpr}
    if e isa BoolAnd
        out = BooleanExpr[]
        for a in e.args
            append!(out, _netflux_conjuncts(a))
        end
        return out
    end
    return BooleanExpr[e]
end

"""
    NetfluxHillRealization <: AbstractRealization

Kraeutler–Soltis–Saucerman (2010) / Netflux normalized-Hill reaction-clause ODE
realization (Eqs. 22–26):

```math
H(x) = \\frac{\\beta x^n}{K^n + x^n}, \\qquad
\\beta = \\frac{c^n - 1}{2 c^n - 1}, \\qquad
K = (\\beta - 1)^{1/n}, \\qquad c^n < \\tfrac{1}{2},
```

```math
R_r = \\frac{\\prod_{\\ell=1}^{m} L_{r\\ell}}{w_r^{m-1}}, \\qquad
F_i = 1 - \\prod_{r \\to i} (1 - R_r), \\qquad
\\tau_i \\dot y_i = Y_{\\max, i} F_i(y) - y_i.
```

Strictly enforces ``c^n < 1/2`` (throwing [`RealizationError`](@ref) otherwise) and compiles
explicit AST reaction clauses (hence syntax-sensitive on non-disjoint or duplicated clauses).
Construct with [`netflux_hill`](@ref).
"""
struct NetfluxHillRealization <: AbstractRealization
    network::BooleanNetwork
    clauses::Vector{Vector{BooleanExpr}}
    n::Float64
    ec50::Float64
    beta::Float64
    kn::Float64
    clause_weights::Vector{Vector{Float64}}
    ymax::Vector{Float64}
    tau::Vector{Float64}
    transform_inputs::Bool
    var_index::Dict{Symbol, Int}
    inp_index::Dict{Symbol, Int}
end

input_names(r::NetfluxHillRealization)::Vector{Symbol} = r.network.inputs

"""
    netflux_hill(bn::BooleanNetwork;
                 n = 1.4,
                 ec50 = 0.5,
                 w = 1.0,
                 ymax = 1.0,
                 tau = ones(length(bn.variables)),
                 clause_weights = nothing,
                 transform_inputs = true) -> NetfluxHillRealization

Construct a [`NetfluxHillRealization`](@ref) (Eqs. 22–26). Throws
[`RealizationError`](@ref) if ``\\mathrm{ec50}^n \\ge 1/2`` or if any weight/rate bound is
violated.
"""
function netflux_hill(
        bn::BooleanNetwork;
        n::Real = 1.4,
        ec50::Real = 0.5,
        w::Real = 1.0,
        ymax = 1.0,
        tau::AbstractVector{<:Real} = ones(Float64, length(bn.variables)),
        clause_weights::Union{Nothing, AbstractVector{<:AbstractVector{<:Real}}} = nothing,
        transform_inputs::Bool = true
    )::NetfluxHillRealization
    nf = Float64(n)
    cf = Float64(ec50)
    beta, kn = _netflux_hill_params(nf, cf)
    wf = Float64(w)
    (isfinite(wf) && 0.0 <= wf <= 1.0) ||
        throw(RealizationError("Netflux reaction weight w must lie in [0, 1], got $w"))

    nv = length(bn.variables)
    ym = if ymax isa Real
        v = Float64(ymax)
        (isfinite(v) && v >= 0.0) ||
            throw(RealizationError("Netflux ymax must be finite and non-negative, got $ymax"))
        fill(v, nv)
    else
        length(ymax) == nv ||
            throw(RealizationError("ymax length ($(length(ymax))) must equal $nv"))
        v = Float64[Float64(x) for x in ymax]
        all(x -> isfinite(x) && x >= 0.0, v) ||
            throw(RealizationError("Netflux ymax entries must be finite and non-negative"))
        v
    end
    tau_vec = _check_positive_vec(tau, nv, "tau")

    clauses = Vector{Vector{BooleanExpr}}(undef, nv)
    cweights = Vector{Vector{Float64}}(undef, nv)
    for i in 1:nv
        r = bn.rules[i]
        ex = r.expr === nothing ? dnf_expr(r.table, r.regulators) : r.expr
        cls = _netflux_clauses(ex)
        clauses[i] = cls
        if clause_weights === nothing
            cweights[i] = fill(wf, length(cls))
        else
            length(clause_weights) == nv ||
                throw(RealizationError("clause_weights outer length must equal $nv"))
            length(clause_weights[i]) == length(cls) ||
                throw(
                RealizationError(
                    "clause_weights[$i] length ($(length(clause_weights[i]))) must equal " *
                        "number of clauses ($(length(cls))) for :$(bn.variables[i])"
                )
            )
            wv = Float64[Float64(x) for x in clause_weights[i]]
            all(x -> isfinite(x) && 0.0 <= x <= 1.0, wv) ||
                throw(RealizationError("clause_weights[$i] entries must lie in [0, 1]"))
            cweights[i] = wv
        end
    end

    v_idx = Dict{Symbol, Int}(v => i for (i, v) in enumerate(bn.variables))
    u_idx = Dict{Symbol, Int}(u => j for (j, u) in enumerate(bn.inputs))
    return NetfluxHillRealization(
        bn, clauses, nf, cf, beta, kn, cweights, ym, tau_vec, transform_inputs, v_idx, u_idx
    )
end

function Base.show(io::IO, r::NetfluxHillRealization)
    return print(
        io, "NetfluxHillRealization(", nvars(r), " variables, n=", r.n,
        ", ec50=", r.ec50, ")"
    )
end

function _eval_netflux_subexpr(
        real::NetfluxHillRealization,
        e::BooleanExpr,
        x::AbstractVector{T},
        u::AbstractVector{T}
    )::T where {T <: Real}
    if e isa BoolConst
        return e.value ? one(T) : zero(T)
    elseif e isa BoolVar
        if haskey(real.var_index, e.name)
            return _netflux_H(x[real.var_index[e.name]], real.n, real.beta, real.kn)
        else
            uv = u[real.inp_index[e.name]]
            return real.transform_inputs ?
                _netflux_H(uv, real.n, real.beta, real.kn) : uv
        end
    elseif e isa BoolNot
        return one(T) - _eval_netflux_subexpr(real, e.arg, x, u)
    elseif e isa BoolAnd
        acc = one(T)
        for a in e.args
            acc *= _eval_netflux_subexpr(real, a, x, u)
        end
        return acc
    elseif e isa BoolOr
        prod_comp = one(T)
        for a in e.args
            prod_comp *= (one(T) - _eval_netflux_subexpr(real, a, x, u))
        end
        return one(T) - prod_comp
    elseif e isa BoolXor
        a = _eval_netflux_subexpr(real, e.lhs, x, u)
        b = _eval_netflux_subexpr(real, e.rhs, x, u)
        return a * (one(T) - b) + (one(T) - a) * b
    end
    throw(RealizationError("unsupported BooleanExpr node $(typeof(e))"))
end

function evaluate_target(
        real::NetfluxHillRealization,
        x::AbstractVector{<:Real};
        inputs = nothing
    )
    nv = _check_state_length(real, x)
    T = promote_type(eltype(x), Float64)
    xt = T[convert(T, v) for v in x]
    u = _resolve_cont_inputs(real.network.inputs, inputs, T)
    out = Vector{T}(undef, nv)
    for i in 1:nv
        cls = real.clauses[i]
        ws = real.clause_weights[i]
        prod_comp = one(T)
        for r in eachindex(cls)
            wr = ws[r]
            if wr == 0.0
                continue
            end
            # Eq. 24: each literal carries w_r and dividing by w_r^(m-1) applies w_r once.
            factors = _netflux_conjuncts(cls[r])
            m = length(factors)
            lit_prod = one(T)
            for f in factors
                lit_prod *= (wr * _eval_netflux_subexpr(real, f, xt, u))
            end
            rr = m == 1 ? lit_prod : lit_prod / (wr^(m - 1))
            prod_comp *= (one(T) - rr)
        end
        out[i] = one(T) - prod_comp
    end
    return out
end

function rhs(
        real::NetfluxHillRealization,
        x::AbstractVector{<:Real};
        inputs = nothing
    )
    T = promote_type(eltype(x), Float64)
    F = evaluate_target(real, x; inputs = inputs)
    nv = length(F)
    out = Vector{T}(undef, nv)
    @inbounds for i in 1:nv
        out[i] = (real.ymax[i] * F[i] - convert(T, x[i])) / real.tau[i]
    end
    return out
end

# ==============================================================================
# 5. RecursiveLogisticRealization (Eqs. 32-34; Belgacem 2026)
# ==============================================================================

"""
    RecursiveLogisticRealization <: AbstractRealization

Belgacem (2026) recursive product-of-logistics ODE realization (Eqs. 32–34):

```math
s_j(x_j) = \\frac{1}{1 + e^{-\\lambda (x_j - \\theta_j)}}, \\qquad
T(\\neg \\varphi) = 1 - T(\\varphi), \\qquad
T(\\varphi \\land \\psi) = T(\\varphi) T(\\psi), \\qquad
T(\\varphi \\lor \\psi) = 1 - [1 - T(\\varphi)][1 - T(\\psi)],
```

```math
\\dot x_i = \\kappa_i T(\\varphi_i)(x) - \\gamma_i x_i.
```

Preserves the exact formula AST so Boolean-equivalent rewrites such as `A & (B | C)` vs
`(A & B) | (A & C)` (Eq. 33) can be audited directly. Construct with
[`recursive_logistic`](@ref) and inspect the Eq. 34 exponential fixed-point margin bound
with [`belgacem_margin_bound`](@ref).
"""
struct RecursiveLogisticRealization <: AbstractRealization
    network::BooleanNetwork
    exprs::Vector{BooleanExpr}
    lambda::Float64
    theta::Vector{Float64}
    input_theta::Vector{Float64}
    kappa::Vector{Float64}
    gamma::Vector{Float64}
    transform_inputs::Bool
    var_index::Dict{Symbol, Int}
    inp_index::Dict{Symbol, Int}
end

input_names(r::RecursiveLogisticRealization)::Vector{Symbol} = r.network.inputs

"""
    recursive_logistic(bn::BooleanNetwork;
                       lambda = 10.0,
                       theta = fill(0.5, length(bn.variables)),
                       input_theta = fill(0.5, length(bn.inputs)),
                       kappa = ones(length(bn.variables)),
                       gamma = ones(length(bn.variables)),
                       transform_inputs = true) -> RecursiveLogisticRealization

Construct a [`RecursiveLogisticRealization`](@ref) (Eqs. 32–34) with shared steepness
`lambda > 0`, regulator thresholds `theta` (scalar or vector), production scales `kappa`,
and decay rates `gamma`.
"""
function recursive_logistic(
        bn::BooleanNetwork;
        lambda::Real = 10.0,
        theta = fill(0.5, length(bn.variables)),
        input_theta = fill(0.5, length(bn.inputs)),
        kappa::AbstractVector{<:Real} = ones(Float64, length(bn.variables)),
        gamma::AbstractVector{<:Real} = ones(Float64, length(bn.variables)),
        transform_inputs::Bool = true
    )::RecursiveLogisticRealization
    lam = Float64(lambda)
    (isfinite(lam) && lam > 0.0) ||
        throw(RealizationError("lambda must be finite and strictly positive, got $lambda"))
    nv = length(bn.variables)
    ni = length(bn.inputs)
    th_vec = if theta isa Real
        v = Float64(theta)
        isfinite(v) || throw(RealizationError("theta must be finite, got $theta"))
        fill(v, nv)
    else
        length(theta) == nv ||
            throw(RealizationError("theta length ($(length(theta))) must equal $nv"))
        v = Float64[Float64(x) for x in theta]
        all(isfinite, v) || throw(RealizationError("theta entries must be finite"))
        v
    end
    ith_vec = if input_theta isa Real
        v = Float64(input_theta)
        isfinite(v) || throw(RealizationError("input_theta must be finite"))
        fill(v, ni)
    else
        length(input_theta) == ni ||
            throw(RealizationError("input_theta length ($(length(input_theta))) must equal $ni"))
        v = Float64[Float64(x) for x in input_theta]
        all(isfinite, v) || throw(RealizationError("input_theta entries must be finite"))
        v
    end
    kap = _check_positive_vec(kappa, nv, "kappa")
    gam = _check_positive_vec(gamma, nv, "gamma")

    exprs = Vector{BooleanExpr}(undef, nv)
    for i in 1:nv
        r = bn.rules[i]
        exprs[i] = r.expr === nothing ? dnf_expr(r.table, r.regulators) : r.expr
    end
    v_idx = Dict{Symbol, Int}(v => i for (i, v) in enumerate(bn.variables))
    u_idx = Dict{Symbol, Int}(u => j for (j, u) in enumerate(bn.inputs))
    return RecursiveLogisticRealization(
        bn, exprs, lam, th_vec, ith_vec, kap, gam, transform_inputs, v_idx, u_idx
    )
end

function Base.show(io::IO, r::RecursiveLogisticRealization)
    return print(
        io, "RecursiveLogisticRealization(", nvars(r), " variables, lambda=", r.lambda, ")"
    )
end

function _eval_logistic_ast(
        real::RecursiveLogisticRealization,
        e::BooleanExpr,
        x::AbstractVector{T},
        u::AbstractVector{T}
    )::T where {T <: Real}
    if e isa BoolConst
        return e.value ? one(T) : zero(T)
    elseif e isa BoolVar
        if haskey(real.var_index, e.name)
            idx = real.var_index[e.name]
            return _logistic_stable(real.lambda * (x[idx] - real.theta[idx]))
        else
            idx = real.inp_index[e.name]
            uv = u[idx]
            return real.transform_inputs ?
                _logistic_stable(real.lambda * (uv - real.input_theta[idx])) : uv
        end
    elseif e isa BoolNot
        return one(T) - _eval_logistic_ast(real, e.arg, x, u)
    elseif e isa BoolAnd
        acc = one(T)
        for a in e.args
            acc *= _eval_logistic_ast(real, a, x, u)
        end
        return acc
    elseif e isa BoolOr
        prod_comp = one(T)
        for a in e.args
            prod_comp *= (one(T) - _eval_logistic_ast(real, a, x, u))
        end
        return one(T) - prod_comp
    elseif e isa BoolXor
        a = _eval_logistic_ast(real, e.lhs, x, u)
        b = _eval_logistic_ast(real, e.rhs, x, u)
        return a * (one(T) - b) + (one(T) - a) * b
    end
    throw(RealizationError("unsupported BooleanExpr node $(typeof(e))"))
end

function evaluate_target(
        real::RecursiveLogisticRealization,
        x::AbstractVector{<:Real};
        inputs = nothing
    )
    nv = _check_state_length(real, x)
    T = promote_type(eltype(x), Float64)
    xt = T[convert(T, v) for v in x]
    u = _resolve_cont_inputs(real.network.inputs, inputs, T)
    out = Vector{T}(undef, nv)
    for i in 1:nv
        out[i] = _eval_logistic_ast(real, real.exprs[i], xt, u)
    end
    return out
end

function rhs(
        real::RecursiveLogisticRealization,
        x::AbstractVector{<:Real};
        inputs = nothing
    )
    T = promote_type(eltype(x), Float64)
    F = evaluate_target(real, x; inputs = inputs)
    nv = length(F)
    out = Vector{T}(undef, nv)
    @inbounds for i in 1:nv
        out[i] = real.kappa[i] * F[i] - real.gamma[i] * convert(T, x[i])
    end
    return out
end

"""
    belgacem_margin_bound(real::RecursiveLogisticRealization) -> NamedTuple

Compute Belgacem's (2026) Eq. 34 exponential fixed-point recovery margin:

```math
\\rho_j = \\kappa_j / \\gamma_j, \\qquad
\\delta = \\min_j \\{\\theta_j, \\rho_j - \\theta_j\\}, \\qquad
\\|x^*(\\lambda) - \\rho b\\|_\\infty \\le C e^{-\\lambda \\delta / 2}.
```

Returns `(rho, delta, exponent = lambda * delta / 2, exp_factor = exp(-lambda * delta / 2), valid = delta > 0)`.
"""
function belgacem_margin_bound(real::RecursiveLogisticRealization)
    nv = nvars(real)
    rho = Float64[real.kappa[i] / real.gamma[i] for i in 1:nv]
    delta = Inf
    for i in 1:nv
        m = min(real.theta[i], rho[i] - real.theta[i])
        m < delta && (delta = m)
    end
    valid = delta > 0.0
    exponent = valid ? 0.5 * real.lambda * delta : 0.0
    exp_factor = valid ? exp(-exponent) : 1.0
    return (
        rho = rho,
        delta = delta,
        exponent = exponent,
        exp_factor = exp_factor,
        valid = valid,
    )
end

# ==============================================================================
# 6. MendozaSQUADRealization (Eq. 13) & FuzzyMinMaxRealization (Eq. 14)
# ==============================================================================

"""
    MendozaSQUADRealization <: AbstractRealization

Mendoza & Xenarios (2006) standardized qualitative ODE realization (Eq. 13):

```math
Q_i^+ = \\frac{1 + A_i}{A_i} \\frac{a_i}{1 + a_i}, \\qquad
Q_i^- = \\frac{1 + R_i}{R_i} \\frac{r_i}{1 + r_i}, \\qquad
\\dot x_i = \\Phi_{h_i}(\\omega_i(x)) - \\gamma_i x_i.
```

Uses the 2006 printed equation (matching the original Octave supplement, NOT the 2007 SQUAD
printing discrepancy). Enforces ``\\gamma_i \\ge 1`` for unit-cube invariance by default
(`enforce_invariance = true`). Note that this family imposes the restricted OR/veto
topology convention (Eq. 12) rather than arbitrary Boolean rules. Construct with
[`mendoza_squad`](@ref).
"""
struct MendozaSQUADRealization <: AbstractRealization
    network::Union{BooleanNetwork, SignedRankedNetwork}
    activators::Vector{Vector{Int}}        # positive idx = state, negative idx = input
    inhibitors::Vector{Vector{Int}}
    alpha::Vector{Vector{Float64}}
    beta::Vector{Vector{Float64}}
    h::Vector{Float64}
    gamma::Vector{Float64}
end

input_names(r::MendozaSQUADRealization)::Vector{Symbol} =
    r.network isa BooleanNetwork ? r.network.inputs : Symbol[]

function _resolve_squad_h(h, nv::Int)::Vector{Float64}
    if h isa Real
        v = Float64(h)
        (isfinite(v) && v > 0.0) ||
            throw(RealizationError("SQUAD gain h must be finite and positive, got $h"))
        return fill(v, nv)
    end
    return _check_positive_vec(h, nv, "h")
end

function _resolve_squad_gamma(gamma, nv::Int, enforce_invariance::Bool)::Vector{Float64}
    g = _check_positive_vec(gamma, nv, "gamma")
    if enforce_invariance
        for i in 1:nv
            g[i] >= 1.0 ||
                throw(
                RealizationError(
                    "Mendoza-Xenarios unit-cube invariance requires gamma[$i] >= 1.0 " *
                        "(got $(g[i]); pass enforce_invariance = false to study escape to 1/gamma)"
                )
            )
        end
    end
    return g
end

"""
    mendoza_squad(bn::BooleanNetwork;
                  h = 10.0,
                  gamma = ones(length(bn.variables)),
                  alpha = nothing,
                  beta = nothing,
                  enforce_invariance = true) -> MendozaSQUADRealization
    mendoza_squad(srn::SignedRankedNetwork;
                  h = 10.0,
                  gamma = ones(length(srn.variables)),
                  alpha = nothing,
                  beta = nothing,
                  enforce_invariance = true) -> MendozaSQUADRealization

Construct a [`MendozaSQUADRealization`](@ref) (Eq. 13). Throws [`RealizationError`](@ref)
on non-unate (indeterminate) edges or when `enforce_invariance = true` and any
``\\gamma_i < 1``.
"""
function mendoza_squad(
        bn::BooleanNetwork;
        h = 10.0,
        gamma::AbstractVector{<:Real} = ones(Float64, length(bn.variables)),
        alpha::Union{Nothing, AbstractDict} = nothing,
        beta::Union{Nothing, AbstractDict} = nothing,
        enforce_invariance::Bool = true
    )::MendozaSQUADRealization
    nv = length(bn.variables)
    h_vec = _resolve_squad_h(h, nv)
    g_vec = _resolve_squad_gamma(gamma, nv, enforce_invariance)
    reg_idxs = _build_regulator_indices(bn)

    acts = [Int[] for _ in 1:nv]
    inhs = [Int[] for _ in 1:nv]
    avec = [Float64[] for _ in 1:nv]
    bvec = [Float64[] for _ in 1:nv]

    for i in 1:nv
        r = bn.rules[i]
        tgt = bn.variables[i]
        for (k, reg) in enumerate(r.regulators)
            u = is_unate(r, reg)
            u === :none && continue
            u === :indeterminate &&
                throw(
                RealizationError(
                    "Mendoza-Xenarios requires signed-unate regulators, but :$reg -> :$tgt is non-unate (:indeterminate)"
                )
            )
            idx = reg_idxs[i][k]
            if u === :positive
                w = alpha === nothing ? 1.0 :
                    Float64(get(alpha, (reg, tgt), get(alpha, reg => tgt, 1.0)))
                (isfinite(w) && w > 0.0) ||
                    throw(RealizationError("activator weight alpha for ($reg, $tgt) must be > 0"))
                push!(acts[i], idx)
                push!(avec[i], w)
            else
                w = beta === nothing ? 1.0 :
                    Float64(get(beta, (reg, tgt), get(beta, reg => tgt, 1.0)))
                (isfinite(w) && w > 0.0) ||
                    throw(RealizationError("inhibitor weight beta for ($reg, $tgt) must be > 0"))
                push!(inhs[i], idx)
                push!(bvec[i], w)
            end
        end
    end
    return MendozaSQUADRealization(bn, acts, inhs, avec, bvec, h_vec, g_vec)
end

function mendoza_squad(
        srn::SignedRankedNetwork;
        h = 10.0,
        gamma::AbstractVector{<:Real} = ones(Float64, length(srn.variables)),
        alpha::Union{Nothing, AbstractDict} = nothing,
        beta::Union{Nothing, AbstractDict} = nothing,
        enforce_invariance::Bool = true
    )::MendozaSQUADRealization
    nv = length(srn.variables)
    any(srn.indeterminate) &&
        throw(
        RealizationError(
            "mendoza_squad requires definite edge signs, but SignedRankedNetwork has indeterminate links"
        )
    )
    h_vec = _resolve_squad_h(h, nv)
    g_vec = _resolve_squad_gamma(gamma, nv, enforce_invariance)

    acts = [Int[] for _ in 1:nv]
    inhs = [Int[] for _ in 1:nv]
    avec = [Float64[] for _ in 1:nv]
    bvec = [Float64[] for _ in 1:nv]

    # Recall srn.signs uses [src, dst] orientation
    for dst in 1:nv
        tgt_sym = srn.variables[dst]
        for src in 1:nv
            s = srn.signs[src, dst]
            s == 0 && continue
            src_sym = srn.variables[src]
            if s > 0
                w = alpha === nothing ? 1.0 :
                    Float64(get(alpha, (src_sym, tgt_sym), get(alpha, src_sym => tgt_sym, 1.0)))
                (isfinite(w) && w > 0.0) ||
                    throw(RealizationError("activator weight alpha for ($src_sym, $tgt_sym) must be > 0"))
                push!(acts[dst], src)
                push!(avec[dst], w)
            else
                w = beta === nothing ? 1.0 :
                    Float64(get(beta, (src_sym, tgt_sym), get(beta, src_sym => tgt_sym, 1.0)))
                (isfinite(w) && w > 0.0) ||
                    throw(RealizationError("inhibitor weight beta for ($src_sym, $tgt_sym) must be > 0"))
                push!(inhs[dst], src)
                push!(bvec[dst], w)
            end
        end
    end
    return MendozaSQUADRealization(srn, acts, inhs, avec, bvec, h_vec, g_vec)
end

function Base.show(io::IO, r::MendozaSQUADRealization)
    return print(io, "MendozaSQUADRealization(", nvars(r), " variables, h=", r.h, ")")
end

function evaluate_target(
        real::MendozaSQUADRealization,
        x::AbstractVector{<:Real};
        inputs = nothing
    )
    nv = _check_state_length(real, x)
    T = promote_type(eltype(x), Float64)
    xt = T[convert(T, v) for v in x]
    u = _resolve_cont_inputs(input_names(real), inputs, T)
    out = Vector{T}(undef, nv)

    for i in 1:nv
        has_p = !isempty(real.activators[i])
        has_n = !isempty(real.inhibitors[i])
        omega = if !has_p && !has_n
            zero(T)
        else
            qp = one(T)
            if has_p
                ai = zero(T)
                Ai = 0.0
                for (k, idx) in enumerate(real.activators[i])
                    w = real.alpha[i][k]
                    val = idx > 0 ? xt[idx] : u[-idx]
                    ai += w * val
                    Ai += w
                end
                qp = ((1.0 + Ai) / Ai) * (ai / (one(T) + ai))
            end
            qm = zero(T)
            if has_n
                ri = zero(T)
                Ri = 0.0
                for (k, idx) in enumerate(real.inhibitors[i])
                    w = real.beta[i][k]
                    val = idx > 0 ? xt[idx] : u[-idx]
                    ri += w * val
                    Ri += w
                end
                qm = ((1.0 + Ri) / Ri) * (ri / (one(T) + ri))
            end
            if has_p && has_n
                qp * (one(T) - qm)
            elseif has_p
                qp
            else
                one(T) - qm
            end
        end
        out[i] = _normalized_squad_sigmoid(omega, real.h[i])
    end
    return out
end

function rhs(
        real::MendozaSQUADRealization,
        x::AbstractVector{<:Real};
        inputs = nothing
    )
    T = promote_type(eltype(x), Float64)
    F = evaluate_target(real, x; inputs = inputs)
    nv = length(F)
    out = Vector{T}(undef, nv)
    @inbounds for i in 1:nv
        out[i] = F[i] - real.gamma[i] * convert(T, x[i])
    end
    return out
end

"""
    FuzzyMinMaxRealization <: AbstractRealization

Rule-aware fuzzy min/max SQUAD realization (Sánchez-Corrales et al. 2010; Méndez et al.
2018; Eq. 14):

```math
\\mathrm{AND} = \\min, \\qquad \\mathrm{OR} = \\max, \\qquad \\mathrm{NOT}(u) = 1 - u, \\qquad
\\dot x_i = \\Phi_{h_i}(f_i^{\\mathrm{fuzzy}}(x)) - \\gamma_i x_i.
```

Preserves arbitrary Boolean logic (unlike topology-only [`MendozaSQUADRealization`](@ref))
and agrees with the Boolean truth table at all binary vertices when ``\\gamma_i = 1``.
Construct with [`fuzzy_minmax`](@ref).
"""
struct FuzzyMinMaxRealization <: AbstractRealization
    network::BooleanNetwork
    exprs::Vector{BooleanExpr}
    h::Vector{Float64}
    gamma::Vector{Float64}
    var_index::Dict{Symbol, Int}
    inp_index::Dict{Symbol, Int}
end

input_names(r::FuzzyMinMaxRealization)::Vector{Symbol} = r.network.inputs

"""
    fuzzy_minmax(bn::BooleanNetwork;
                 h = 10.0,
                 gamma = ones(length(bn.variables)),
                 enforce_invariance = true) -> FuzzyMinMaxRealization

Construct a rule-aware [`FuzzyMinMaxRealization`](@ref) (Eq. 14) of `bn`.
"""
function fuzzy_minmax(
        bn::BooleanNetwork;
        h = 10.0,
        gamma::AbstractVector{<:Real} = ones(Float64, length(bn.variables)),
        enforce_invariance::Bool = true
    )::FuzzyMinMaxRealization
    nv = length(bn.variables)
    h_vec = _resolve_squad_h(h, nv)
    g_vec = _resolve_squad_gamma(gamma, nv, enforce_invariance)
    exprs = Vector{BooleanExpr}(undef, nv)
    for i in 1:nv
        r = bn.rules[i]
        exprs[i] = r.expr === nothing ? dnf_expr(r.table, r.regulators) : r.expr
    end
    v_idx = Dict{Symbol, Int}(v => i for (i, v) in enumerate(bn.variables))
    u_idx = Dict{Symbol, Int}(u => j for (j, u) in enumerate(bn.inputs))
    return FuzzyMinMaxRealization(bn, exprs, h_vec, g_vec, v_idx, u_idx)
end

function Base.show(io::IO, r::FuzzyMinMaxRealization)
    return print(io, "FuzzyMinMaxRealization(", nvars(r), " variables, h=", r.h, ")")
end

function _eval_fuzzy_ast(
        real::FuzzyMinMaxRealization,
        e::BooleanExpr,
        x::AbstractVector{T},
        u::AbstractVector{T}
    )::T where {T <: Real}
    if e isa BoolConst
        return e.value ? one(T) : zero(T)
    elseif e isa BoolVar
        return haskey(real.var_index, e.name) ? x[real.var_index[e.name]] : u[real.inp_index[e.name]]
    elseif e isa BoolNot
        return one(T) - _eval_fuzzy_ast(real, e.arg, x, u)
    elseif e isa BoolAnd
        acc = _eval_fuzzy_ast(real, e.args[1], x, u)
        for k in 2:length(e.args)
            acc = min(acc, _eval_fuzzy_ast(real, e.args[k], x, u))
        end
        return acc
    elseif e isa BoolOr
        acc = _eval_fuzzy_ast(real, e.args[1], x, u)
        for k in 2:length(e.args)
            acc = max(acc, _eval_fuzzy_ast(real, e.args[k], x, u))
        end
        return acc
    elseif e isa BoolXor
        a = _eval_fuzzy_ast(real, e.lhs, x, u)
        b = _eval_fuzzy_ast(real, e.rhs, x, u)
        return max(min(a, one(T) - b), min(one(T) - a, b))
    end
    throw(RealizationError("unsupported BooleanExpr node $(typeof(e))"))
end

function evaluate_target(
        real::FuzzyMinMaxRealization,
        x::AbstractVector{<:Real};
        inputs = nothing
    )
    nv = _check_state_length(real, x)
    T = promote_type(eltype(x), Float64)
    xt = T[convert(T, v) for v in x]
    u = _resolve_cont_inputs(real.network.inputs, inputs, T)
    out = Vector{T}(undef, nv)
    for i in 1:nv
        fval = _eval_fuzzy_ast(real, real.exprs[i], xt, u)
        out[i] = _normalized_squad_sigmoid(fval, real.h[i])
    end
    return out
end

function rhs(
        real::FuzzyMinMaxRealization,
        x::AbstractVector{<:Real};
        inputs = nothing
    )
    T = promote_type(eltype(x), Float64)
    F = evaluate_target(real, x; inputs = inputs)
    nv = length(F)
    out = Vector{T}(undef, nv)
    @inbounds for i in 1:nv
        out[i] = F[i] - real.gamma[i] * convert(T, x[i])
    end
    return out
end

# ==============================================================================
# 7. MultilevelRealization (Eq. 58; Piecewise-Multilinear & Thomas Switching)
# ==============================================================================

"""
    MultilevelRealization <: AbstractRealization

Continuous realization of a Thomas [`MultilevelNetwork`](@ref) (Eq. 58):

- `mode = :multilinear`: exact piecewise-multilinear tensor-product interpolation over
  ordered node representatives ``\\xi_{i, 0} < \\cdots < \\xi_{i, m_i}`` using adjacent
  triangular membership weights ``\\lambda_{j, r}(x_j)`` summing to one,
  ``T_i(x) = \\sum_{q \\in Q} \\xi_i(F_i(q)) \\prod_j \\lambda_{j, q_j}(x_j)``.
- `mode = :switching`: piecewise-constant Thomas focal targets ``\\xi_i(F_i(d(x)))`` across
  ordered inter-level thresholds.

Both satisfy ``\\tau_i \\dot x_i = T_i(x) - x_i`` and preserve the state bounding box
``\\prod_i [\\xi_{i, 0}, \\xi_{i, m_i}]`` as well as every logical fixed point at its
numerical representatives. Construct with [`multilevel_interpolation`](@ref).
"""
struct MultilevelRealization <: AbstractRealization
    network::MultilevelNetwork
    tau::Vector{Float64}
    mode::Symbol
    thresholds::Vector{Vector{Float64}}
    reg_idxs::Vector{Vector{Int}}
end

"""
    multilevel_interpolation(mn::MultilevelNetwork;
                             tau = ones(length(mn.variables)),
                             mode = :multilinear,
                             thresholds = nothing) -> MultilevelRealization

Construct a [`MultilevelRealization`](@ref) (Eq. 58) of `mn` with `mode = :multilinear`
(default) or `mode = :switching`.
"""
function multilevel_interpolation(
        mn::MultilevelNetwork;
        tau::AbstractVector{<:Real} = ones(Float64, length(mn.variables)),
        mode::Symbol = :multilinear,
        thresholds::Union{Nothing, AbstractVector{<:AbstractVector{<:Real}}} = nothing
    )::MultilevelRealization
    mode in (:multilinear, :switching) ||
        throw(RealizationError("mode must be :multilinear or :switching, got :$mode"))
    nv = length(mn.variables)
    tau_vec = _check_positive_vec(tau, nv, "tau")

    thrs = Vector{Vector{Float64}}(undef, nv)
    if thresholds === nothing
        for i in 1:nv
            r = mn.representatives[i]
            thrs[i] = Float64[0.5 * (r[k] + r[k + 1]) for k in 1:mn.max_levels[i]]
        end
    else
        length(thresholds) == nv ||
            throw(RealizationError("thresholds length ($(length(thresholds))) must equal $nv"))
        for i in 1:nv
            tv = Float64[Float64(x) for x in thresholds[i]]
            length(tv) == mn.max_levels[i] ||
                throw(
                RealizationError(
                    "thresholds[$i] length ($(length(tv))) must equal max_levels[$i] ($(mn.max_levels[i]))"
                )
            )
            r = mn.representatives[i]
            for k in 1:mn.max_levels[i]
                (r[k] < tv[k] < r[k + 1]) ||
                    throw(
                    RealizationError(
                        "thresholds[$i][$k] = $(tv[k]) must lie strictly between " *
                            "representatives $(r[k]) and $(r[k + 1])"
                    )
                )
            end
            thrs[i] = tv
        end
    end

    v_idx = Dict{Symbol, Int}(v => i for (i, v) in enumerate(mn.variables))
    ridxs = [Int[v_idx[r] for r in mn.regulators[i]] for i in 1:nv]
    return MultilevelRealization(mn, tau_vec, mode, thrs, ridxs)
end

function Base.show(io::IO, r::MultilevelRealization)
    return print(io, "MultilevelRealization(:", r.mode, ", ", nvars(r), " variables)")
end

# Bracket x_j in representatives `reps` returning (lower_idx_1based, alpha in [0, 1])
function _bracket_representative(x::T, reps::Vector{Float64})::Tuple{Int, T} where {T <: Real}
    xv = ForwardDiff.value(x)
    m = length(reps)
    if xv <= reps[1]
        return 1, zero(T)
    elseif xv >= reps[m]
        return m - 1, one(T)
    end
    lo = 1
    for k in 1:(m - 1)
        if xv <= reps[k + 1]
            lo = k
            break
        end
    end
    alpha = (x - reps[lo]) / (reps[lo + 1] - reps[lo])
    return lo, alpha
end

function evaluate_target(
        real::MultilevelRealization,
        x::AbstractVector{<:Real};
        inputs = nothing
    )
    nv = _check_state_length(real, x)
    T = promote_type(eltype(x), Float64)
    xt = T[convert(T, v) for v in x]
    mn = real.network
    out = Vector{T}(undef, nv)

    if real.mode === :switching
        disc = Vector{Int}(undef, nv)
        for j in 1:nv
            xv = ForwardDiff.value(xt[j])
            lvl = 0
            for th in real.thresholds[j]
                xv >= th && (lvl += 1)
            end
            disc[j] = lvl
        end
        for i in 1:nv
            ridx = real.reg_idxs[i]
            if isempty(ridx)
                tgt_lvl = mn.tables[i][1]
            else
                coords = ntuple(k -> disc[ridx[k]] + 1, length(ridx))
                tgt_lvl = mn.tables[i][coords...]
            end
            out[i] = convert(T, mn.representatives[i][tgt_lvl + 1])
        end
        return out
    end

    # :multilinear mode (Eq. 58) — exact tensor interpolation over local active hypercell
    brackets = Vector{Int}(undef, nv)
    alphas = Vector{T}(undef, nv)
    for j in 1:nv
        b, a = _bracket_representative(xt[j], mn.representatives[j])
        brackets[j] = b
        alphas[j] = a
    end

    for i in 1:nv
        ridx = real.reg_idxs[i]
        d = length(ridx)
        tbl = mn.tables[i]
        reps_i = mn.representatives[i]
        if d == 0
            out[i] = convert(T, reps_i[tbl[1] + 1])
            continue
        end
        # Collect the 2^d active corner values and fold multilinearly
        ncorners = 1 << d
        buf = Vector{T}(undef, ncorners)
        coords = Vector{Int}(undef, d)
        for mask in 0:(ncorners - 1)
            @inbounds for k in 1:d
                j = ridx[k]
                bit = ((mask >> (k - 1)) & 1)
                coords[k] = brackets[j] + bit
            end
            tgt_lvl = tbl[coords...]
            buf[mask + 1] = convert(T, reps_i[tgt_lvl + 1])
        end
        cur = ncorners
        @inbounds for k in 1:d
            a = alphas[ridx[k]]
            om = one(T) - a
            half = cur >> 1
            for m in 1:half
                buf[m] = om * buf[2 * m - 1] + a * buf[2 * m]
            end
            cur = half
        end
        out[i] = buf[1]
    end
    return out
end

function rhs(
        real::MultilevelRealization,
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

# ==============================================================================
# 8. Common SciMLBase Interface, ForwardDiff Jacobian & Pure-Julia Integrators
# ==============================================================================

"""
    RealizationParams{R <: AbstractRealization, I}

Concrete parameter container pairing an [`AbstractRealization`](@ref) with fixed exogenous
`inputs` for zero-overhead `SciMLBase.ODEProblem` evaluation via [`rhs!`](@ref).
"""
struct RealizationParams{R <: AbstractRealization, I}
    realization::R
    inputs::I
end

"""
    rhs!(du, u, p::RealizationParams, t)
    rhs!(du, u, real::AbstractRealization, t)

In-place SciML ODE right-hand side writing ``\\dot u = f(u)`` into `du`. Preserves
`ForwardDiff.Dual` element types so `ResilienceCore.linearise` and
`DynamicalResilience.steady_state` operate directly on [`to_ode_problem`](@ref) outputs.
"""
function rhs!(du::AbstractVector, u::AbstractVector, p::RealizationParams, t)
    vals = rhs(p.realization, u; inputs = p.inputs)
    copyto!(du, vals)
    return nothing
end

function rhs!(du::AbstractVector, u::AbstractVector, real::AbstractRealization, t)
    vals = rhs(real, u)
    copyto!(du, vals)
    return nothing
end

"""
    evaluate_target(real::AbstractRealization, x::AbstractVector{<:Real};
                    inputs = nothing)

Evaluate the continuous production/activation target ``F(x, u)`` of `real` at state `x`.
"""
evaluate_target

"""
    rhs(real::AbstractRealization, x::AbstractVector{<:Real};
        inputs = nothing)

Evaluate the continuous ODE vector field ``\\dot x = f(x, u)`` of `real` at state `x`.
"""
rhs

"""
    jacobian(real::AbstractRealization, x::AbstractVector{<:Real};
             inputs = nothing) -> Matrix{Float64}

Compute the exact Jacobian matrix ``J_{ij}(x) = \\partial f_i / \\partial x_j`` (in
`[target, source]` orientation) via `ForwardDiff.jacobian` (or analytically `-Diagonal(decay)`
within an interior domain of [`GlassSwitchingRealization`](@ref)).
"""
function jacobian(
        real::AbstractRealization,
        x::AbstractVector{<:Real};
        inputs = nothing
    )::Matrix{Float64}
    _check_state_length(real, x)
    xf = Float64[Float64(v) for v in x]
    f_eval = let r = real, inp = inputs
        z -> rhs(r, z; inputs = inp)
    end
    return Float64.(ForwardDiff.jacobian(f_eval, xf))
end

function jacobian(
        real::GlassSwitchingRealization,
        x::AbstractVector{<:Real};
        inputs = nothing
    )::Matrix{Float64}
    _check_state_length(real, x)
    return Matrix{Float64}(-Diagonal(real.decay))
end

"""
    to_ode_problem(real::AbstractRealization,
                   u0::AbstractVector{<:Real},
                   tspan::Tuple{Real, Real};
                   inputs = nothing) -> SciMLBase.ODEProblem

Lower `real` to a standard `SciMLBase.ODEProblem` without depending on any ODE solver
package (ADR 0009 compliant). Ready to pass to any SciML solver (e.g. `Tsit5()`,
`Rodas5P()`), `ResilienceCore.linearise`, or `DynamicalResilience.steady_state`.
"""
function to_ode_problem(
        real::AbstractRealization,
        u0::AbstractVector{<:Real},
        tspan::Tuple{Real, Real};
        inputs = nothing
    )::SciMLBase.ODEProblem
    _check_state_length(real, u0)
    t0, tf = Float64(tspan[1]), Float64(tspan[2])
    (isfinite(t0) && isfinite(tf) && tf >= t0) ||
        throw(RealizationError("tspan must be finite with tspan[2] >= tspan[1], got $tspan"))
    u0f = Float64[Float64(v) for v in u0]
    p = RealizationParams(real, inputs)
    return SciMLBase.ODEProblem(rhs!, u0f, (t0, tf), p)
end

# ==============================================================================
# 9. RealizationTrajectory & Pure-Julia Integrators (DP45, RK4, Event-Driven Glass)
# ==============================================================================

"""
    RealizationTrajectory

Simulated trajectory of an [`AbstractRealization`](@ref) returned by
[`simulate_realization`](@ref). Implements `Tables.jl` row/column interfaces as well as
`EcologicalInterfaces.species_trajectory` and `EcologicalInterfaces.final_abundance`.

# Fields
- `variables::Vector{Symbol}`: ordered state variable names.
- `t::Vector{Float64}`: monotone sample times.
- `u::Matrix{Float64}`: state matrix of size `(length(t), length(variables))`, row `k` is
  the state vector at time `t[k]`.
- `method::Symbol`: integration scheme used (`:dp45`, `:rk4`, or `:event_driven`).
- `events::Vector{NamedTuple}`: switching or Filippov sliding events (non-empty for
  `:event_driven` Glass simulations).
"""
struct RealizationTrajectory
    variables::Vector{Symbol}
    t::Vector{Float64}
    u::Matrix{Float64}
    method::Symbol
    events::Vector{NamedTuple}
end

Base.length(traj::RealizationTrajectory) = length(traj.t)

function Base.getindex(traj::RealizationTrajectory, var::Symbol)::Vector{Float64}
    idx = findfirst(==(var), traj.variables)
    idx === nothing && throw(KeyError(var))
    return traj.u[:, idx]
end

function Base.show(io::IO, traj::RealizationTrajectory)
    return print(
        io, "RealizationTrajectory(", length(traj.variables), " variables, ",
        length(traj.t), " time points, t ∈ [", traj.t[1], ", ", traj.t[end],
        "], method=:", traj.method, ")"
    )
end

Tables.istable(::Type{RealizationTrajectory}) = true
Tables.rowaccess(::Type{RealizationTrajectory}) = true
Tables.columnaccess(::Type{RealizationTrajectory}) = true

function Tables.schema(traj::RealizationTrajectory)
    cols = (:t, traj.variables...)
    types = ntuple(_ -> Float64, length(cols))
    return Tables.Schema(cols, types)
end

function Tables.columns(traj::RealizationTrajectory)
    cols = (:t, traj.variables...)
    vecs = (traj.t, (traj.u[:, j] for j in eachindex(traj.variables))...)
    return NamedTuple{cols}(vecs)
end

function Tables.rows(traj::RealizationTrajectory)
    cols = (:t, traj.variables...)
    nt = length(traj.t)
    nv = length(traj.variables)
    out = Vector{NamedTuple}(undef, nt)
    for k in 1:nt
        vals = (traj.t[k], (traj.u[k, j] for j in 1:nv)...)
        out[k] = NamedTuple{cols}(vals)
    end
    return out
end

function EcologicalInterfaces.species_trajectory(
        traj::RealizationTrajectory,
        species::Integer
    )::Vector{Float64}
    return traj.u[:, Int(species)]
end

function EcologicalInterfaces.species_trajectory(
        traj::RealizationTrajectory,
        species::Symbol
    )::Vector{Float64}
    return traj[species]
end

function EcologicalInterfaces.final_abundance(
        traj::RealizationTrajectory
    )::Dict{Symbol, Float64}
    return Dict{Symbol, Float64}(
        traj.variables[j] => traj.u[end, j] for j in eachindex(traj.variables)
    )
end

function EcologicalInterfaces.final_abundance(
        traj::RealizationTrajectory,
        species::Integer
    )::Float64
    return traj.u[end, Int(species)]
end

function EcologicalInterfaces.final_abundance(
        traj::RealizationTrajectory,
        species::Symbol
    )::Float64
    idx = findfirst(==(species), traj.variables)
    idx === nothing && throw(KeyError(species))
    return traj.u[end, idx]
end

# Classical RK4 fixed-step pure-Julia integrator
function _integrate_rk4(
        real::AbstractRealization,
        u0::Vector{Float64},
        t0::Float64,
        tf::Float64,
        dt::Float64,
        inputs
    )::RealizationTrajectory
    nv = length(u0)
    if tf == t0
        return RealizationTrajectory(
            copy(variable_names(real)), Float64[t0], reshape(copy(u0), 1, nv), :rk4, NamedTuple[]
        )
    end
    nsteps = max(1, ceil(Int, (tf - t0) / dt))
    h = (tf - t0) / nsteps
    ts = Vector{Float64}(undef, nsteps + 1)
    U = Matrix{Float64}(undef, nsteps + 1, nv)
    y = copy(u0)
    ts[1] = t0
    U[1, :] .= y

    for step in 1:nsteps
        k1 = rhs(real, y; inputs = inputs)
        k2 = rhs(real, y .+ (0.5 * h) .* k1; inputs = inputs)
        k3 = rhs(real, y .+ (0.5 * h) .* k2; inputs = inputs)
        k4 = rhs(real, y .+ h .* k3; inputs = inputs)
        @inbounds for j in 1:nv
            y[j] += (h / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j])
        end
        ts[step + 1] = step == nsteps ? tf : t0 + step * h
        U[step + 1, :] .= y
    end
    return RealizationTrajectory(copy(variable_names(real)), ts, U, :rk4, NamedTuple[])
end

# Dormand-Prince 5(4) adaptive pure-Julia Runge-Kutta integrator with dense sampling on `dt`
function _integrate_dp45(
        real::AbstractRealization,
        u0::Vector{Float64},
        t0::Float64,
        tf::Float64,
        dt_save::Float64,
        inputs,
        rtol::Float64,
        atol::Float64,
        max_steps::Int
    )::RealizationTrajectory
    nv = length(u0)
    if tf == t0
        return RealizationTrajectory(
            copy(variable_names(real)), Float64[t0], reshape(copy(u0), 1, nv), :dp45, NamedTuple[]
        )
    end
    # Build uniform output grid (endpoints included)
    n_out = max(1, ceil(Int, (tf - t0) / dt_save))
    t_grid = Float64[k == n_out ? tf : t0 + k * (tf - t0) / n_out for k in 0:n_out]
    U = Matrix{Float64}(undef, length(t_grid), nv)
    U[1, :] .= u0

    # Dormand-Prince Butcher tableau constants
    a21 = 1.0 / 5.0
    a31 = 3.0 / 40.0
    a32 = 9.0 / 40.0
    a41 = 44.0 / 45.0
    a42 = -56.0 / 15.0
    a43 = 32.0 / 9.0
    a51 = 19372.0 / 6561.0
    a52 = -25360.0 / 2187.0
    a53 = 64448.0 / 6561.0
    a54 = -212.0 / 729.0
    a61 = 9017.0 / 3168.0
    a62 = -355.0 / 33.0
    a63 = 46732.0 / 5247.0
    a64 = 49.0 / 176.0
    a65 = -5103.0 / 18656.0
    b1 = 35.0 / 384.0
    b3 = 500.0 / 1113.0
    b4 = 125.0 / 192.0
    b5 = -2187.0 / 6784.0
    b6 = 11.0 / 84.0
    e1 = 71.0 / 57600.0
    e3 = -71.0 / 16695.0
    e4 = 71.0 / 1920.0
    e5 = -17253.0 / 339200.0
    e6 = 22.0 / 525.0
    e7 = -1.0 / 40.0

    t = t0
    y = copy(u0)
    k1 = Float64.(rhs(real, y; inputs = inputs))
    h = min(dt_save, (tf - t0) / 10.0)
    steps = 0

    for out_idx in 2:length(t_grid)
        target_t = t_grid[out_idx]
        while t < target_t - 1.0e-14 * max(1.0, abs(target_t))
            steps += 1
            steps <= max_steps ||
                throw(RealizationError("DP45 integrator exceeded max_steps=$max_steps"))
            h_step = min(h, target_t - t)
            hit_target = (t + h_step >= target_t - 1.0e-14 * max(1.0, abs(target_t)))
            if hit_target
                h_step = target_t - t
            end

            y2 = y .+ (h_step * a21) .* k1
            k2 = Float64.(rhs(real, y2; inputs = inputs))
            y3 = y .+ h_step .* (a31 .* k1 .+ a32 .* k2)
            k3 = Float64.(rhs(real, y3; inputs = inputs))
            y4 = y .+ h_step .* (a41 .* k1 .+ a42 .* k2 .+ a43 .* k3)
            k4 = Float64.(rhs(real, y4; inputs = inputs))
            y5 = y .+ h_step .* (a51 .* k1 .+ a52 .* k2 .+ a53 .* k3 .+ a54 .* k4)
            k5 = Float64.(rhs(real, y5; inputs = inputs))
            y6 = y .+ h_step .* (a61 .* k1 .+ a62 .* k2 .+ a63 .* k3 .+ a64 .* k4 .+ a65 .* k5)
            k6 = Float64.(rhs(real, y6; inputs = inputs))
            y_new = y .+ h_step .* (b1 .* k1 .+ b3 .* k3 .+ b4 .* k4 .+ b5 .* k5 .+ b6 .* k6)
            k7 = Float64.(rhs(real, y_new; inputs = inputs))

            err_sq = 0.0
            @inbounds for j in 1:nv
                ej = h_step * (
                    e1 * k1[j] + e3 * k3[j] + e4 * k4[j] + e5 * k5[j] + e6 * k6[j] + e7 * k7[j]
                )
                sc = atol + rtol * max(abs(y[j]), abs(y_new[j]))
                err_sq += (ej / sc)^2
            end
            err = sqrt(err_sq / nv)

            if err <= 1.0 || h_step <= 1.0e-12
                t = hit_target ? target_t : t + h_step
                y = y_new
                k1 = k7
                fac = err == 0.0 ? 5.0 : clamp(0.9 * err^(-0.2), 0.2, 5.0)
                if !hit_target
                    h = max(1.0e-12, h_step * fac)
                else
                    h = max(h, h_step * min(fac, 2.0))
                end
            else
                fac = clamp(0.9 * err^(-0.25), 0.1, 0.5)
                h = max(1.0e-12, h_step * fac)
            end
        end
        U[out_idx, :] .= y
    end
    return RealizationTrajectory(copy(variable_names(real)), t_grid, U, :dp45, NamedTuple[])
end

# Exact analytical event-driven switching integrator for GlassSwitchingRealization (Eqs. 8-9)
function _integrate_glass_event_driven(
        real::GlassSwitchingRealization,
        u0::Vector{Float64},
        t0::Float64,
        tf::Float64,
        dt::Float64,
        inputs,
        max_events::Int
    )::RealizationTrajectory
    nv = length(u0)
    ts = Float64[t0]
    us = Vector{Float64}[copy(u0)]
    events = NamedTuple[]

    t = t0
    x = copy(u0)
    dom = _glass_domain(real, x)
    n_ev = 0

    while t < tf - 1.0e-12
        cross = next_threshold_crossing(real, x, dom; inputs = inputs)
        phi = cross.focal_point
        t_seg_end = min(tf, t + cross.time)
        seg_len = t_seg_end - t
        if seg_len > 0.0
            n_sub = max(1, ceil(Int, seg_len / dt))
            for k in 1:n_sub
                tk = k == n_sub ? t_seg_end : t + k * seg_len / n_sub
                tau_el = tk - t
                xk = Float64[
                    phi[j] + (x[j] - phi[j]) * exp(-real.decay[j] * tau_el) for j in 1:nv
                ]
                push!(ts, tk)
                push!(us, xk)
            end
        end
        t = t_seg_end
        x = copy(us[end])
        if t >= tf - 1.0e-12 || !isfinite(cross.time) || cross.coord == 0
            break
        end
        n_ev += 1
        n_ev <= max_events || break

        k_idx = cross.coord
        dm = copy(dom)
        dp = copy(dom)
        dm[k_idx] = false
        dp[k_idx] = true
        frep = filippov_check(real, dm, dp, k_idx; inputs = inputs)
        if frep.classification === :attracting
            # Gouzé-Sari Filippov sliding on x_k = theta_k: evolve sliding focal point analytically
            push!(
                events,
                (
                    time = t,
                    kind = :filippov_sliding,
                    variable = real.network.variables[k_idx],
                    alpha = frep.filippov_weight,
                    singular_equilibrium = frep.has_singular_equilibrium,
                )
            )
            sf = frep.sliding_focal
            rem_len = tf - t
            if sf !== nothing && rem_len > 0.0
                n_sub = max(1, ceil(Int, rem_len / dt))
                for s in 1:n_sub
                    tk = s == n_sub ? tf : t + s * rem_len / n_sub
                    tau_el = tk - t
                    xk = Float64[
                        j == k_idx ? real.threshold[k_idx] :
                            sf[j] + (x[j] - sf[j]) * exp(-real.decay[j] * tau_el)
                            for j in 1:nv
                    ]
                    push!(ts, tk)
                    push!(us, xk)
                end
            end
            break
        else
            dom[k_idx] = cross.new_bit
            x[k_idx] = real.threshold[k_idx]
            push!(
                events,
                (
                    time = t,
                    kind = :threshold_crossing,
                    variable = real.network.variables[k_idx],
                    new_bit = cross.new_bit,
                )
            )
        end
    end

    U = Matrix{Float64}(undef, length(ts), nv)
    for k in eachindex(ts)
        U[k, :] .= us[k]
    end
    return RealizationTrajectory(copy(variable_names(real)), ts, U, :event_driven, events)
end

"""
    simulate_realization(real::AbstractRealization,
                         u0::AbstractVector{<:Real},
                         tspan::Tuple{Real, Real};
                         dt = 0.02,
                         inputs = nothing,
                         method = :auto,
                         rtol = 1e-10,
                         atol = 1e-12,
                         max_steps = 200_000) -> RealizationTrajectory

Integrate `real` from initial state `u0` over `tspan` in pure Julia (no external ODE solver
required):

- `method = :auto` selects `:event_driven` (exact analytical Eq. 8–9 with Gouzé–Sari
  Filippov sliding detection) for [`GlassSwitchingRealization`](@ref) and `:dp45`
  (adaptive Dormand–Prince 5(4) Runge–Kutta) for all other realizations.
- `method = :rk4` uses classical fixed-step 4th-order Runge–Kutta with step `dt`.
"""
function simulate_realization(
        real::AbstractRealization,
        u0::AbstractVector{<:Real},
        tspan::Tuple{Real, Real};
        dt::Real = 0.02,
        inputs = nothing,
        method::Symbol = :auto,
        rtol::Real = 1.0e-10,
        atol::Real = 1.0e-12,
        max_steps::Integer = 200_000
    )::RealizationTrajectory
    _check_state_length(real, u0)
    t0, tf = Float64(tspan[1]), Float64(tspan[2])
    (isfinite(t0) && isfinite(tf) && tf >= t0) ||
        throw(RealizationError("tspan must be finite with tspan[2] >= tspan[1], got $tspan"))
    dtf = Float64(dt)
    (isfinite(dtf) && dtf > 0.0) ||
        throw(RealizationError("dt must be finite and positive, got $dt"))
    u0f = Float64[Float64(v) for v in u0]
    all(isfinite, u0f) || throw(RealizationError("u0 must contain finite values"))

    resolved = if method === :auto
        real isa GlassSwitchingRealization ? :event_driven : :dp45
    else
        method
    end

    if resolved === :event_driven
        real isa GlassSwitchingRealization ||
            throw(RealizationError("method = :event_driven is only valid for GlassSwitchingRealization"))
        return _integrate_glass_event_driven(real, u0f, t0, tf, dtf, inputs, Int(max_steps))
    elseif resolved === :dp45
        return _integrate_dp45(
            real, u0f, t0, tf, dtf, inputs, Float64(rtol), Float64(atol), Int(max_steps)
        )
    elseif resolved === :rk4
        return _integrate_rk4(real, u0f, t0, tf, dtf, inputs)
    end
    throw(RealizationError("method must be :auto, :dp45, :rk4, or :event_driven; got :$method"))
end
