# Formal mathematical correspondence diagnostics (Wittmann 2009 Eq. 19; Veliz-Cuba 2012
# Eq. 38; Belgacem 2026 Eq. 33; Schwieger et al. 2018 trap-space invariance) and ecological
# resilience diagnostics (local recovery rate & reactivity Eqs. 48-49; pulse basin stability
# Eq. 50; functional deficit & cumulative loss Eq. 51).

# ==============================================================================
# 1. Exact Vertex Correspondence (Eq. 19; Wittmann et al. 2009)
# ==============================================================================

"""
    VertexCorrespondenceResult

Exact binary-vertex correspondence audit across all ``2^N`` Boolean corners (Eq. 19),
returned by [`verify_vertex_correspondence`](@ref).

# Fields
- `is_perfect_homologue::Bool`: `true` if ``\\|F(b) - B(b)\\|_\\infty \\le \\text{atol}``
  at every Boolean vertex ``b \\in \\{0, 1\\}^N``.
- `fixed_points_preserved::Bool`: `true` if ``B(b) = b \\iff \\|\\dot x(b)\\|_\\infty \\le \\text{atol}``
  across all ``2^N`` vertices.
- `max_target_error::Float64`: worst-case target mismatch ``\\max_b \\|F(b) - B(b)\\|_\\infty``.
- `max_fp_residual::Float64`: worst-case derivative norm at Boolean fixed points.
- `spurious_vertex_equilibria::Vector{Vector{Bool}}`: non-fixed-point vertices with
  ``\\|\\dot x(b)\\|_\\infty \\le \\text{atol}``.
- `missing_vertex_equilibria::Vector{Vector{Bool}}`: Boolean fixed points failing to be
  exact ODE equilibria at the corner.
"""
struct VertexCorrespondenceResult
    is_perfect_homologue::Bool
    fixed_points_preserved::Bool
    max_target_error::Float64
    max_fp_residual::Float64
    spurious_vertex_equilibria::Vector{Vector{Bool}}
    missing_vertex_equilibria::Vector{Vector{Bool}}
end

function Base.show(io::IO, r::VertexCorrespondenceResult)
    return print(
        io, "VertexCorrespondenceResult(perfect_homologue=", r.is_perfect_homologue,
        ", fixed_points_preserved=", r.fixed_points_preserved,
        ", max_target_err=", round(r.max_target_error; sigdigits = 4), ")"
    )
end

"""
    verify_vertex_correspondence(real::AbstractRealization;
                                 inputs = nothing,
                                 atol = 1e-12,
                                 max_vars = 16) -> VertexCorrespondenceResult

Check exact vertex interpolation ``F(b) = B(b)`` and fixed-point correspondence
``B(b) = b \\iff \\dot x(b) = 0`` (Eq. 19) over all ``2^N`` Boolean corners of `real`.
"""
function verify_vertex_correspondence(
        real::AbstractRealization;
        inputs = nothing,
        atol::Real = 1.0e-12,
        max_vars::Integer = 16
    )::VertexCorrespondenceResult
    bn = network(real)
    bn isa BooleanNetwork ||
        throw(RealizationError("verify_vertex_correspondence requires a BooleanNetwork realization"))
    nv = length(bn.variables)
    nv <= max_vars ||
        throw(RealizationError("verify_vertex_correspondence exceeds max_vars=$max_vars"))
    tol = Float64(atol)
    nstates = 1 << nv
    max_t_err = 0.0
    max_fp_res = 0.0
    spurious = Vector{Bool}[]
    missing_fps = Vector{Bool}[]

    for mask in 0:(nstates - 1)
        b = _mask_to_boolvec(mask, nv)
        x = Float64[v ? 1.0 : 0.0 for v in b]
        b_next = evaluate_boolean(bn, b; inputs = inputs)
        b_next_f = Float64[v ? 1.0 : 0.0 for v in b_next]
        F = Float64.(evaluate_target(real, x; inputs = inputs))
        dx = Float64.(rhs(real, x; inputs = inputs))

        t_err = maximum(abs.(F .- b_next_f))
        t_err > max_t_err && (max_t_err = t_err)
        dx_norm = maximum(abs, dx)
        is_bfp = (b_next == b)
        is_ode_eq = dx_norm <= tol

        if is_bfp
            dx_norm > max_fp_res && (max_fp_res = dx_norm)
            is_ode_eq || push!(missing_fps, b)
        else
            is_ode_eq && push!(spurious, b)
        end
    end
    return VertexCorrespondenceResult(
        max_t_err <= tol,
        isempty(spurious) && isempty(missing_fps),
        max_t_err,
        max_fp_res,
        spurious,
        missing_fps
    )
end

# ==============================================================================
# 2. Veliz-Cuba et al. (2012) Regional Fixed-Point Bijection Check (Eq. 38)
# ==============================================================================

"""
    VelizCubaResult

Numerical verification of Veliz-Cuba et al. (2012, Theorem 3.4 & Eq. 38) regional
fixed-point bijection hypotheses on compact plateau cells ``K_q \\subset C_q``:

1. **Self-mapping (Eq. 36)**: ``F(K_q) \\subseteq K_{B(q)}`` for every Boolean cell ``q``.
2. **Frobenius contraction bound (Eq. 38)**:
   ``\\sup_{y \\in K_q} \\|DF(y)\\|_F < \\frac{\\min_i d_i}{\\sqrt{N}\\,\\|D\\|_F}``,
   where ``D = \\mathrm{diag}(d_i)`` with ``d_i = 1 / \\tau_i``.

# Fields
- `self_map_holds::Bool`
- `contraction_holds::Bool`
- `certified::Bool`: `self_map_holds && contraction_holds`
- `max_df_frobenius::Float64`: maximum observed ``\\|DF(y)\\|_F`` across sampled points in
  all compact plateau cells ``K_q``.
- `frobenius_bound::Float64`: exact RHS ``\\min_i d_i / (\\sqrt{N}\\|D\\|_F)``.
- `margin::Float64`: excluded half-width around each interior threshold ``\\theta_i``.
- `per_cell_max_df::Dict{Vector{Bool}, Float64}`: per-cell supremum estimate.
"""
struct VelizCubaResult
    self_map_holds::Bool
    contraction_holds::Bool
    certified::Bool
    max_df_frobenius::Float64
    frobenius_bound::Float64
    margin::Float64
    per_cell_max_df::Dict{Vector{Bool}, Float64}
end

function Base.show(io::IO, r::VelizCubaResult)
    return print(
        io, "VelizCubaResult(certified=", r.certified,
        ", max‖DF‖_F=", round(r.max_df_frobenius; sigdigits = 4),
        ", bound=", round(r.frobenius_bound; sigdigits = 4), ")"
    )
end

function _veliz_cuba_scales(real::AbstractRealization)::Tuple{Vector{Float64}, Vector{Float64}}
    nv = nvars(real)
    if real isa BooleCubeRealization
        return Float64[1.0 / Float64(t) for t in real.tau], fill(0.5, nv)
    elseif real isa HillCubeRealization
        # Average outgoing threshold k or 0.5 per variable
        th = fill(0.5, nv)
        for j in 1:nv
            ks = Float64[]
            for i in 1:nv, (idx_k, ridx) in enumerate(real.reg_idxs[i])
                ridx == j && push!(ks, real.k[i][idx_k])
            end
            isempty(ks) || (th[j] = sum(ks) / length(ks))
        end
        return Float64[1.0 / t for t in real.tau], th
    elseif real isa NetfluxHillRealization
        return Float64[1.0 / t for t in real.tau], fill(real.ec50, nv)
    elseif real isa RecursiveLogisticRealization
        return copy(real.gamma), copy(real.theta)
    elseif real isa MendozaSQUADRealization || real isa FuzzyMinMaxRealization
        return copy(real.gamma), fill(0.5, nv)
    end
    throw(RealizationError("veliz_cuba_check is not defined for $(typeof(real))"))
end

"""
    veliz_cuba_check(real::AbstractRealization;
                     margin = 0.1,
                     n_grid = 3,
                     inputs = nothing,
                     max_vars = 6) -> VelizCubaResult

Evaluate the two conditions of Veliz-Cuba et al. (2012, Theorem 3.4 & Eq. 38) on compact
plateau cells ``K_q`` excised by `margin` around the interior thresholds of `real`.
"""
function veliz_cuba_check(
        real::AbstractRealization;
        margin::Real = 0.1,
        n_grid::Integer = 3,
        inputs = nothing,
        max_vars::Integer = 6
    )::VelizCubaResult
    bn = network(real)
    bn isa BooleanNetwork ||
        throw(RealizationError("veliz_cuba_check requires a BooleanNetwork realization"))
    nv = length(bn.variables)
    nv <= max_vars ||
        throw(RealizationError("veliz_cuba_check grid evaluation exceeds max_vars=$max_vars"))
    m_f = Float64(margin)
    ng = Int(n_grid)
    ng >= 2 || throw(RealizationError("n_grid must be >= 2, got $n_grid"))

    d_vec, th_vec = _veliz_cuba_scales(real)
    for i in 1:nv
        (0.0 < m_f < th_vec[i] && m_f < 1.0 - th_vec[i]) ||
            throw(
            RealizationError(
                "margin=$m_f must satisfy 0 < margin < min(theta[$i], 1 - theta[$i]) for theta[$i]=$(th_vec[i])"
            )
        )
    end

    d_frob = norm(d_vec)
    bound = minimum(d_vec) / (sqrt(Float64(nv)) * d_frob)

    f_target = let r = real, inp = inputs
        z -> evaluate_target(r, z; inputs = inp)
    end

    self_map = true
    overall_max_df = 0.0
    per_cell = Dict{Vector{Bool}, Float64}()

    nstates = 1 << nv
    n_pts_cell = ng^nv
    grids = Vector{Vector{Float64}}(undef, nv)
    y = Vector{Float64}(undef, nv)

    for mask in 0:(nstates - 1)
        q = _mask_to_boolvec(mask, nv)
        bq = evaluate_boolean(bn, q; inputs = inputs)
        for i in 1:nv
            lo_i = q[i] ? (th_vec[i] + m_f) : 0.0
            hi_i = q[i] ? 1.0 : (th_vec[i] - m_f)
            grids[i] = collect(range(lo_i, hi_i; length = ng))
        end

        cell_max = 0.0
        for pcode in 0:(n_pts_cell - 1)
            x = pcode
            @inbounds for i in 1:nv
                idx = (x % ng) + 1
                x = div(x, ng)
                y[i] = grids[i][idx]
            end
            F = Float64.(f_target(y))
            # Check F(y) in K_{B(q)}
            for i in 1:nv
                lo_t = bq[i] ? (th_vec[i] + m_f) : 0.0
                hi_t = bq[i] ? 1.0 : (th_vec[i] - m_f)
                if !(lo_t - 1.0e-12 <= F[i] <= hi_t + 1.0e-12)
                    self_map = false
                end
            end
            DF = Float64.(ForwardDiff.jacobian(f_target, y))
            frob = norm(DF)
            frob > cell_max && (cell_max = frob)
        end
        per_cell[q] = cell_max
        cell_max > overall_max_df && (overall_max_df = cell_max)
    end

    contraction = overall_max_df < bound
    return VelizCubaResult(
        self_map, contraction, self_map && contraction, overall_max_df, bound, m_f, per_cell
    )
end

# ==============================================================================
# 3. Syntax-Sensitivity Audit (Eq. 33)
# ==============================================================================

const _SYNTAX_COLS = (:family, :syntax_invariant, :max_abs_diff, :mean_abs_diff)
const _SYNTAX_TYPES = (Symbol, Bool, Float64, Float64)

"""
    SyntaxSensitivityResult

Comparison of two Boolean-equivalent expressions `expr1` and `expr2` across syntax-invariant
(`BooleCube`, `NormalizedHillCube`) and syntax-sensitive (`NetfluxHill`,
`RecursiveLogistic`) continuous converters (Eq. 33), returned by
[`syntax_sensitivity_audit`](@ref). Implements the `Tables.jl` interface.
"""
struct SyntaxSensitivityResult
    boolean_equivalent::Bool
    families::Vector{Symbol}
    syntax_invariant::Vector{Bool}
    max_abs_diff::Vector{Float64}
    mean_abs_diff::Vector{Float64}
    n_points::Int
end

Base.length(r::SyntaxSensitivityResult) = length(r.families)
Tables.istable(::Type{SyntaxSensitivityResult}) = true
Tables.rowaccess(::Type{SyntaxSensitivityResult}) = true
Tables.columnaccess(::Type{SyntaxSensitivityResult}) = true
Tables.schema(::SyntaxSensitivityResult) = Tables.Schema(_SYNTAX_COLS, _SYNTAX_TYPES)

function Tables.columns(r::SyntaxSensitivityResult)
    return NamedTuple{_SYNTAX_COLS}(
        (r.families, r.syntax_invariant, r.max_abs_diff, r.mean_abs_diff)
    )
end

function Tables.rows(r::SyntaxSensitivityResult)
    n = length(r)
    out = Vector{NamedTuple{_SYNTAX_COLS, Tuple{_SYNTAX_TYPES...}}}(undef, n)
    @inbounds for i in 1:n
        out[i] = NamedTuple{_SYNTAX_COLS}(
            (r.families[i], r.syntax_invariant[i], r.max_abs_diff[i], r.mean_abs_diff[i])
        )
    end
    return out
end

function Base.show(io::IO, r::SyntaxSensitivityResult)
    return print(
        io, "SyntaxSensitivityResult(boolean_equivalent=", r.boolean_equivalent,
        ", n_points=", r.n_points, ")"
    )
end

"""
    syntax_sensitivity_audit(expr1::BooleanExpr,
                             expr2::BooleanExpr,
                             vars::AbstractVector{Symbol};
                             n_points = 64,
                             n_hill = 3.0,
                             k_hill = 0.5,
                             ec50 = 0.5,
                             n_netflux = 1.4,
                             lambda = 10.0,
                             theta = 0.5,
                             rng = Xoshiro(1)) -> SyntaxSensitivityResult

Audit whether two Boolean-equivalent formulas (such as `A & (B | C)` vs
`(A & B) | (A & C)` in Eq. 33, or `A & A` vs `A`) produce identical continuous targets
across `BooleCube`, `NormalizedHillCube`, `NetfluxHill`, and `RecursiveLogistic`
realizations over interior points in ``(0, 1)^d``.
"""
function syntax_sensitivity_audit(
        expr1::BooleanExpr,
        expr2::BooleanExpr,
        vars::AbstractVector{Symbol};
        n_points::Integer = 64,
        n_hill::Real = 3.0,
        k_hill::Real = 0.5,
        ec50::Real = 0.5,
        n_netflux::Real = 1.4,
        lambda::Real = 10.0,
        theta::Real = 0.5,
        rng::AbstractRNG = Xoshiro(1)
    )::SyntaxSensitivityResult
    vs = Symbol[v for v in vars]
    t1 = truth_table(expr1, vs)
    t2 = truth_table(expr2, vs)
    equiv = (t1 == t2)

    target_sym = Symbol(:__audit_target__)
    bn1 = BooleanNetwork([target_sym], vs, [BooleanRule(target_sym, expr1; regulators = vs)])
    bn2 = BooleanNetwork([target_sym], vs, [BooleanRule(target_sym, expr2; regulators = vs)])

    r_bc1 = boole_cube(bn1)
    r_bc2 = boole_cube(bn2)
    r_hc1 = hill_cube(bn1; n = n_hill, k = k_hill, normalized = true, transform_inputs = true)
    r_hc2 = hill_cube(bn2; n = n_hill, k = k_hill, normalized = true, transform_inputs = true)
    r_nf1 = netflux_hill(bn1; n = n_netflux, ec50 = ec50, transform_inputs = true)
    r_nf2 = netflux_hill(bn2; n = n_netflux, ec50 = ec50, transform_inputs = true)
    r_rl1 = recursive_logistic(
        bn1; lambda = lambda, theta = theta, input_theta = theta, transform_inputs = true
    )
    r_rl2 = recursive_logistic(
        bn2; lambda = lambda, theta = theta, input_theta = theta, transform_inputs = true
    )

    np = Int(n_points)
    np >= 1 || throw(RealizationError("n_points must be >= 1"))
    d = length(vs)
    pts = Vector{Vector{Float64}}(undef, np)
    pts[1] = fill(0.5, d)
    for k in 2:np
        pts[k] = Float64[0.05 + 0.9 * rand(rng) for _ in 1:d]
    end

    pairs_to_test = Tuple{Symbol, AbstractRealization, AbstractRealization}[
        (:boole_cube, r_bc1, r_bc2),
        (:normalized_hill_cube, r_hc1, r_hc2),
        (:netflux_hill, r_nf1, r_nf2),
        (:recursive_logistic, r_rl1, r_rl2),
    ]

    fams = Symbol[]
    invs = Bool[]
    maxds = Float64[]
    meands = Float64[]
    x0 = Float64[0.5]

    for (fam, ra, rb) in pairs_to_test
        md = 0.0
        sd = 0.0
        for p in pts
            va = Float64(evaluate_target(ra, x0; inputs = p)[1])
            vb = Float64(evaluate_target(rb, x0; inputs = p)[1])
            diff = abs(va - vb)
            diff > md && (md = diff)
            sd += diff
        end
        push!(fams, fam)
        push!(invs, md <= 1.0e-12)
        push!(maxds, md)
        push!(meands, sd / np)
    end
    return SyntaxSensitivityResult(equiv, fams, invs, maxds, meands, np)
end

# ==============================================================================
# 4. Trap-Space Face Invariance Check (Schwieger, Siebert & Röblitz 2018)
# ==============================================================================

"""
    TrapSpaceInvarianceResult

Schwieger, Siebert & Röblitz (2018) boundary-face invariance audit over all non-trivial
trap spaces of a Boolean network realization, returned by
[`trap_space_invariance_check`](@ref).

Normalized HillCubes and BooleCubes keep every trap-space face strictly invariant
(`max_face_leak <= atol`), whereas unnormalized HillCubes (`h(1) < 1`) generally leak
inward from high (`x_i = 1`) faces and require threshold-separated invariant tubes instead.
"""
struct TrapSpaceInvarianceResult
    n_trap_spaces::Int
    all_faces_invariant::Bool
    max_face_leak::Float64
    per_trap_space::Vector{NamedTuple{(:fixed, :invariant, :max_leak), Tuple{Dict{Symbol, Bool}, Bool, Float64}}}
end

function Base.show(io::IO, r::TrapSpaceInvarianceResult)
    return print(
        io, "TrapSpaceInvarianceResult(", r.n_trap_spaces, " trap space(s), ",
        "all_faces_invariant=", r.all_faces_invariant,
        ", max_leak=", round(r.max_face_leak; sigdigits = 4), ")"
    )
end

"""
    trap_space_invariance_check(real::AbstractRealization;
                                inputs = nothing,
                                n_samples = 32,
                                atol = 1e-10,
                                rng = Xoshiro(1),
                                max_vars = 12) -> TrapSpaceInvarianceResult

Audit whether every non-trivial Boolean trap space of `network(real)` corresponds to an
exact forward-invariant boundary face of the continuous ODE `real` (Schwieger, Siebert &
Röblitz 2018).
"""
function trap_space_invariance_check(
        real::AbstractRealization;
        inputs = nothing,
        n_samples::Integer = 32,
        atol::Real = 1.0e-10,
        rng::AbstractRNG = Xoshiro(1),
        max_vars::Integer = 12
    )::TrapSpaceInvarianceResult
    bn = network(real)
    bn isa BooleanNetwork ||
        throw(RealizationError("trap_space_invariance_check requires a BooleanNetwork realization"))
    ts_list = trap_spaces(bn; inputs = inputs, include_trivial = false, max_vars = max_vars)
    nv = length(bn.variables)
    tol = Float64(atol)
    ns = Int(n_samples)
    per = NamedTuple{(:fixed, :invariant, :max_leak), Tuple{Dict{Symbol, Bool}, Bool, Float64}}[]
    global_max = 0.0
    all_inv = true

    for ts in ts_list
        ts_max = 0.0
        for s_idx in 1:ns
            x = Float64[rand(rng) for _ in 1:nv]
            for (i, v) in enumerate(bn.variables)
                if haskey(ts.fixed, v)
                    x[i] = ts.fixed[v] ? 1.0 : 0.0
                end
            end
            dx = Float64.(rhs(real, x; inputs = inputs))
            for (i, v) in enumerate(bn.variables)
                haskey(ts.fixed, v) || continue
                leak = abs(dx[i])
                leak > ts_max && (ts_max = leak)
            end
        end
        inv_ok = ts_max <= tol
        inv_ok || (all_inv = false)
        ts_max > global_max && (global_max = ts_max)
        push!(per, (fixed = copy(ts.fixed), invariant = inv_ok, max_leak = ts_max))
    end
    return TrapSpaceInvarianceResult(length(ts_list), all_inv, global_max, per)
end

# ==============================================================================
# 5. Ecological Resilience Diagnostics (Eqs. 48-51)
# ==============================================================================

"""
    LocalRecoveryResult

Local asymptotic stability, recovery rate ``r_\\infty`` (Eq. 49), characteristic e-folding
time ``1 / r_\\infty``, and initial reactivity ``\\nu_0`` (Neubert & Caswell 1997; Arnoldi
et al. 2018) at an equilibrium ``x^*``, returned by [`local_recovery_rate`](@ref).

# Fields
- `xstar::Vector{Float64}`
- `jacobian::Matrix{Float64}`: Eq. 48 Jacobian ``J(x^*)``.
- `eigenvalues::Vector{ComplexF64}`
- `recovery_rate::Float64`: ``r_\\infty = -\\max_k \\operatorname{Re}\\lambda_k(J)`` (positive
  iff locally asymptotically stable).
- `return_time::Float64`: characteristic e-folding time ``1 / r_\\infty`` (`Inf` if unstable).
- `reactivity::Float64`: ``\\nu_0 = \\lambda_{\\max}((J + J^\\top)/2)`` (positive values
  indicate initial transient amplification even when locally stable).
- `is_stable::Bool`: `recovery_rate > 0.0`.
- `is_reactive::Bool`: `reactivity > 0.0`.
"""
struct LocalRecoveryResult
    xstar::Vector{Float64}
    jacobian::Matrix{Float64}
    eigenvalues::Vector{ComplexF64}
    recovery_rate::Float64
    return_time::Float64
    reactivity::Float64
    is_stable::Bool
    is_reactive::Bool
end

function Base.show(io::IO, r::LocalRecoveryResult)
    return print(
        io, "LocalRecoveryResult(r_∞=", round(r.recovery_rate; digits = 4),
        ", ν_0=", round(r.reactivity; digits = 4),
        ", stable=", r.is_stable, ", reactive=", r.is_reactive, ")"
    )
end

"""
    local_recovery_rate(real::AbstractRealization,
                        xstar::AbstractVector{<:Real};
                        inputs = nothing) -> LocalRecoveryResult

Compute the local Jacobian (Eq. 48), asymptotic recovery rate
``r_\\infty = -\\max_k \\operatorname{Re}\\lambda_k(J)`` (Eq. 49), and initial reactivity
``\\nu_0 = \\lambda_{\\max}((J + J^\\top)/2)`` at `xstar`.
"""
function local_recovery_rate(
        real::AbstractRealization,
        xstar::AbstractVector{<:Real};
        inputs = nothing
    )::LocalRecoveryResult
    _check_state_length(real, xstar)
    xf = Float64[Float64(v) for v in xstar]
    J = jacobian(real, xf; inputs = inputs)
    evs = ComplexF64.(eigvals(J))
    r_inf = -maximum(Base.real, evs)
    nu0 = maximum(eigvals(Symmetric(0.5 .* (J .+ J'))))
    stab = r_inf > 0.0
    t_ret = stab ? (1.0 / r_inf) : Inf
    return LocalRecoveryResult(xf, J, evs, r_inf, t_ret, nu0, stab, nu0 > 0.0)
end

"""
    BasinStabilityResult

Distribution-weighted pulse basin stability ``S_\\rho(A \\mid x_0)`` (Menck et al. 2013;
Eq. 50 of the ecosystem review), returned by [`pulse_basin_stability`](@ref).

# Fields
- `basin_stability::Float64`: estimated return probability ``\\hat S_\\rho(A \\mid x_0)``.
- `se::Float64`: binomial Monte Carlo standard error.
- `n_returned::Int`: number of perturbed trajectories returning within `tol` of `attractor`.
- `n_samples::Int`: total perturbations evaluated.
- `final_distances::Vector{Float64}`: Euclidean distances from `attractor` at `tspan[2]`.
"""
struct BasinStabilityResult
    basin_stability::Float64
    se::Float64
    n_returned::Int
    n_samples::Int
    final_distances::Vector{Float64}
end

function Base.show(io::IO, r::BasinStabilityResult)
    return print(
        io, "BasinStabilityResult(S_ρ=", round(r.basin_stability; digits = 4),
        " ± ", round(r.se; digits = 4), ", returned=", r.n_returned, "/", r.n_samples, ")"
    )
end

"""
    pulse_basin_stability(real::AbstractRealization,
                          attractor::AbstractVector{<:Real},
                          x0::AbstractVector{<:Real},
                          sampler;
                          n_samples = 200,
                          tspan = (0.0, 50.0),
                          tol = 0.05,
                          inputs = nothing,
                          rng = Xoshiro(1),
                          kwargs...) -> BasinStabilityResult

Estimate the distribution-weighted pulse basin stability (Eq. 50):

```math
S_\\rho(A \\mid x_0) = \\int \\mathbf{1}_{\\mathcal{B}(A)}(x_0 + \\Delta)\\,\\rho(\\Delta)\\,d\\Delta,
```

by drawing `n_samples` perturbed states `u_pert = sampler(x0, rng)`, integrating each
trajectory with [`simulate_realization`](@ref), and classifying return via
`norm(u_final - attractor) <= tol`.
"""
function pulse_basin_stability(
        real::AbstractRealization,
        attractor::AbstractVector{<:Real},
        x0::AbstractVector{<:Real},
        sampler;
        n_samples::Integer = 200,
        tspan::Tuple{Real, Real} = (0.0, 50.0),
        tol::Real = 0.05,
        inputs = nothing,
        rng::AbstractRNG = Xoshiro(1),
        kwargs...
    )::BasinStabilityResult
    _check_state_length(real, attractor)
    _check_state_length(real, x0)
    ns = Int(n_samples)
    ns >= 1 || throw(RealizationError("n_samples must be >= 1"))
    tolf = Float64(tol)
    tolf > 0.0 || throw(RealizationError("tol must be > 0"))
    att = Float64[Float64(v) for v in attractor]
    base = Float64[Float64(v) for v in x0]

    dists = Vector{Float64}(undef, ns)
    n_ret = 0
    for k in 1:ns
        u_pert = Float64.(sampler(copy(base), rng))
        traj = simulate_realization(real, u_pert, tspan; inputs = inputs, kwargs...)
        u_end = traj.u[end, :]
        d = norm(u_end .- att)
        dists[k] = d
        d <= tolf && (n_ret += 1)
    end
    p = n_ret / ns
    se = sqrt(p * (1.0 - p) / ns)
    return BasinStabilityResult(p, se, n_ret, ns, dists)
end

"""
    FunctionalDeficitResult

Transient ecological functional-loss diagnostics (Eq. 51 of the ecosystem review), returned
by [`functional_deficit`](@ref):

```math
D_H(t) = \\left[\\frac{H_b(t) - H(t)}{H_b(t)}\\right]_+, \\qquad
L_H(T) = \\int_{t_0}^{T} D_H(t)\\,dt.
```

# Fields
- `t::Vector{Float64}`: trajectory time grid.
- `outcome::Vector{Float64}`: ecological outcome ``H(t) = h(x(t))``.
- `baseline::Vector{Float64}`: positive undisturbed reference ``H_b(t)``.
- `deficit::Vector{Float64}`: instantaneous relative deficit ``D_H(t) \\ge 0``.
- `max_deficit::Float64`: peak proportional functional impact ``\\max_t D_H(t)``.
- `cumulative_loss::Float64`: integrated functional loss ``L_H(T)`` (trapezoidal rule).
- `recovery_time::Float64`: elapsed time from `t[1]` until ``D_H(t) \\le \\text{recovery\\_tol}``
  holds continuously for `hold_duration` (and remains recovered at `T`), or `Inf` if never
  recovered.
"""
struct FunctionalDeficitResult
    t::Vector{Float64}
    outcome::Vector{Float64}
    baseline::Vector{Float64}
    deficit::Vector{Float64}
    max_deficit::Float64
    cumulative_loss::Float64
    recovery_time::Float64
end

function Base.show(io::IO, r::FunctionalDeficitResult)
    return print(
        io, "FunctionalDeficitResult(max_deficit=", round(r.max_deficit; digits = 4),
        ", cumulative_loss=", round(r.cumulative_loss; digits = 4),
        ", recovery_time=", isinf(r.recovery_time) ? "Inf" : round(r.recovery_time; digits = 3),
        ")"
    )
end

"""
    functional_deficit(real::AbstractRealization,
                       u0::AbstractVector{<:Real},
                       tspan::Tuple{Real, Real},
                       h_fn,
                       h_baseline;
                       inputs = nothing,
                       recovery_tol = 0.05,
                       hold_duration = 0.0,
                       kwargs...) -> FunctionalDeficitResult

Simulate `real` from disturbed initial state `u0` over `tspan` and compute the peak
functional deficit `max_deficit`, cumulative functional loss ``L_H(T)`` (`cumulative_loss`),
and `recovery_time` (Eq. 51).

`h_baseline` may be either a positive scalar reference or a callable `h_baseline(t)`
providing a contemporaneous undisturbed reference trajectory.
"""
function functional_deficit(
        real::AbstractRealization,
        u0::AbstractVector{<:Real},
        tspan::Tuple{Real, Real},
        h_fn,
        h_baseline;
        inputs = nothing,
        recovery_tol::Real = 0.05,
        hold_duration::Real = 0.0,
        kwargs...
    )::FunctionalDeficitResult
    rtol = Float64(recovery_tol)
    hold = Float64(hold_duration)
    (isfinite(rtol) && rtol >= 0.0) ||
        throw(RealizationError("recovery_tol must be finite and non-negative"))
    (isfinite(hold) && hold >= 0.0) ||
        throw(RealizationError("hold_duration must be finite and non-negative"))

    traj = simulate_realization(real, u0, tspan; inputs = inputs, kwargs...)
    nt = length(traj.t)
    H = Vector{Float64}(undef, nt)
    Hb = Vector{Float64}(undef, nt)
    D = Vector{Float64}(undef, nt)

    for k in 1:nt
        tk = traj.t[k]
        hk = Float64(h_fn(@view traj.u[k, :]))
        hbk = h_baseline isa Real ? Float64(h_baseline) : Float64(h_baseline(tk))
        (isfinite(hbk) && hbk > 0.0) ||
            throw(RealizationError("baseline H_b($tk) must be finite and strictly positive, got $hbk"))
        H[k] = hk
        Hb[k] = hbk
        D[k] = max(0.0, (hbk - hk) / hbk)
    end

    max_d = maximum(D)
    cum = 0.0
    @inbounds for k in 2:nt
        cum += 0.5 * (D[k - 1] + D[k]) * (traj.t[k] - traj.t[k - 1])
    end

    rec_t = Inf
    t_end = traj.t[end]
    for k in 1:nt
        D[k] <= rtol || continue
        target_hold_t = min(t_end, traj.t[k] + hold)
        ok = true
        for j in k:nt
            if D[j] > rtol
                ok = false
                break
            end
            if hold > 0.0 && traj.t[j] >= target_hold_t
                break
            end
        end
        if ok && D[end] <= rtol
            rec_t = traj.t[k] - traj.t[1]
            break
        end
    end

    return FunctionalDeficitResult(traj.t, H, Hb, D, max_d, cum, rec_t)
end
