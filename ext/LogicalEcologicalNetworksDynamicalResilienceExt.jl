module LogicalEcologicalNetworksDynamicalResilienceExt

using DynamicalResilience: DynamicalResilience, basin_stability, isstable, linearise,
    potential_1d, reactivity, resilience, steady_state
using LinearAlgebra: norm
using LogicalEcologicalNetworks: AbstractRealization, RealizationResilienceProfile,
    functional_deficit, nvars, pulse_basin_stability, to_ode_problem
using Random: AbstractRNG, Xoshiro

function _realization_resilience_profile(
        real::AbstractRealization,
        xstar::AbstractVector{<:Real},
        u0::AbstractVector{<:Real},
        tspan::Tuple{Real, Real};
        inputs = nothing,
        alg = nothing,
        h_fn = nothing,
        h_baseline = nothing,
        sampler = nothing,
        n_samples::Integer = 100,
        tol::Real = 0.05,
        xrange::Tuple{Real, Real} = (0.0, 1.0),
        rng::AbstractRNG = Xoshiro(1),
        kwargs...
    )::RealizationResilienceProfile
    prob = to_ode_problem(real, u0, tspan; inputs = inputs)
    ss = steady_state(prob, Float64.(xstar); method = :newton)
    cj = linearise(prob, ss.u; check = false)
    res_val = Float64(resilience(cj))
    react_val = Float64(reactivity(cj))
    stab = Bool(isstable(cj))

    pot = nvars(real) == 1 ? potential_1d(prob, xrange) : nothing

    bs = if sampler === nothing
        nothing
    elseif alg !== nothing
        att = copy(ss.u)
        tolf = Float64(tol)
        ret_fn = let att = att, tolf = tolf
            u_end -> norm(u_end .- att) <= tolf
        end
        prob_eq = to_ode_problem(real, ss.u, tspan; inputs = inputs)
        basin_stability(
            prob_eq, alg;
            sample_perturbation = sampler,
            returned = ret_fn,
            trajectories = Int(n_samples),
            save_everystep = false
        )
    else
        pulse_basin_stability(
            real, ss.u, ss.u, sampler;
            n_samples = n_samples, tspan = tspan, tol = tol, inputs = inputs, rng = rng,
            kwargs...
        )
    end

    def = if h_fn === nothing
        nothing
    else
        base = h_baseline === nothing ? h_fn(ss.u) : h_baseline
        functional_deficit(real, u0, tspan, h_fn, base; inputs = inputs, kwargs...)
    end

    return RealizationResilienceProfile(
        ss.u, ss.converged, ss.residual, cj, res_val, react_val, stab, pot, bs, def
    )
end

end # module LogicalEcologicalNetworksDynamicalResilienceExt
