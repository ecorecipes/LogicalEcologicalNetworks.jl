module LogicalEcologicalNetworksResilienceCoreExt

using LinearAlgebra: norm
using LogicalEcologicalNetworks: AbstractRealization, jacobian, rhs
using ResilienceCore: ContinuousJacobian, ResilienceCore

function ResilienceCore.linearise(
        real::AbstractRealization,
        xstar::AbstractVector{<:Real};
        inputs = nothing,
        tol::Real = 1.0e-8,
        check::Bool = true,
        equilibrium::Union{Nothing, AbstractVector{<:Real}} = nothing
    )::ContinuousJacobian
    xf = Float64[Float64(v) for v in xstar]
    if check
        f = Float64.(rhs(real, xf; inputs = inputs))
        res = norm(f, Inf)
        bound = Float64(tol) * max(1.0, norm(xf, Inf))
        res <= bound ||
            throw(
            ArgumentError(
                "xstar is not an equilibrium of $(typeof(real)): ‖f(xstar)‖∞ = $res > $bound " *
                    "(pass check = false to linearise away from equilibrium)"
            )
        )
    end
    J = jacobian(real, xf; inputs = inputs)
    eq = equilibrium === nothing ? xf : Float64[Float64(v) for v in equilibrium]
    return ContinuousJacobian(J, eq)
end

end # module LogicalEcologicalNetworksResilienceCoreExt
