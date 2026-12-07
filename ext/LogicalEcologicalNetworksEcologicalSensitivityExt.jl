module LogicalEcologicalNetworksEcologicalSensitivityExt

using EcologicalSensitivity: ThreeAxisDecompositionResult, vuc_decomposition
using LogicalEcologicalNetworks: AbstractRealization

function _realization_vuc_decomposition(
        realizations_by_name,
        v_draws,
        u_draws,
        eval_fn;
        v_weights = nothing,
        u_weights = nothing,
        conception_weights = nothing
    )::ThreeAxisDecompositionResult
    f_wrapped = let eval_fn = eval_fn
        (v, u, real) -> Float64(eval_fn(real, v, u))
    end
    return vuc_decomposition(
        f_wrapped, v_draws, u_draws, realizations_by_name;
        v_weights = v_weights,
        u_weights = u_weights,
        conception_weights = conception_weights
    )
end

end # module LogicalEcologicalNetworksEcologicalSensitivityExt
