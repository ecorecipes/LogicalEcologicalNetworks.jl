using EcologicalInterfaces
using ForwardDiff
using JSON
using LinearAlgebra
using LogicalEcologicalNetworks
using Random
using SciMLBase
using Statistics
using Tables
using Test

@testset "LogicalEcologicalNetworks" begin
    # Must run BEFORE loading weak-dependency companion packages so
    # MissingLogicalExtensionError stubs are genuinely exercised.
    include("test_extension_stubs.jl")

    using CausalLoopDiagrams: CausalLoopDiagrams
    using DecisionAnalysis: DecisionAnalysis
    using DynamicalResilience: DynamicalResilience
    using EcologicalSensitivity: EcologicalSensitivity
    using ExpertElicitation: ExpertElicitation
    using ModelProvenance: ModelProvenance
    using ResilienceCore: ResilienceCore

    include("test_core_and_io.jl")
    include("test_discrete_mp_dsgrn.jl")
    include("test_realizations_and_diagnostics.jl")
    include("test_extensions.jl")
    include("test_docstrings.jl")
    include("test_aqua.jl")
    include("test_jet.jl")
end
