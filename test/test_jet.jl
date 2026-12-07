using JET: JET

@testset "JET static analysis" begin
    JET.test_package(
        LogicalEcologicalNetworks; target_modules = (LogicalEcologicalNetworks,),
        toplevel_logger = nothing
    )
end
