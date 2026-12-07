# Typed exception hierarchy for LogicalEcologicalNetworks.jl (ADR 0013).

"""
    LogicalNetworkError <: Exception

Abstract root exception type for all domain errors thrown by
`LogicalEcologicalNetworks.jl`.
"""
abstract type LogicalNetworkError <: Exception end

"""
    LogicalValidationError(message::String) <: LogicalNetworkError

Raised when a logical network, Boolean expression, truth table, multilevel specification,
signed/ranked matrix, or serialised `.bnet` / SBML-qual document violates structural or
mathematical invariants.
"""
struct LogicalValidationError <: LogicalNetworkError
    message::String
end

Base.showerror(io::IO, e::LogicalValidationError) =
    print(io, "LogicalValidationError: ", e.message)

"""
    RealizationError(message::String) <: LogicalNetworkError

Raised when constructing or evaluating a continuous ODE realization violates family-specific
mathematical constraints (for example Netflux ``\\mathrm{EC}_{50}^n < 1/2``, Mendoza–Xenarios
unit-cube invariance ``\\gamma_i \\ge 1``, non-unate signed topology conversion, or invalid
threshold ordering).
"""
struct RealizationError <: LogicalNetworkError
    message::String
end

Base.showerror(io::IO, e::RealizationError) =
    print(io, "RealizationError: ", e.message)

"""
    MissingLogicalExtensionError(func::Symbol, package::Symbol) <: LogicalNetworkError

Raised when an optional ecosystem-bridge entry point `func` is called before its companion
weak-dependency package `package` has been loaded with `using <package>`.
"""
struct MissingLogicalExtensionError <: LogicalNetworkError
    func::Symbol
    package::Symbol
end

function Base.showerror(io::IO, e::MissingLogicalExtensionError)
    return print(
        io,
        "MissingLogicalExtensionError: `",
        e.func,
        "` requires the optional extension for `",
        e.package,
        ".jl`. Load it with `using ",
        e.package,
        "` and retry."
    )
end
