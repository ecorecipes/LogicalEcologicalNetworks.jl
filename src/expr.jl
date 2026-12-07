# Boolean expression AST preserving original formula syntax alongside canonical truth tables.
#
# Preserving the original AST is mathematically essential: function-level converters
# (BooleCube, HillCube, normalized HillCube, BoolODE) depend ONLY on the canonical truth
# table, whereas syntax-level converters (Netflux reaction clauses, Belgacem recursive
# product-of-logistics, fuzzy min/max) can diverge on Boolean-equivalent formulas such as
# `A & (B | C)` vs `(A & B) | (A & C)` or `A & A` vs `A`.

"""
    BooleanExpr

Abstract supertype for symbolic Boolean expressions in `LogicalEcologicalNetworks.jl`.
Concrete nodes are [`BoolVar`](@ref), [`BoolConst`](@ref), [`BoolNot`](@ref),
[`BoolAnd`](@ref), [`BoolOr`](@ref), and [`BoolXor`](@ref), constructed via
[`bvar`](@ref), [`bconst`](@ref), [`bnot`](@ref), [`band`](@ref), [`bor`](@ref),
[`bxor`](@ref), or the operators `!`, `&`, `|`, and `⊻`.

Expressions are **never silently simplified**: `A & A`, `A | !A`, and `A & (B | C)` vs
`(A & B) | (A & C)` retain their distinct AST structures so syntax-invariant and
syntax-sensitive ODE converters can be audited side by side.
"""
abstract type BooleanExpr end

"""
    BoolVar(name::Symbol) <: BooleanExpr

Variable leaf node in a [`BooleanExpr`](@ref) syntax tree.
"""
struct BoolVar <: BooleanExpr
    name::Symbol
end

BoolVar(name::AbstractString) = BoolVar(Symbol(name))

"""
    BoolConst(value::Bool) <: BooleanExpr

Constant Boolean literal (`true` or `false`) in a [`BooleanExpr`](@ref) syntax tree.
"""
struct BoolConst <: BooleanExpr
    value::Bool
end

"""
    BoolNot(arg::BooleanExpr) <: BooleanExpr

Logical negation node ``\\neg \\varphi`` in a [`BooleanExpr`](@ref) syntax tree.
"""
struct BoolNot <: BooleanExpr
    arg::BooleanExpr
end

"""
    BoolAnd(args::Vector{BooleanExpr}) <: BooleanExpr

Logical conjunction node ``\\varphi_1 \\land \\cdots \\land \\varphi_m`` in a
[`BooleanExpr`](@ref) syntax tree. Requires at least one argument.
"""
struct BoolAnd <: BooleanExpr
    args::Vector{BooleanExpr}
    function BoolAnd(args::AbstractVector{<:BooleanExpr})
        isempty(args) &&
            throw(LogicalValidationError("BoolAnd requires at least one argument"))
        return new(BooleanExpr[a for a in args])
    end
end

"""
    BoolOr(args::Vector{BooleanExpr}) <: BooleanExpr

Logical disjunction node ``\\varphi_1 \\lor \\cdots \\lor \\varphi_m`` in a
[`BooleanExpr`](@ref) syntax tree. Requires at least one argument.
"""
struct BoolOr <: BooleanExpr
    args::Vector{BooleanExpr}
    function BoolOr(args::AbstractVector{<:BooleanExpr})
        isempty(args) &&
            throw(LogicalValidationError("BoolOr requires at least one argument"))
        return new(BooleanExpr[a for a in args])
    end
end

"""
    BoolXor(lhs::BooleanExpr, rhs::BooleanExpr) <: BooleanExpr

Logical exclusive-OR node ``\\varphi \\oplus \\psi`` in a [`BooleanExpr`](@ref) syntax tree.
"""
struct BoolXor <: BooleanExpr
    lhs::BooleanExpr
    rhs::BooleanExpr
end

"""
    bvar(name::Union{Symbol, AbstractString}) -> BoolVar

Construct a [`BoolVar`](@ref) variable leaf node.
"""
bvar(name::Symbol) = BoolVar(name)
bvar(name::AbstractString) = BoolVar(Symbol(name))

"""
    bconst(value::Bool) -> BoolConst

Construct a [`BoolConst`](@ref) constant Boolean literal (`true` or `false`).
"""
bconst(value::Bool) = BoolConst(value)

"""
    bnot(expr::BooleanExpr) -> BoolNot

Construct a [`BoolNot`](@ref) negation node.
"""
bnot(expr::BooleanExpr) = BoolNot(expr)

"""
    band(args::BooleanExpr...) -> BoolAnd
    band(args::AbstractVector{<:BooleanExpr}) -> BoolAnd

Construct a [`BoolAnd`](@ref) conjunction node without simplifying duplicate or
redundant literals.
"""
band(args::BooleanExpr...) = BoolAnd(BooleanExpr[args...])
band(args::AbstractVector{<:BooleanExpr}) = BoolAnd(args)

"""
    bor(args::BooleanExpr...) -> BoolOr
    bor(args::AbstractVector{<:BooleanExpr}) -> BoolOr

Construct a [`BoolOr`](@ref) disjunction node without simplifying tautologies or
distributing conjunctions.
"""
bor(args::BooleanExpr...) = BoolOr(BooleanExpr[args...])
bor(args::AbstractVector{<:BooleanExpr}) = BoolOr(args)

"""
    bxor(lhs::BooleanExpr, rhs::BooleanExpr) -> BoolXor

Construct a [`BoolXor`](@ref) exclusive-OR node.
"""
bxor(lhs::BooleanExpr, rhs::BooleanExpr) = BoolXor(lhs, rhs)

Base.:!(e::BooleanExpr) = BoolNot(e)
Base.:&(a::BooleanExpr, b::BooleanExpr) = BoolAnd(BooleanExpr[a, b])
Base.:|(a::BooleanExpr, b::BooleanExpr) = BoolOr(BooleanExpr[a, b])
Base.:⊻(a::BooleanExpr, b::BooleanExpr) = BoolXor(a, b)

Base.:(==)(a::BoolVar, b::BoolVar) = a.name === b.name
Base.:(==)(a::BoolConst, b::BoolConst) = a.value === b.value
Base.:(==)(a::BoolNot, b::BoolNot) = a.arg == b.arg
Base.:(==)(a::BoolAnd, b::BoolAnd) = a.args == b.args
Base.:(==)(a::BoolOr, b::BoolOr) = a.args == b.args
Base.:(==)(a::BoolXor, b::BoolXor) = a.lhs == b.lhs && a.rhs == b.rhs

Base.hash(a::BoolVar, h::UInt) = hash(a.name, hash(:BoolVar, h))
Base.hash(a::BoolConst, h::UInt) = hash(a.value, hash(:BoolConst, h))
Base.hash(a::BoolNot, h::UInt) = hash(a.arg, hash(:BoolNot, h))
Base.hash(a::BoolAnd, h::UInt) = hash(a.args, hash(:BoolAnd, h))
Base.hash(a::BoolOr, h::UInt) = hash(a.args, hash(:BoolOr, h))
Base.hash(a::BoolXor, h::UInt) = hash(a.rhs, hash(a.lhs, hash(:BoolXor, h)))

function _write_expr(io::IO, e::BoolVar, ::Int)
    return print(io, e.name)
end

function _write_expr(io::IO, e::BoolConst, ::Int)
    return print(io, e.value ? "1" : "0")
end

function _write_expr(io::IO, e::BoolNot, ::Int)
    print(io, "!")
    if e.arg isa BoolVar || e.arg isa BoolConst || e.arg isa BoolNot
        return _write_expr(io, e.arg, 4)
    end
    print(io, "(")
    _write_expr(io, e.arg, 0)
    return print(io, ")")
end

function _write_expr(io::IO, e::BoolAnd, parent_prec::Int)
    parens = parent_prec > 3
    parens && print(io, "(")
    for (i, a) in enumerate(e.args)
        i > 1 && print(io, " & ")
        _write_expr(io, a, 3)
    end
    parens && print(io, ")")
    return nothing
end

function _write_expr(io::IO, e::BoolXor, parent_prec::Int)
    parens = parent_prec > 2
    parens && print(io, "(")
    _write_expr(io, e.lhs, 3)
    print(io, " ^ ")
    _write_expr(io, e.rhs, 3)
    parens && print(io, ")")
    return nothing
end

function _write_expr(io::IO, e::BoolOr, parent_prec::Int)
    parens = parent_prec > 1
    parens && print(io, "(")
    for (i, a) in enumerate(e.args)
        i > 1 && print(io, " | ")
        _write_expr(io, a, 1)
    end
    parens && print(io, ")")
    return nothing
end

"""
    expr_to_string(expr::BooleanExpr) -> String

Format a [`BooleanExpr`](@ref) in standard BoolNet `.bnet` ASCII syntax (`!`, `&`, `|`,
`^`, `0`, `1`).
"""
function expr_to_string(expr::BooleanExpr)::String
    io = IOBuffer()
    _write_expr(io, expr, 0)
    return String(take!(io))
end

Base.show(io::IO, expr::BooleanExpr) = _write_expr(io, expr, 0)

# Variable extraction and evaluation
# ----------------------------------

function _collect_vars!(vars::Vector{Symbol}, seen::Set{Symbol}, e::BoolVar)
    if !(e.name in seen)
        push!(seen, e.name)
        push!(vars, e.name)
    end
    return vars
end

_collect_vars!(vars::Vector{Symbol}, ::Set{Symbol}, ::BoolConst) = vars
_collect_vars!(vars::Vector{Symbol}, seen::Set{Symbol}, e::BoolNot) =
    _collect_vars!(vars, seen, e.arg)

function _collect_vars!(vars::Vector{Symbol}, seen::Set{Symbol}, e::BoolAnd)
    for a in e.args
        _collect_vars!(vars, seen, a)
    end
    return vars
end

function _collect_vars!(vars::Vector{Symbol}, seen::Set{Symbol}, e::BoolOr)
    for a in e.args
        _collect_vars!(vars, seen, a)
    end
    return vars
end

function _collect_vars!(vars::Vector{Symbol}, seen::Set{Symbol}, e::BoolXor)
    _collect_vars!(vars, seen, e.lhs)
    return _collect_vars!(vars, seen, e.rhs)
end

"""
    expr_variables(expr::BooleanExpr) -> Vector{Symbol}

Return the unique variable symbols appearing in `expr`, in deterministic order of first
left-to-right occurrence.
"""
function expr_variables(expr::BooleanExpr)::Vector{Symbol}
    vars = Symbol[]
    seen = Set{Symbol}()
    return _collect_vars!(vars, seen, expr)
end

function _lookup_bool(env::AbstractDict{Symbol, Bool}, name::Symbol)::Bool
    haskey(env, name) ||
        throw(LogicalValidationError("variable :$name missing from Boolean environment"))
    return env[name]
end

function _lookup_bool(env::AbstractDict{Symbol}, name::Symbol)::Bool
    haskey(env, name) ||
        throw(LogicalValidationError("variable :$name missing from Boolean environment"))
    return Bool(env[name])
end

function _lookup_bool(env::NamedTuple, name::Symbol)::Bool
    hasproperty(env, name) ||
        throw(LogicalValidationError("variable :$name missing from Boolean environment"))
    return Bool(getproperty(env, name))
end

"""
    eval_expr(expr::BooleanExpr, env) -> Bool

Evaluate `expr` under Boolean assignment `env` (an `AbstractDict{Symbol}` or `NamedTuple`).
Throws [`LogicalValidationError`](@ref) if any variable in `expr` is absent from `env`.
"""
function eval_expr(expr::BoolVar, env)::Bool
    return _lookup_bool(env, expr.name)
end

eval_expr(expr::BoolConst, env)::Bool = expr.value
eval_expr(expr::BoolNot, env)::Bool = !eval_expr(expr.arg, env)

function eval_expr(expr::BoolAnd, env)::Bool
    for a in expr.args
        eval_expr(a, env) || return false
    end
    return true
end

function eval_expr(expr::BoolOr, env)::Bool
    for a in expr.args
        eval_expr(a, env) && return true
    end
    return false
end

function eval_expr(expr::BoolXor, env)::Bool
    return xor(eval_expr(expr.lhs, env), eval_expr(expr.rhs, env))
end

# Fast integer-bitmask evaluation for truth-table generation (avoids dict allocations per row).
function _eval_expr_bits(expr::BoolVar, idx_map::Dict{Symbol, Int}, mask::Int)::Bool
    pos = get(idx_map, expr.name, 0)
    pos == 0 && throw(
        LogicalValidationError(
            "variable :$(expr.name) in expression is not listed in regulator vector"
        )
    )
    return ((mask >> (pos - 1)) & 1) == 1
end

_eval_expr_bits(expr::BoolConst, ::Dict{Symbol, Int}, ::Int)::Bool = expr.value
_eval_expr_bits(expr::BoolNot, idx_map::Dict{Symbol, Int}, mask::Int)::Bool =
    !_eval_expr_bits(expr.arg, idx_map, mask)

function _eval_expr_bits(expr::BoolAnd, idx_map::Dict{Symbol, Int}, mask::Int)::Bool
    for a in expr.args
        _eval_expr_bits(a, idx_map, mask) || return false
    end
    return true
end

function _eval_expr_bits(expr::BoolOr, idx_map::Dict{Symbol, Int}, mask::Int)::Bool
    for a in expr.args
        _eval_expr_bits(a, idx_map, mask) && return true
    end
    return false
end

function _eval_expr_bits(expr::BoolXor, idx_map::Dict{Symbol, Int}, mask::Int)::Bool
    return xor(
        _eval_expr_bits(expr.lhs, idx_map, mask),
        _eval_expr_bits(expr.rhs, idx_map, mask)
    )
end

"""
    truth_table(expr::BooleanExpr, vars::AbstractVector{Symbol}) -> Vector{Bool}

Compile `expr` into its canonical truth table of length ``2^d`` (`d = length(vars)`).

# Bit-ordering convention
Row `idx` (1-based, `1 <= idx <= 2^d`) encodes the Boolean vector `b` with
`idx = 1 + sum(Int(b[r]) << (r - 1) for r in 1:d)`, so `vars[1]` is the least significant
bit (`bit 0`), `vars[2]` is `bit 1`, and so on.

Throws [`LogicalValidationError`](@ref) if `vars` contains duplicates, exceeds 20
regulators, or omits a variable appearing in `expr`.
"""
function truth_table(expr::BooleanExpr, vars::AbstractVector{Symbol})::Vector{Bool}
    d = length(vars)
    allunique(vars) ||
        throw(LogicalValidationError("truth_table variable list contains duplicates: $vars"))
    d <= 20 ||
        throw(
        LogicalValidationError(
            "truth_table supports at most 20 regulators per rule (got $d)"
        )
    )
    idx_map = Dict{Symbol, Int}()
    for (r, v) in enumerate(vars)
        idx_map[v] = r
    end
    nrows = 1 << d
    tbl = Vector{Bool}(undef, nrows)
    @inbounds for mask in 0:(nrows - 1)
        tbl[mask + 1] = _eval_expr_bits(expr, idx_map, mask)
    end
    return tbl
end

"""
    dnf_expr(table::AbstractVector{Bool}, vars::AbstractVector{Symbol}) -> BooleanExpr

Synthesise a canonical disjunctive normal form (sum-of-minterms) [`BooleanExpr`](@ref)
matching `table` over `vars` under the package bit-ordering convention.
"""
function dnf_expr(
        table::AbstractVector{Bool},
        vars::AbstractVector{Symbol}
    )::BooleanExpr
    d = length(vars)
    length(table) == (1 << d) ||
        throw(
        LogicalValidationError(
            "truth table length ($(length(table))) must equal 2^$(d) ($(1 << d))"
        )
    )
    if d == 0
        return BoolConst(table[1])
    end
    terms = BooleanExpr[]
    nrows = 1 << d
    for mask in 0:(nrows - 1)
        table[mask + 1] || continue
        lits = Vector{BooleanExpr}(undef, d)
        for r in 1:d
            bit = ((mask >> (r - 1)) & 1) == 1
            lits[r] = bit ? BoolVar(vars[r]) : BoolNot(BoolVar(vars[r]))
        end
        push!(terms, d == 1 ? lits[1] : BoolAnd(lits))
    end
    isempty(terms) && return BoolConst(false)
    length(terms) == 1 && return terms[1]
    return BoolOr(terms)
end
