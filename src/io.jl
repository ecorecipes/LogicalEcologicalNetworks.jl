# BoolNet (.bnet) and MathML-complete SBML-qual pure-Julia I/O, plus Tables.jl views.

# ==============================================================================
# 1. BoolNet (.bnet) Parser & Writer
# ==============================================================================

struct _BNetToken
    kind::Symbol   # :ident, :const, :not, :and, :or, :xor, :lparen, :rparen, :eof
    text::String
end

function _tokenize_bnet_expr(s::AbstractString)::Vector{_BNetToken}
    tokens = _BNetToken[]
    str = String(s)
    i = firstindex(str)
    last_i = lastindex(str)
    while i <= last_i
        c = str[i]
        if isspace(c)
            i = nextind(str, i)
            continue
        elseif c == '('
            push!(tokens, _BNetToken(:lparen, "("))
            i = nextind(str, i)
        elseif c == ')'
            push!(tokens, _BNetToken(:rparen, ")"))
            i = nextind(str, i)
        elseif c == '!' || c == '~'
            push!(tokens, _BNetToken(:not, string(c)))
            i = nextind(str, i)
        elseif c == '&'
            j = nextind(str, i)
            if j <= last_i && str[j] == '&'
                push!(tokens, _BNetToken(:and, "&&"))
                i = nextind(str, j)
            else
                push!(tokens, _BNetToken(:and, "&"))
                i = j
            end
        elseif c == '|'
            j = nextind(str, i)
            if j <= last_i && str[j] == '|'
                push!(tokens, _BNetToken(:or, "||"))
                i = nextind(str, j)
            else
                push!(tokens, _BNetToken(:or, "|"))
                i = j
            end
        elseif c == '^'
            push!(tokens, _BNetToken(:xor, "^"))
            i = nextind(str, i)
        elseif isletter(c) || isdigit(c) || c == '_'
            start_i = i
            while i <= last_i && (isletter(str[i]) || isdigit(str[i]) || str[i] == '_')
                i = nextind(str, i)
            end
            word = str[start_i:prevind(str, i)]
            up = uppercase(word)
            if word == "0" || up == "FALSE"
                push!(tokens, _BNetToken(:const, "0"))
            elseif word == "1" || up == "TRUE"
                push!(tokens, _BNetToken(:const, "1"))
            elseif up == "NOT"
                push!(tokens, _BNetToken(:not, word))
            elseif up == "AND"
                push!(tokens, _BNetToken(:and, word))
            elseif up == "OR"
                push!(tokens, _BNetToken(:or, word))
            elseif up == "XOR"
                push!(tokens, _BNetToken(:xor, word))
            elseif isdigit(first(word))
                throw(LogicalValidationError("invalid identifier '$word' in .bnet expression"))
            else
                push!(tokens, _BNetToken(:ident, word))
            end
        else
            throw(
                LogicalValidationError(
                    "unexpected character $(repr(c)) in .bnet expression '$s'"
                )
            )
        end
    end
    push!(tokens, _BNetToken(:eof, ""))
    return tokens
end

mutable struct _BNetParser
    tokens::Vector{_BNetToken}
    pos::Int
end

_peek(p::_BNetParser) = p.tokens[p.pos]
function _advance!(p::_BNetParser)
    tok = p.tokens[p.pos]
    p.pos += 1
    return tok
end

function _parse_or!(p::_BNetParser)::BooleanExpr
    lhs = _parse_xor!(p)
    args = BooleanExpr[lhs]
    while _peek(p).kind === :or
        _advance!(p)
        push!(args, _parse_xor!(p))
    end
    return length(args) == 1 ? args[1] : BoolOr(args)
end

function _parse_xor!(p::_BNetParser)::BooleanExpr
    lhs = _parse_and!(p)
    while _peek(p).kind === :xor
        _advance!(p)
        rhs = _parse_and!(p)
        lhs = BoolXor(lhs, rhs)
    end
    return lhs
end

function _parse_and!(p::_BNetParser)::BooleanExpr
    lhs = _parse_not!(p)
    args = BooleanExpr[lhs]
    while _peek(p).kind === :and
        _advance!(p)
        push!(args, _parse_not!(p))
    end
    return length(args) == 1 ? args[1] : BoolAnd(args)
end

function _parse_not!(p::_BNetParser)::BooleanExpr
    if _peek(p).kind === :not
        _advance!(p)
        return BoolNot(_parse_not!(p))
    end
    return _parse_atom!(p)
end

function _parse_atom!(p::_BNetParser)::BooleanExpr
    tok = _peek(p)
    if tok.kind === :ident
        _advance!(p)
        return BoolVar(Symbol(tok.text))
    elseif tok.kind === :const
        _advance!(p)
        return BoolConst(tok.text == "1")
    elseif tok.kind === :lparen
        _advance!(p)
        inner = _parse_or!(p)
        _peek(p).kind === :rparen ||
            throw(LogicalValidationError("missing closing ')' in .bnet expression"))
        _advance!(p)
        return inner
    end
    throw(
        LogicalValidationError(
            "unexpected token $(repr(tok.text)) ($(tok.kind)) in .bnet expression"
        )
    )
end

function _parse_bnet_expr(s::AbstractString)::BooleanExpr
    tokens = _tokenize_bnet_expr(s)
    parser = _BNetParser(tokens, 1)
    expr = _parse_or!(parser)
    _peek(parser).kind === :eof ||
        throw(
        LogicalValidationError(
            "unexpected trailing token $(repr(_peek(parser).text)) in .bnet expression '$s'"
        )
    )
    return expr
end

"""
    parse_bnet(str::AbstractString;
               state_meaning = :functional_level,
               boundary_mode = :open_immigration,
               name = "") -> BooleanNetwork

Parse a BoolNet `.bnet` text specification (`targets, factors` header optional; `#`
comments allowed; operators `!`/`~`/`NOT`, `&`/`&&`/`AND`, `|`/`||`/`OR`, `^`/`XOR`,
constants `0`/`1`/`true`/`false`) into a [`BooleanNetwork`](@ref) preserving every rule's
exact [`BooleanExpr`](@ref) AST.

Any symbol referenced in a factor expression that does not appear as a target is registered
as an exogenous input in `bn.inputs`.
"""
function parse_bnet(
        str::AbstractString;
        state_meaning::Symbol = :functional_level,
        boundary_mode::Symbol = :open_immigration,
        name::AbstractString = ""
    )::BooleanNetwork
    rules = BooleanRule[]
    seen_targets = Set{Symbol}()
    for (lineno, raw_line) in enumerate(eachline(IOBuffer(str)))
        # Strip `#` comments
        hash_pos = findfirst(==('#'), raw_line)
        clean = hash_pos === nothing ? raw_line : raw_line[1:prevind(raw_line, hash_pos)]
        line = strip(clean)
        isempty(line) && continue
        comma = findfirst(==(','), line)
        comma === nothing &&
            throw(LogicalValidationError("line $lineno in .bnet is missing ',': '$line'"))
        lhs = strip(line[1:prevind(line, comma)])
        rhs = strip(line[nextind(line, comma):end])
        if isempty(rules) && lowercase(lhs) == "targets" && lowercase(rhs) == "factors"
            continue
        end
        isempty(lhs) &&
            throw(LogicalValidationError("line $lineno in .bnet has empty target"))
        isempty(rhs) &&
            throw(LogicalValidationError("line $lineno in .bnet has empty expression"))
        target = Symbol(lhs)
        target in seen_targets &&
            throw(LogicalValidationError("duplicate target :$target in .bnet"))
        push!(seen_targets, target)
        expr = _parse_bnet_expr(rhs)
        push!(rules, BooleanRule(target, expr))
    end
    isempty(rules) &&
        throw(LogicalValidationError("no rules found in .bnet input"))
    return BooleanNetwork(
        rules; state_meaning = state_meaning, boundary_mode = boundary_mode, name = name
    )
end

"""
    write_bnet(bn::BooleanNetwork) -> String

Serialise `bn` into standard BoolNet `.bnet` syntax (`targets, factors` header followed by
one rule per line). Rules without a stored AST are serialised via canonical DNF
([`dnf_expr`](@ref)).
"""
function write_bnet(bn::BooleanNetwork)::String
    io = IOBuffer()
    println(io, "targets, factors")
    for r in bn.rules
        ex = r.expr === nothing ? dnf_expr(r.table, r.regulators) : r.expr
        println(io, r.target, ", ", expr_to_string(ex))
    end
    return String(take!(io))
end

# ==============================================================================
# 2. Pure-Julia MathML-Complete SBML-qual Parser & Writer
# ==============================================================================

struct _XMLNode
    tag::String
    attrs::Dict{String, String}
    children::Vector{_XMLNode}
    text::String
end

_local_tag(tag::AbstractString)::String =
    (idx = findlast(==(':'), tag); idx === nothing ? String(tag) : String(tag[(idx + 1):end]))

function _unescape_xml(s::AbstractString)::String
    r = replace(String(s), "&lt;" => "<", "&gt;" => ">", "&quot;" => "\"", "&apos;" => "'")
    return replace(r, "&amp;" => "&")
end

function _escape_xml(s::AbstractString)::String
    r = replace(String(s), "&" => "&amp;", "<" => "&lt;", ">" => "&gt;", "\"" => "&quot;")
    return replace(r, "'" => "&apos;")
end

function _skip_xml_ws(s::String, i::Int, n::Int)::Int
    while i <= n && isspace(s[i])
        i = nextind(s, i)
    end
    return i
end

function _parse_xml_attrs(s::String, i::Int, n::Int)::Tuple{Dict{String, String}, Int}
    attrs = Dict{String, String}()
    while true
        i = _skip_xml_ws(s, i, n)
        (i > n || s[i] == '>' || s[i] == '/') && break
        k_start = i
        while i <= n && !isspace(s[i]) && s[i] != '=' && s[i] != '>' && s[i] != '/'
            i = nextind(s, i)
        end
        key = s[k_start:prevind(s, i)]
        i = _skip_xml_ws(s, i, n)
        (i <= n && s[i] == '=') ||
            throw(LogicalValidationError("malformed XML attribute '$key'"))
        i = _skip_xml_ws(s, nextind(s, i), n)
        (i <= n && (s[i] == '"' || s[i] == '\'')) ||
            throw(LogicalValidationError("missing quote for XML attribute '$key'"))
        q = s[i]
        i = nextind(s, i)
        v_start = i
        while i <= n && s[i] != q
            i = nextind(s, i)
        end
        i <= n || throw(LogicalValidationError("unterminated XML attribute '$key'"))
        val = _unescape_xml(s[v_start:prevind(s, i)])
        attrs[key] = val
        attrs[_local_tag(key)] = val
        i = nextind(s, i)
    end
    return attrs, i
end

function _parse_xml_element(s::String, i::Int, n::Int)::Tuple{_XMLNode, Int}
    while true
        i = _skip_xml_ws(s, i, n)
        i <= n || throw(LogicalValidationError("unexpected end of XML document"))
        if startswith(SubString(s, i), "<!--")
            stop = findnext("-->", s, i + 4)
            stop === nothing && throw(LogicalValidationError("unterminated XML comment"))
            i = nextind(s, last(stop))
        elseif startswith(SubString(s, i), "<?")
            stop = findnext("?>", s, i + 2)
            stop === nothing &&
                throw(LogicalValidationError("unterminated XML processing instruction"))
            i = nextind(s, last(stop))
        else
            break
        end
    end
    s[i] == '<' || throw(LogicalValidationError("expected '<' in XML at byte $i"))
    i = nextind(s, i)
    t_start = i
    while i <= n && !isspace(s[i]) && s[i] != '>' && s[i] != '/'
        i = nextind(s, i)
    end
    tag = s[t_start:prevind(s, i)]
    isempty(tag) && throw(LogicalValidationError("empty XML tag name"))
    attrs, i = _parse_xml_attrs(s, i, n)
    if i <= n && s[i] == '/'
        j = nextind(s, i)
        (j <= n && s[j] == '>') ||
            throw(LogicalValidationError("expected '/>' closing self-closing tag <$tag>"))
        return _XMLNode(tag, attrs, _XMLNode[], ""), nextind(s, j)
    end
    (i <= n && s[i] == '>') ||
        throw(LogicalValidationError("expected '>' after opening tag <$tag>"))
    i = nextind(s, i)

    children = _XMLNode[]
    txt = IOBuffer()
    while i <= n
        if s[i] == '<'
            if startswith(SubString(s, i), "<!--")
                stop = findnext("-->", s, i + 4)
                stop === nothing && throw(LogicalValidationError("unterminated XML comment"))
                i = nextind(s, last(stop))
            elseif startswith(SubString(s, i), "</")
                i = nextind(s, nextind(s, i))
                c_start = i
                while i <= n && !isspace(s[i]) && s[i] != '>'
                    i = nextind(s, i)
                end
                close_tag = s[c_start:prevind(s, i)]
                close_tag == tag ||
                    throw(
                    LogicalValidationError(
                        "mismatched XML closing tag </$close_tag> for <$tag>"
                    )
                )
                i = _skip_xml_ws(s, i, n)
                (i <= n && s[i] == '>') ||
                    throw(LogicalValidationError("missing '>' in closing tag </$close_tag>"))
                return _XMLNode(tag, attrs, children, strip(_unescape_xml(String(take!(txt))))),
                    nextind(s, i)
            else
                child, i = _parse_xml_element(s, i, n)
                push!(children, child)
            end
        else
            print(txt, s[i])
            i = nextind(s, i)
        end
    end
    throw(LogicalValidationError("unclosed XML tag <$tag>"))
end

function _find_children(node::_XMLNode, local_name::AbstractString)::Vector{_XMLNode}
    return _XMLNode[c for c in node.children if _local_tag(c.tag) == local_name]
end

function _find_first_descendant(
        node::_XMLNode,
        local_name::AbstractString
    )::Union{Nothing, _XMLNode}
    _local_tag(node.tag) == local_name && return node
    for c in node.children
        found = _find_first_descendant(c, local_name)
        found !== nothing && return found
    end
    return nothing
end

function _mathml_to_expr(node::_XMLNode)::BooleanExpr
    lt = _local_tag(node.tag)
    if lt == "math"
        isempty(node.children) &&
            throw(LogicalValidationError("empty <math> element in SBML-qual"))
        return _mathml_to_expr(node.children[1])
    elseif lt == "true"
        return BoolConst(true)
    elseif lt == "false"
        return BoolConst(false)
    elseif lt == "ci"
        return BoolVar(Symbol(strip(node.text)))
    elseif lt == "cn"
        val = parse(Float64, strip(node.text))
        return BoolConst(val != 0.0)
    elseif lt == "apply"
        isempty(node.children) &&
            throw(LogicalValidationError("empty <apply> element in SBML-qual MathML"))
        op = _local_tag(node.children[1].tag)
        operands = node.children[2:end]
        if op == "and"
            args = BooleanExpr[_mathml_to_expr(c) for c in operands]
            return length(args) == 1 ? args[1] : BoolAnd(args)
        elseif op == "or"
            args = BooleanExpr[_mathml_to_expr(c) for c in operands]
            return length(args) == 1 ? args[1] : BoolOr(args)
        elseif op == "not"
            length(operands) == 1 ||
                throw(LogicalValidationError("MathML <not/> requires 1 operand"))
            return BoolNot(_mathml_to_expr(operands[1]))
        elseif op == "xor"
            length(operands) >= 2 ||
                throw(LogicalValidationError("MathML <xor/> requires at least 2 operands"))
            acc = BoolXor(_mathml_to_expr(operands[1]), _mathml_to_expr(operands[2]))
            for k in 3:length(operands)
                acc = BoolXor(acc, _mathml_to_expr(operands[k]))
            end
            return acc
        elseif op in ("eq", "neq", "geq", "gt", "leq", "lt")
            length(operands) == 2 ||
                throw(LogicalValidationError("MathML <$op/> requires 2 operands"))
            return _mathml_comparison_to_expr(op, operands[1], operands[2])
        else
            throw(LogicalValidationError("unsupported MathML operator <$op/> in SBML-qual"))
        end
    end
    throw(LogicalValidationError("unsupported MathML element <$(node.tag)> in SBML-qual"))
end

function _mathml_comparison_to_expr(
        op::String,
        lhs::_XMLNode,
        rhs::_XMLNode
    )::BooleanExpr
    lt_l = _local_tag(lhs.tag)
    lt_r = _local_tag(rhs.tag)
    # Normalise `var op const` or `const op var` for Boolean {0, 1} variables.
    if lt_l == "ci" && lt_r == "cn"
        v = BoolVar(Symbol(strip(lhs.text)))
        c = parse(Float64, strip(rhs.text))
        return _bool_cmp_var_const(op, v, c)
    elseif lt_l == "cn" && lt_r == "ci"
        c = parse(Float64, strip(lhs.text))
        v = BoolVar(Symbol(strip(rhs.text)))
        flipped = op == "geq" ? "leq" :
            op == "gt" ? "lt" :
            op == "leq" ? "geq" :
            op == "lt" ? "gt" : op
        return _bool_cmp_var_const(flipped, v, c)
    elseif lt_l == "ci" && lt_r == "ci"
        va = BoolVar(Symbol(strip(lhs.text)))
        vb = BoolVar(Symbol(strip(rhs.text)))
        if op == "eq"
            return !BoolXor(va, vb)
        elseif op == "neq"
            return BoolXor(va, vb)
        end
    end
    throw(
        LogicalValidationError(
            "unsupported MathML comparison <$op/> between <$lt_l> and <$lt_r>"
        )
    )
end

function _bool_cmp_var_const(op::String, v::BoolVar, c::Float64)::BooleanExpr
    t0 = _eval_cmp(op, 0.0, c)
    t1 = _eval_cmp(op, 1.0, c)
    if t0 && t1
        return BoolConst(true)
    elseif !t0 && !t1
        return BoolConst(false)
    elseif !t0 && t1
        return v
    else
        return BoolNot(v)
    end
end

function _eval_cmp(op::String, a::Float64, b::Float64)::Bool
    op == "eq" && return a == b
    op == "neq" && return a != b
    op == "geq" && return a >= b
    op == "gt" && return a > b
    op == "leq" && return a <= b
    op == "lt" && return a < b
    return false
end

"""
    parse_sbml_qual(xml_str::AbstractString;
                    state_meaning = :functional_level,
                    boundary_mode = :open_immigration,
                    name = "") -> BooleanNetwork

Parse an SBML Level 3 `qual` (SBML-qual) XML document in pure Julia, decoding the full
MathML logical `<apply>` trees inside every `qual:functionTerm` rather than collapsing the
model to interaction edge signs.

Qualitative species with no outgoing transition (`constant="true"` or absent from
`qual:listOfOutputs`) are registered as exogenous inputs in `bn.inputs`.
"""
function parse_sbml_qual(
        xml_str::AbstractString;
        state_meaning::Symbol = :functional_level,
        boundary_mode::Symbol = :open_immigration,
        name::AbstractString = ""
    )::BooleanNetwork
    s = String(xml_str)
    root, _ = _parse_xml_element(s, firstindex(s), lastindex(s))
    model_node = _find_first_descendant(root, "model")
    model_node === nothing &&
        throw(LogicalValidationError("SBML-qual document is missing <model> element"))
    model_name = isempty(name) ? get(model_node.attrs, "id", get(model_node.attrs, "name", "")) :
        String(name)

    species_list = _find_first_descendant(model_node, "listOfQualitativeSpecies")
    species_list === nothing &&
        throw(LogicalValidationError("SBML-qual document is missing listOfQualitativeSpecies"))
    species_order = Symbol[]
    species_const = Dict{Symbol, Bool}()
    for sp in _find_children(species_list, "qualitativeSpecies")
        id_str = get(sp.attrs, "id", "")
        isempty(id_str) &&
            throw(LogicalValidationError("qualitativeSpecies missing required `id` attribute"))
        sym = Symbol(id_str)
        push!(species_order, sym)
        species_const[sym] = lowercase(get(sp.attrs, "constant", "false")) == "true"
        max_lvl = parse(Int, get(sp.attrs, "maxLevel", "1"))
        max_lvl <= 1 ||
            throw(
            LogicalValidationError(
                "qualitativeSpecies :$sym has maxLevel=$max_lvl > 1; parse_sbml_qual " *
                    "expects Boolean (maxLevel=1) models"
            )
        )
    end

    trans_list = _find_first_descendant(model_node, "listOfTransitions")
    trans_list === nothing &&
        throw(LogicalValidationError("SBML-qual document is missing listOfTransitions"))
    rule_map = Dict{Symbol, BooleanRule}()
    for tr in _find_children(trans_list, "transition")
        out_list = _find_first_descendant(tr, "listOfOutputs")
        out_list === nothing &&
            throw(LogicalValidationError("SBML-qual transition missing listOfOutputs"))
        outs = _find_children(out_list, "output")
        length(outs) == 1 ||
            throw(
            LogicalValidationError(
                "SBML-qual transition must specify exactly one output (got $(length(outs)))"
            )
        )
        target = Symbol(outs[1].attrs["qualitativeSpecies"])

        fn_list = _find_first_descendant(tr, "listOfFunctionTerms")
        fn_list === nothing &&
            throw(LogicalValidationError("SBML-qual transition for :$target missing listOfFunctionTerms"))
        def_node = _find_first_descendant(fn_list, "defaultTerm")
        def_level = def_node === nothing ? 0 :
            parse(Int, get(def_node.attrs, "resultLevel", "0"))

        pos_terms = BooleanExpr[]
        neg_terms = BooleanExpr[]
        for ft in _find_children(fn_list, "functionTerm")
            res_lvl = parse(Int, get(ft.attrs, "resultLevel", "1"))
            math_node = _find_first_descendant(ft, "math")
            math_node === nothing &&
                throw(
                LogicalValidationError(
                    "functionTerm for :$target is missing <math> element"
                )
            )
            ex = _mathml_to_expr(math_node)
            if res_lvl >= 1
                push!(pos_terms, ex)
            else
                push!(neg_terms, ex)
            end
        end

        expr = if def_level == 0
            if isempty(pos_terms)
                BoolConst(false)
            elseif length(pos_terms) == 1
                pos_terms[1]
            else
                BoolOr(pos_terms)
            end
        else
            if isempty(neg_terms)
                BoolConst(true)
            elseif length(neg_terms) == 1
                BoolNot(neg_terms[1])
            else
                BoolNot(BoolOr(neg_terms))
            end
        end
        rule_map[target] = BooleanRule(target, expr)
    end

    variables = Symbol[]
    inputs = Symbol[]
    rules = BooleanRule[]
    for sp in species_order
        if haskey(rule_map, sp) && !species_const[sp]
            push!(variables, sp)
            push!(rules, rule_map[sp])
        else
            push!(inputs, sp)
        end
    end
    for (target, rule) in rule_map
        if !(target in variables)
            push!(variables, target)
            push!(rules, rule)
        end
    end
    return BooleanNetwork(
        variables, inputs, rules;
        state_meaning = state_meaning,
        boundary_mode = boundary_mode,
        name = model_name
    )
end

function _write_mathml(io::IO, e::BoolVar, indent::Int)
    pad = " "^indent
    println(io, pad, "<apply>")
    println(io, pad, "  <eq/>")
    println(io, pad, "  <ci>", _escape_xml(string(e.name)), "</ci>")
    println(io, pad, "  <cn type=\"integer\">1</cn>")
    return println(io, pad, "</apply>")
end

function _write_mathml(io::IO, e::BoolConst, indent::Int)
    pad = " "^indent
    return println(io, pad, e.value ? "<true/>" : "<false/>")
end

function _write_mathml(io::IO, e::BoolNot, indent::Int)
    pad = " "^indent
    println(io, pad, "<apply>")
    println(io, pad, "  <not/>")
    _write_mathml(io, e.arg, indent + 2)
    return println(io, pad, "</apply>")
end

function _write_mathml(io::IO, e::BoolAnd, indent::Int)
    pad = " "^indent
    println(io, pad, "<apply>")
    println(io, pad, "  <and/>")
    for a in e.args
        _write_mathml(io, a, indent + 2)
    end
    return println(io, pad, "</apply>")
end

function _write_mathml(io::IO, e::BoolOr, indent::Int)
    pad = " "^indent
    println(io, pad, "<apply>")
    println(io, pad, "  <or/>")
    for a in e.args
        _write_mathml(io, a, indent + 2)
    end
    return println(io, pad, "</apply>")
end

function _write_mathml(io::IO, e::BoolXor, indent::Int)
    pad = " "^indent
    println(io, pad, "<apply>")
    println(io, pad, "  <xor/>")
    _write_mathml(io, e.lhs, indent + 2)
    _write_mathml(io, e.rhs, indent + 2)
    return println(io, pad, "</apply>")
end

"""
    write_sbml_qual(bn::BooleanNetwork) -> String

Export `bn` as an SBML Level 3 Version 1 `qual` XML document encoding every local Boolean
update rule as a complete MathML logical `<apply>` tree.
"""
function write_sbml_qual(bn::BooleanNetwork)::String
    io = IOBuffer()
    mid = isempty(bn.name) ? "logical_ecological_network" :
        replace(bn.name, r"[^A-Za-z0-9_]" => "_")
    println(io, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")
    println(
        io,
        "<sbml xmlns=\"http://www.sbml.org/sbml/level3/version1/core\" " *
            "xmlns:qual=\"http://www.sbml.org/sbml/level3/version1/qual/version1\" " *
            "level=\"3\" version=\"1\" qual:required=\"true\">"
    )
    println(io, "  <model id=\"", _escape_xml(mid), "\">")
    println(io, "    <listOfCompartments>")
    println(io, "      <compartment id=\"ecosystem\" constant=\"true\"/>")
    println(io, "    </listOfCompartments>")
    println(io, "    <qual:listOfQualitativeSpecies>")
    for v in bn.variables
        println(
            io,
            "      <qual:qualitativeSpecies qual:id=\"", _escape_xml(string(v)),
            "\" qual:compartment=\"ecosystem\" qual:constant=\"false\" qual:maxLevel=\"1\"/>"
        )
    end
    for u in bn.inputs
        println(
            io,
            "      <qual:qualitativeSpecies qual:id=\"", _escape_xml(string(u)),
            "\" qual:compartment=\"ecosystem\" qual:constant=\"true\" qual:maxLevel=\"1\"/>"
        )
    end
    println(io, "    </qual:listOfQualitativeSpecies>")
    println(io, "    <qual:listOfTransitions>")
    for r in bn.rules
        tid = "tr_" * string(r.target)
        println(io, "      <qual:transition qual:id=\"", _escape_xml(tid), "\">")
        println(io, "        <qual:listOfInputs>")
        for (k, reg) in enumerate(r.regulators)
            u_sign = is_unate(r, reg)
            s_attr = u_sign === :positive ? "positive" :
                u_sign === :negative ? "negative" :
                u_sign === :indeterminate ? "dual" : "unknown"
            println(
                io,
                "          <qual:input qual:id=\"in_", _escape_xml(string(r.target)), "_", k,
                "\" qual:qualitativeSpecies=\"", _escape_xml(string(reg)),
                "\" qual:transitionEffect=\"none\" qual:sign=\"", s_attr,
                "\" qual:thresholdLevel=\"1\"/>"
            )
        end
        println(io, "        </qual:listOfInputs>")
        println(io, "        <qual:listOfOutputs>")
        println(
            io,
            "          <qual:output qual:id=\"out_", _escape_xml(string(r.target)),
            "\" qual:qualitativeSpecies=\"", _escape_xml(string(r.target)),
            "\" qual:transitionEffect=\"assignmentLevel\"/>"
        )
        println(io, "        </qual:listOfOutputs>")
        println(io, "        <qual:listOfFunctionTerms>")
        println(io, "          <qual:defaultTerm qual:resultLevel=\"0\"/>")
        println(io, "          <qual:functionTerm qual:resultLevel=\"1\">")
        println(io, "            <math xmlns=\"http://www.w3.org/1998/Math/MathML\">")
        ex = r.expr === nothing ? dnf_expr(r.table, r.regulators) : r.expr
        _write_mathml(io, ex, 14)
        println(io, "            </math>")
        println(io, "          </qual:functionTerm>")
        println(io, "        </qual:listOfFunctionTerms>")
        println(io, "      </qual:transition>")
    end
    println(io, "    </qual:listOfTransitions>")
    println(io, "  </model>")
    println(io, "</sbml>")
    return String(take!(io))
end

# ==============================================================================
# 3. Tables.jl Interface for Truth Tables
# ==============================================================================

const _TT_COLS = (:target, :row_index, :assignment, :output)
const _TT_TYPES = (Symbol, Int, String, Bool)

"""
    TruthTableView

`Tables.jl`-compatible tabular view of all local truth-table rows of a
[`BooleanNetwork`](@ref), returned by [`truth_table_rows`](@ref). Columns are
`(:target, :row_index, :assignment, :output)`.
"""
struct TruthTableView
    targets::Vector{Symbol}
    row_indices::Vector{Int}
    assignments::Vector{String}
    outputs::Vector{Bool}
end

Base.length(v::TruthTableView) = length(v.targets)

Tables.istable(::Type{TruthTableView}) = true
Tables.rowaccess(::Type{TruthTableView}) = true
Tables.columnaccess(::Type{TruthTableView}) = true
Tables.schema(::TruthTableView) = Tables.Schema(_TT_COLS, _TT_TYPES)

function Tables.columns(v::TruthTableView)
    return NamedTuple{_TT_COLS}((v.targets, v.row_indices, v.assignments, v.outputs))
end

function Tables.rows(v::TruthTableView)
    n = length(v)
    out = Vector{NamedTuple{_TT_COLS, Tuple{_TT_TYPES...}}}(undef, n)
    @inbounds for i in 1:n
        out[i] = NamedTuple{_TT_COLS}(
            (v.targets[i], v.row_indices[i], v.assignments[i], v.outputs[i])
        )
    end
    return out
end

"""
    truth_table_rows(bn::BooleanNetwork) -> TruthTableView

Return a `Tables.jl`-compatible [`TruthTableView`](@ref) listing every local truth-table
row across all rules of `bn` with columns `(:target, :row_index, :assignment, :output)`.
"""
function truth_table_rows(bn::BooleanNetwork)::TruthTableView
    targets = Symbol[]
    row_indices = Int[]
    assignments = String[]
    outputs = Bool[]
    for r in bn.rules
        d = length(r.regulators)
        nrows = length(r.table)
        for mask in 0:(nrows - 1)
            push!(targets, r.target)
            push!(row_indices, mask + 1)
            if d == 0
                push!(assignments, "(constant)")
            else
                parts = String[
                    string(r.regulators[k], "=", ((mask >> (k - 1)) & 1))
                        for k in 1:d
                ]
                push!(assignments, join(parts, ", "))
            end
            push!(outputs, r.table[mask + 1])
        end
    end
    return TruthTableView(targets, row_indices, assignments, outputs)
end
