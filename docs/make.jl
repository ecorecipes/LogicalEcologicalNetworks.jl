using Documenter
using LogicalEcologicalNetworks

DocMeta.setdocmeta!(
    LogicalEcologicalNetworks,
    :DocTestSetup,
    :(using LogicalEcologicalNetworks);
    recursive = true
)

function tutorial_pages()
    dir = joinpath(@__DIR__, "src", "tutorials")
    isdir(dir) || return Pair{String, String}[]
    files = sort(filter(f -> endswith(f, ".md"), readdir(dir)))
    return map(files) do f
        title = f
        for line in eachline(joinpath(dir, f))
            m = match(r"^#\s+(.*)", line)
            if m !== nothing
                title = String(strip(m.captures[1]))
                break
            end
        end
        return title => "tutorials/" * f
    end
end

pages = Any[
    "Home" => "index.md",
    "User Guide" => "guide.md",
]
tutorials = tutorial_pages()
isempty(tutorials) || push!(pages, "Tutorials" => tutorials)
push!(pages, "API Reference" => "api.md")

has_commit = success(
    pipeline(
        `git -C $(@__DIR__) rev-parse HEAD`; stderr = devnull, stdout = devnull
    )
)
remote_kw = has_commit ?
    (; repo = Remotes.GitHub("ecorecipes", "LogicalEcologicalNetworks.jl")) :
    (; remotes = nothing)

makedocs(;
    remote_kw...,
    modules = [LogicalEcologicalNetworks],
    checkdocs = :exports,
    warnonly = false,
    sitename = "LogicalEcologicalNetworks.jl",
    authors = "Simon Frost",
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://ecorecipes.github.io/LogicalEcologicalNetworks.jl",
        repolink = "https://github.com/ecorecipes/LogicalEcologicalNetworks.jl",
        edit_link = "main",
        size_threshold_warn = 250_000,
        size_threshold = 400_000,
    ),
    pages = pages,
)

"--no-deploy" in ARGS || deploydocs(;
    repo = "github.com/ecorecipes/LogicalEcologicalNetworks.jl.git",
    devbranch = "main",
)
