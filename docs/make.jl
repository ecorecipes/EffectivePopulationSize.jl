using Documenter
using EcologicalInterfaces
using EffectivePopulationSize

DocMeta.setdocmeta!(EffectivePopulationSize, :DocTestSetup,
                    :(using EffectivePopulationSize); recursive=true)

has_commit = success(pipeline(`git -C $(@__DIR__) rev-parse HEAD`; stderr=devnull,
                              stdout=devnull))
ei_dir = pkgdir(EcologicalInterfaces)
remote_kw = if has_commit
    ei_remotes = ei_dir === nothing ? Dict{String,Any}() :
                 Dict{String,Any}(ei_dir => (Remotes.GitHub("ecorecipes",
                                                            "EcologicalInterfaces.jl"),
                                             "main"))
    (; repo=Remotes.GitHub("ecorecipes", "EffectivePopulationSize.jl"),
     remotes=ei_remotes)
else
    (; remotes=nothing)
end

makedocs(; remote_kw..., modules=[EffectivePopulationSize, EcologicalInterfaces],
         checkdocs=:exports, checkdocs_ignored_modules=[EcologicalInterfaces],
         warnonly=false, sitename="EffectivePopulationSize.jl", authors="Simon Frost",
         format=Documenter.HTML(; prettyurls=get(ENV, "CI", "false") == "true",
                                canonical="https://ecorecipes.github.io/EffectivePopulationSize.jl",
                                repolink="https://github.com/ecorecipes/EffectivePopulationSize.jl",
                                edit_link="main", size_threshold_warn=250 * 1024,
                                size_threshold=500 * 1024),
         pages=["Home" => "index.md", "User Guide" => "guide.md",
                "API Reference" => "api.md"])

"--no-deploy" in ARGS ||
    deploydocs(; repo="github.com/ecorecipes/EffectivePopulationSize.jl.git",
               devbranch="main")
