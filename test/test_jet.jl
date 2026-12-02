using JET
using EffectivePopulationSize
using Test

@testset "JET static analysis" begin
    JET.test_package(EffectivePopulationSize; target_modules = (EffectivePopulationSize,), toplevel_logger = nothing)
end
