using TDGL, TDGLGPU, KernelAbstractions, Test
include(joinpath(pkgdir(TDGL),"test","regional_joule_fixture.jl"))
if "cuda" in ARGS
    using CUDA
    @assert CUDA.functional()
    backend = CUDA.CUDABackend()
else
    backend = KernelAbstractions.CPU()
end
@testset "Regional Joule power on $backend" begin
    regional_joule_checks() do s,st
        gs = GPUStepper(st,backend); g = device_state(backend,s)
        @test KernelAbstractions.get_backend(gs.θ) == backend
        TDGLGPU._heat_step!(g,gs)
        KernelAbstractions.synchronize(backend)
        Array(gs.θ)
    end
end
