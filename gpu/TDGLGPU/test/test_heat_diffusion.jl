using TDGL, TDGLGPU, KernelAbstractions, Test
include(joinpath(pkgdir(TDGL),"test","thermal_diffusion_fixture.jl"))
if "cuda" in ARGS
    using CUDA
    @assert CUDA.functional()
    backend=CUDA.CUDABackend()
else
    backend=KernelAbstractions.CPU()
end
@testset "Isolated diffusion on $backend" begin
    diffusion_pair_checks() do s,st,n
        TDGLGPU.enable!(backend;fallback=:error)
        try
            TDGL._cycle_steps!(s,st,n;H=0.,HJ=0.)
            stats=TDGLGPU.execution_stats()
            @test stats.backend_steps==n && stats.cpu_fallback_steps==0
        finally
            TDGLGPU.disable!()
        end
    end
end
