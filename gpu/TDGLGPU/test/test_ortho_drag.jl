using Test, TDGL, TDGLGPU, KernelAbstractions, LinearAlgebra
BLAS.set_num_threads(1)
if "cuda" in ARGS
    @eval using CUDA
    CUDA.functional() || error("A functional CUDA device is required")
end

@testset "Odd-grid field, exchange and rotating drag" begin
    backend = "cuda" in ARGS ? CUDABackend() : CPU()
    for (dims,bc,f32) in (((7,5,3),:open,false),((63,31,15),:bar,true))
        grid = Grid(dims...;dx=.5,dy=.4,dz=.125)
        md = two_band(xi_ratio=2., κ=2.,gamma_kwt=4.)
        mk = box_masks(grid)
        build() = Stepper(md,grid,mk;σvac=.23,pcg_fast=f32,pcg_f32=f32,pcg_tol=1e-10,
                           selffield_bc=bc,open_every=.001,drag=.15,qp_exchange=.1,rotframe=true,threads=false)
        cpu = initial_state(md,grid,mk,.03)
        for b in 1:2, I in CartesianIndices(cpu.G[b])
            cpu.G[b][I] *= cis(.03sin(.4I[1]+b*.1I[2])+.01cos(.3I[3]))
        end
        for b in 1:2
            TDGL.ghosts!(cpu.G[b],cpu.Vx,cpu.Vy,cpu.Vz,grid)
        end
        dev = deepcopy(cpu); s = build(); t = build()
        HJ = selffield(s,.3)
        for _ in 1:5
            step!(cpu,s;H=.03,HJ)
        end
        try
            TDGLGPU.enable!(backend;fallback=:error)
            TDGL._cycle_steps!(dev,t,5;H=.03,HJ)
            stats = TDGLGPU.execution_stats()
            @test stats.backend_steps == 5 && stats.cpu_fallback_steps == 0
            err = maximum(maximum(abs,a-b) for (a,b) in zip((dev.G...,dev.θx,dev.θy,dev.θz,dev.hz),
                                                              (cpu.G...,cpu.θx,cpu.θy,cpu.θz,cpu.hz)))
            @test isfinite(err) && err < 2e-8
            @test maximum(abs,s.qpx.δ) > 1e-7
            println("grid=",dims," field=",bc," steps=",stats.backend_steps," error=",err)
        finally
            TDGLGPU.disable!()
        end
    end
end

@testset "Fused reductions and middle-axis batched transforms" begin
    backend = "cuda" in ARGS ? CUDABackend() : CPU()
    gs = (;backend)
    # More than 256 workgroups before capping, with an incomplete last group.
    n = 143327
    x = [sin(.3i) for i in 1:n]; y = [cos(.7i) for i in 1:n]; w = [1+mod(i,5) for i in 1:n]
    device(a) = TDGLGPU._dev(backend, a)
    a,b,c = device(x),device(y),device(Float64.(w)); buf = TDGLGPU.GReduce(backend)
    runs = [TDGLGPU._wdot_red!(buf,gs,a,b,c) for _ in 1:3]
    @test all(==(first(runs)),runs)
    @test first(runs) ≈ sum(x.*y.*w) atol=3e-11
    if "cuda" in ARGS
        @test Base.get_extension(TDGLGPU,:TDGLGPUCUDAExt) !== nothing
    end
    for k in (39,41), trans in (false,true)
        X = reshape(Float32.(sin.(1:7*k*3)),7,k,3)
        M = reshape(Float32.(cos.(1:k*11)),k,11)
        P = trans ? device(permutedims(M))' : device(M)
        dst = device(zeros(Float32,7,11,3))
        TDGLGPU._dim2!(dst, device(X),P,gs)
        KA = KernelAbstractions
        KA.synchronize(backend)
        @test Array(dst) ≈ cat((X[:,:,j]*M for j in 1:3)...;dims=3) rtol=2e-5
    end
end
