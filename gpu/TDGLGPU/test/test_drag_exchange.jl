# Standalone: test_drag_exchange.jl [cuda]. The full validation also passes a step count.
using TDGL, TDGLGPU, KernelAbstractions, LinearAlgebra, Test
BLAS.set_num_threads(1)

if "cuda" in ARGS
    @eval using CUDA
    CUDA.functional() || error("CUDA device required for this test")
end

@testset "Drag and QP conversion on the selected backend" begin
    backend = "cuda" in ARGS ? CUDABackend() : CPU()
    for n in (2,3)
        bands = ntuple(b -> Band(g=1+.2b),n)
        grid = Grid(7,6,5;dx=.5,dy=.4,dz=.6)
        md = Model(bands,zeros(n,n);κ=2.)
        masks = box_masks(grid)
        rates = n == 2 ? .1 : [b==c ? 0. : .1 for b in 1:n,c in 1:n]
        drag = [b==c ? 0. : .02*(-1)^(b+c) for b in 1:n,c in 1:n]
        make_stepper() = Stepper(md,grid,masks;qp_exchange=rates,drag,implicit=false,rkl=false,
                                 substeps=ntuple(_->1,n),threads=false)
        ref = initial_state(md,grid,masks,0.)
        nodes=CartesianIndices((grid.x1+1:grid.x2,grid.y1+1:grid.y2,grid.z1+1:grid.z2))
        for b in 1:n
            for p in nodes
                ref.G[b][p] = (.85+.03*cos(.6p[2]))*cis(.2b+.11*sin(.5b*p[1]-.3p[2]+.4p[3]))
            end
            TDGL.ghosts!(ref.G[b],ref.Vx,ref.Vy,ref.Vz,grid)
        end
        candidate = deepcopy(ref)
        cpu_stepper,device_stepper = make_stepper(),make_stepper()
        for _ in 1:3
            step!(ref,cpu_stepper;H=.03,HJ=0.)
        end
        try
            TDGLGPU.enable!(backend;fallback=:error)
            TDGL._cycle_steps!(candidate,device_stepper,3;H=.03,HJ=0.)
            stats = TDGLGPU.execution_stats()
            @test stats.backend_steps == 3 && stats.cpu_fallback_steps == 0
            @test ("cuda" in ARGS) == (stats.backend != "KA-CPU")
            err = maximum(maximum(abs,x-y) for (x,y) in zip(
                (candidate.G...,candidate.θx,candidate.θy,candidate.θz),
                (ref.G...,ref.θx,ref.θy,ref.θz)))
            @test err < 1e-10
            println("N=",n," backend=",stats.backend," max_state_error=",err,
                    " backend_steps=",stats.backend_steps," fallback=",stats.cpu_fallback_steps)
        finally
            TDGLGPU.disable!()
        end
    end
end

@testset "Coupled Euler step on the selected backend" begin
    backend = "cuda" in ARGS ? CUDABackend() : CPU()
    g = Grid(10,8,8; dx=.5)
    md = Model((Band(),Band()),zeros(2,2); κ=.1)
    mk = box_masks(g)
    st = Stepper(md,g,mk; drag=.8,dt_scale=1.,substeps=(1,1),implicit=false,threads=false)
    s = initial_state(md,g,mk,0.)
    for G in s.G, i in CartesianIndices(G)
        G[i] = 1 + im*1e-7*(-1)^sum(Tuple(i))
    end
    at = CartesianIndex(g.x1+4,g.y1+4,g.z1+4)
    initial = imag(s.G[1][at])
    try
        TDGLGPU.enable!(backend; fallback=:error)
        TDGL._cycle_steps!(s,st,1; H=0.,HJ=0.)
        gain = imag(s.G[1][at])/initial
        @test gain ≈ 1 - st.dt * 1.8 * 12/g.dx^2
        @test abs(gain) < 1
        stats = TDGLGPU.execution_stats()
        @test stats.backend_steps == 1 && stats.cpu_fallback_steps == 0
    finally
        TDGLGPU.disable!()
    end
end
