using TDGL, TDGLGPU, KernelAbstractions, Test, LinearAlgebra
BLAS.set_num_threads(1)
if "cuda" in ARGS
    @eval using CUDA
    CUDA.functional() || error("CUDA required")
end
backend = "cuda" in ARGS ? CUDABackend() : CPU()
@testset "Open boundary convolution and serializable ramp" begin
    sizes = "large" in ARGS ? ((9,7,5),(63,31,15),(120,60,30)) : ((9,7,5),)
    for dims in sizes, h in ((.5,.5,.5),(.5,.3,.125))
        gr=Grid(dims...;dx=h[1],dy=h[2],dz=h[3],buf=2)
        md=two_band(xi_ratio=2.,κ=2.);mk=box_masks(gr)
        s=initial_state(md,gr,mk,.03)
        # A nonuniform source exercises every axis and every outer edge.
        for (c,f) in enumerate((s.hx,s.hy,s.hz)), I in CartesianIndices(f)
            f[I]=.03sin(.17I[1]+.29I[2]-.11I[3]+c)
        end
        ob=TDGL.OpenBC(gr,md.κ,TDGL.bar_field(gr);every=3)
        o=TDGLGPU._make_open(backend,ob)
        g=TDGLGPU.device_state(backend,s)
        gs=(st=(grid=gr,model=md),backend=backend,open=o)
        if "cuda" in ARGS
            @test nameof(typeof(o))==:CUDAOpen
        end
        worst=0.
        for n in 1:8
            for f in (s.hx,s.hy,s.hz);f .*= 1+.1cos(n);end
            for f in (:hx,:hy,:hz);copyto!(getfield(g,f),getfield(s,f));end
            before=map(copy,(ob.old...,ob.new...))
            count_before=ob.count
            TDGL.open_update!(ob,s,gr,md.κ^2,.013)
            want_count=ob.count
            want=map(copy,(ob.old...,ob.new...))
            # Same serializable clock; independent device ramp and FFT buffers.
            for (a,b) in zip((ob.old...,ob.new...),before);copyto!(a,b);end
            ob.count=count_before
            TDGLGPU._open_update!(g,gs,.013)
            TDGLGPU._open_down!(gs)
            KernelAbstractions.synchronize(backend)
            err=maximum(maximum(abs,a-b) for (a,b) in zip(want,(ob.old...,ob.new...)))
            worst=max(worst,err)
            @test err<2e-11
            @test ob.count==want_count
        end
        # Host checkpoint -> a fresh device ramp must preserve both time levels.
        fresh=TDGLGPU._make_open(backend,ob)
        @test all(Array(a)==b for (a,b) in zip(fresh.old,ob.old))
        @test all(Array(a)==b for (a,b) in zip(fresh.new,ob.new))
        println("open parity dims=",dims," h=",h," error=",worst," implementation=",typeof(o))
        flush(stdout)
        g=nothing;o=nothing;fresh=nothing;gs=nothing;ob=nothing;GC.gc()
        "cuda" in ARGS && CUDA.reclaim()
    end
end
