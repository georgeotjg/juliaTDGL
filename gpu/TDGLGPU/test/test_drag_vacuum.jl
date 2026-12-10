using TDGL, TDGLGPU, KernelAbstractions, Test, LinearAlgebra
BLAS.set_num_threads(1)
if "cuda" in ARGS
    @eval using CUDA
    CUDA.functional() || error("CUDA required")
end
@testset "Cut-edge drag parity" begin
    backend = "cuda" in ARGS ? CUDABackend() : CPU()
    for (kwt,mode,qp) in ((0.,false,0.),(4.,:rkc,.2),(4.,false,.2))
        gr=Grid(9,8,6;dx=.5,dy=.3,dz=.125,buf=2)
        b=box_masks(gr);v=falses(size(b.f))
        v[gr.x1+3:gr.x1+5,gr.y1:gr.y1+3,gr.z1:gr.z2+1].=true
        mk=TDGL.sculpt!(Masks(b.f,b.τx,b.τy,b.τz,b.τψ,v),gr)
        md=Model((Band(γkwt=kwt),Band(g=1.3,γkwt=kwt)),zeros(2,2);κ=2.)
        make()=Stepper(md,gr,mk;drag=.4,σvac=.1,qp_exchange=qp,rotframe=true,rkl=mode,threads=false,pcg_f32=false)
        st=make();dst=make();a=initial_state(md,gr,mk,.02)
        for b in 1:2,I in CartesianIndices(a.G[b])
            a.G[b][I]*=cis(.03b*sin(.21I[1]+.13I[2]))
        end
        b=deepcopy(a)
        for _ in 1:6;step!(a,st;H=.02,HJ=selffield(st,.2));end
        try
            TDGLGPU.enable!(backend;fallback=:error)
            TDGL._cycle_steps!(b,dst,6;H=.02,HJ=selffield(dst,.2))
            stats=TDGLGPU.execution_stats()
            err=maximum(maximum(abs,x-y) for (x,y) in zip((a.G...,a.θx,a.θy,a.θz),(b.G...,b.θx,b.θy,b.θz)))
            @test err<2e-9
            @test stats.backend_steps==6 && stats.cpu_fallback_steps==0
            @test all(all(iszero,G[v]) for G in b.G)
            println("vacuum drag: kwt=",kwt," mode=",mode," qp=",qp," error=",err," backend=",stats.backend)
        finally
            TDGLGPU.disable!()
        end
    end
end
