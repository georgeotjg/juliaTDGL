using TDGL, Test
include("regional_joule_fixture.jl")
@testset "Regional Joule power across two half-resistors" begin
    regional_joule_checks() do s,st
        TDGL.heat_step!(s,st)
        st.heat.θ
    end
end

@testset "QP graph with a cut, a grounded material and two grounded contacts" begin
    gr=Grid(8,6,4;dx=.4,dy=.5,dz=.6,buf=1); base=box_masks(gr)
    mat=ones(UInt8,size(base.f)); mat[gr.x1+3:end,:,:].=2
    mk=Masks(base.f,base.τx,base.τy,base.τz,base.τψ,nothing,mat)
    md(σ)=Model((Band(),Band()),[0. .1;.1 0.];κ=2.,σn=σ)
    mt=Stepper(md(1.),gr,mk;implicit=false,materials=[md(2.5)],threads=false).mt
    cond=trues(size(base.f)); hole=CartesianIndex(gr.x1+1,gr.y1+2,gr.z1+2); cond[hole]=false
    q=TDGL.QPExchange(md(1.),gr;ν=.1,conductor=true,mt,mk,cond,rates=[.1,Inf]); v=q.var
    xs=2:gr.Nx; ys=gr.y1:gr.y2+1; zs=gr.z1:gr.z2+1
    u=view(q.δ,xs,ys,zs)
    for I in CartesianIndices(u); u[I]=v.typ[I]==1 ? sin(.4I[1]+.7I[2]-.3I[3]) : 0.; end
    op=similar(q.S); TDGL._qp_apply_var!(op,u,v,1.)
    volform=prod(q.s)*sum(u.*op.*q.ps.wt)
    nodes=sum(q.ps.wt[i-1,j-first(ys)+1,k-first(zs)+1]*TDGL.qp_joule(q,i,j,k,gr) for i in xs,j in ys,k in zs)
    # The other half of each contact link lies outside the unknowns. Both
    # halves there carry the same material by continuation along x.
    ends=prod(q.s)/(2gr.dx^2)*sum(q.ps.wt[1,j,k]*(u[1,j,k]^2+2.5u[end,j,k]^2) for j in axes(u,2),k in axes(u,3))
    @test ends>0
    @test nodes+ends ≈ volform rtol=3e-14
    @test TDGL.qp_joule(q,Tuple(hole)...,gr)==0
    @test TDGL.qp_joule(q,gr.x1+3,gr.y1+1,gr.z1+1,gr)>0
end
