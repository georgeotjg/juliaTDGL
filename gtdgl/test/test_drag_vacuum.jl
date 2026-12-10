using TDGL, Test, LinearAlgebra, Random
@testset "Cut-edge drag: gauge, energy, current and conversion" begin
    gr=Grid(9,8,6;dx=.5,dy=.3,dz=.125,buf=2)
    b=box_masks(gr); v=falses(size(b.f))
    v[gr.x1+3:gr.x1+5,gr.y1:gr.y1+3,gr.z1:gr.z2+1].=true
    mk=TDGL.sculpt!(TDGL.Masks(b.f,b.τx,b.τy,b.τz,b.τψ,v),gr)
    md=Model((Band(),Band(g=1.3)),[0. .02;.02 0.];κ=2.)
    st=Stepper(md,gr,mk;drag=.4,σvac=.1,implicit=false,rkl=false,substeps=(1,1),rotframe=false,threads=false)
    s=initial_state(md,gr,mk,0.)
    rng=MersenneTwister(14)
    for G in s.G
        G .*= (.85 .+ .05rand(rng,size(G))) .* cis.(.2randn(rng,size(G)))
        TDGL.ghosts!(G,s.Vx,s.Vy,s.Vz,gr)
        G[v].=0
    end
    TDGL.update_bands!(s,st)
    @test all(all(iszero,F[v]) for F in s.F)
    # Arbitrary node gauge, including faces and neighbouring vacuum.
    t=deepcopy(s);χ=randn(rng,size(v)); phase=cis.(χ)
    for G in t.G; G .*= phase;end
    for (axis,U) in enumerate((t.Vx,t.Vy,t.Vz))
        e=CartesianIndex(ntuple(a->a==axis ? 1 : 0,3))
        for I in CartesianIndices(U)
            U[I]*=phase[I]*conj(phase[I+e])
        end
    end
    TDGL.update_bands!(t,st)
    region=(gr.x1+1:gr.x2,gr.y1+1:gr.y2,gr.z1+1:gr.z2)
    @test maximum(maximum(abs.(t.F[b][region...].-s.F[b][region...].*phase[region...])) for b in 1:2)<2e-15
    @test isapprox(free_energy(s,st),free_energy(t,st);rtol=2e-15)
    TDGL.supercurrent!(s,st);TDGL.supercurrent!(t,st)
    @test maximum(maximum(abs.(A.-B)) for (A,B) in zip((s.Jx,s.Jy,s.Jz),(t.Jx,t.Jy,t.Jz)))<2e-15
    for (J,τ) in zip((s.Jx,s.Jy,s.Jz),(mk.τx,mk.τy,mk.τz))
        mask=view(τ,axes(J)...)
        @test maximum(abs,J[mask.==0])==0
    end
    # Force derivative at a node immediately next to the notch.
    I=CartesianIndex(gr.x1+2,gr.y1+2,gr.z1+2);dV=gr.dx*gr.dy*gr.dz
    for band in 1:2, direction in (1.0+0im,0.0+1im)
        eps=1e-5; plus=deepcopy(s);minus=deepcopy(s)
        plus.G[band][I]+=eps*direction;minus.G[band][I]-=eps*direction
        slope=(free_energy(plus,st)-free_energy(minus,st))/(2eps)
        expected=-2dV*md.bands[band].Γ*real(conj(direction)*(s.F[band][I]-s.G[band][I]))/st.dt
        @test isapprox(slope,expected;atol=3e-8,rtol=1e-7)
    end
    # The phase derivative gives exactly the conversion source used by QP.
    for band in 1:2
        stiff=ntuple(a->TDGL.stiffness(md.bands[band],a),3)
        torque=TDGL._conv(s.G,band,stiff,md.γ[band],st.dragν,s.Vx,s.Vy,s.Vz,mk.τx,mk.τy,mk.τz,
                         Tuple(I)...,1/gr.dx^2,1/gr.dy^2,1/gr.dz^2)
        eps=1e-5;plus=deepcopy(s);minus=deepcopy(s)
        plus.G[band][I]*=cis(eps);minus.G[band][I]*=cis(-eps)
        slope=(free_energy(plus,st)-free_energy(minus,st))/(2eps)
        @test isapprox(slope,-2dV*torque;atol=3e-8,rtol=1e-7)
    end
    # Link derivative gives the mixed current on an active interior edge.
    for (a,U) in enumerate((s.Vx,s.Vy,s.Vz))
        eps=1e-5;plus=deepcopy(s);minus=deepcopy(s)
        (plus.Vx,plus.Vy,plus.Vz)[a][I]*=cis(eps)
        (minus.Vx,minus.Vy,minus.Vz)[a][I]*=cis(-eps)
        slope=(free_energy(plus,st)-free_energy(minus,st))/(2eps)
        J=(s.Jx,s.Jy,s.Jz)[a][I];h=(gr.dx,gr.dy,gr.dz)[a]
        @test isapprox(slope,2dV*J/h^2;atol=3e-8,rtol=1e-7)
    end
    @test all(TDGL._drag_laplacian_bounds(gr,mk) .<= TDGL._drag_laplacian_bounds(gr,nothing))
end
