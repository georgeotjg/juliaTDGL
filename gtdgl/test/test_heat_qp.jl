using Test, TDGL
@testset "Intrinsic heat before the QP turn" begin
    gr=Grid(12,5,4;dx=.5); masks=box_masks(gr)
    inner=CartesianIndices((gr.x1+1:gr.x2,gr.y1+1:gr.y2,gr.z1+1:gr.z2))
    for kwt in (0.,2.), joule in (false,true)
        md=Model((Band(γkwt=kwt),Band(γkwt=kwt)),[0. .1;.1 0.];κ=2.)
        saved=[]
        for rate in (nothing,Inf,.1)
            hf=Heat(;D_T=0.,gamma_bath=0.,eta=1.,joule)
            st=Stepper(md,gr,masks;threads=false,heat=hf,qp_exchange=rate,rkl=false,substeps=(1,1))
            s=initial_state(md,gr,masks,0.)
            for p in inner, b in 1:2
                s.G[b][p]=sqrt(1.1)*cis((2b-3)*.02*cospi((p[1]-gr.x1-.5)/(gr.x2-gr.x1)))
            end
            for A in s.G; TDGL.ghosts!(A,s.Vx,s.Vy,s.Vz,gr); end
            # Independent read of the intrinsic interval, without running the heat update.
            probe=deepcopy(s); reference=deepcopy(st)
            reference.qpx===nothing || TDGL.qp_potential!(reference.qpx,probe,reference)
            TDGL.update_bands!(probe,reference)
            power=map(inner) do p
                intrinsic=sum(TDGL._band_heat(1.,kwt,probe.G[b][p],probe.F[b][p],inv(st.dt^2)) for b in 1:2)
                intrinsic + (joule && reference.qpx!==nothing ? TDGL.qp_joule(reference.qpx,Tuple(p)...,gr) : 0.)
            end
            step!(s,st;H=0.,HJ=0.)
            @test st.heat.θ[inner] ≈ st.dt*power rtol=1e-12
            if rate===nothing
                push!(saved,copy(st.heat.θ),copy.(s.G))
            elseif rate==Inf
                @test st.qpx===nothing && st.heat.θ==saved[1] && s.G==saved[2]
            else
                @test maximum(abs,st.qpx.δ)>1e-6
            end
        end
    end
end

@testset "Local instantaneous TDGL/KWT dissipation" begin
    phase = cis(.63)
    for γ in (0., 3.)
        band = Band(;Γ=1.7, γkwt=γ)
        ρ = .64
        ψ = sqrt(ρ) * phase
        weight = sqrt(1 + γ^2 * ρ)
        for (radial, tangential) in ((0.,0.), (.4,0.), (0.,-.7), (.4,-.7))
            v = (radial + im*tangential) * phase
            expected = band.Γ * (weight*radial^2 + tangential^2/weight)
            @test intrinsic_power(band, ψ, v) ≈ expected atol=1e-15
            @test intrinsic_power(band, ψ*phase, v*phase) ≈ expected atol=1e-15
            @test intrinsic_power(band, zero(ψ), v) ≈ band.Γ*abs2(v)
            dt = 1/16
            @test TDGL._band_heat(band.Γ,γ,ψ,ψ+dt*v,1/dt^2) ≈ expected atol=1e-14
        end
    end
end

include("thermal_diffusion_fixture.jl")
@testset "Isolated diffusion in the native step" begin
    diffusion_pair_checks() do s,st,n
        for _ in 1:n
            step!(s,st;H=0.,HJ=0.)
        end
    end
end
