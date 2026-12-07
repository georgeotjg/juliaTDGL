using Test, Random, LinearAlgebra, TDGL

@testset "Orthorhombic magnetic increments" begin
    for h in ((.5,.5,.5), (.5,.4,.125)), pad in (1.,.23), fast in (false,true)
        gr = Grid(7,5,3; dx=h[1],dy=h[2],dz=h[3])
        md = Model((Band(),),zeros(1,1);κ=2.)
        mk = box_masks(gr)
        st = Stepper(md,gr,mk; implicit=true,σvac=pad,pcg_fast=fast,pcg_f32=fast,pcg_tol=1e-11)
        sp = st.imp isa TDGL.SepSolver ? st.imp : st.imp.sep
        ranges = (sp.rx,sp.ry,sp.rz)
        s = initial_state(md,gr,mk,0.)
        φ = (s.φx,s.φy,s.φz)
        rng = Xoshiro(124)
        for (a,r) in zip(φ,ranges)
            a[r...] .= randn(rng,length.(r))
        end
        b = deepcopy(φ)
        TDGL.implicit_curl!(s,st.imp)
        # Independent incidence construction. Accumulate C' C from each
        # interior plaquette and test the solved equation, including D.
        v = map(zero,φ)
        energy = 0.
        for (p,q) in ((1,2),(2,3),(3,1))
            ep = CartesianIndex(ntuple(i -> Int(i==p),3))
            eq = CartesianIndex(ntuple(i -> Int(i==q),3))
            for I in CartesianIndices(ntuple(i -> 2:((gr.Nx,gr.Ny,gr.Nz)[i] - Int(i==p || i==q)),3))
                curl = (φ[p][I]+φ[q][I+ep]-φ[p][I+eq]-φ[q][I])/(h[p]*h[q])
                energy += curl^2
                y = curl/(h[p]*h[q])
                v[p][I] += y; v[p][I+eq] -= y
                v[q][I+ep] += y; v[q][I] -= y
            end
        end
        diffusive = st.dt*md.κ^2/md.σn
        norm2 = 0.; work = 0.
        for a in 1:3
            r = ranges[a]
            x = view(φ[a],r...); rhs = view(b[a],r...)
            D = st.imp isa TDGL.SepSolver ? 1. : view(st.imp.D[a],r...)
            @test norm(D .* x .+ diffusive*h[a]^2 .* view(v[a],r...) .- rhs) < 1e-8*norm(rhs)
            norm2 += sum(D .* x.^2)/h[a]^2
            work += dot(rhs,x)/h[a]^2
        end
        @test work ≈ norm2+diffusive*energy rtol=1e-10
    end
end

@testset "Orthorhombic free-space impulse and flux" begin
    h = (.5,.4,.125); g = TDGL._ortho_green((6,6,6),h)
    at(n) = g[(abs.(n) .+ 1)...]
    lap(n) = sum((2at(n)-at(n .+ ntuple(j->Int(i==j),3))-at(n .- ntuple(j->Int(i==j),3)))/h[i]^2 for i in 1:3)
    @test lap((0,0,0)) ≈ 1 atol=5e-11
    @test maximum(abs(lap(Tuple(n))) for n in CartesianIndices((1:4,0:4,0:4))) < 5e-11
    @test sum(lap(Tuple(n)) for n in CartesianIndices((-3:3,-3:3,-3:3))) ≈ 1 atol=1e-10
    gr = Grid(7,5,3; dx=h[1],dy=h[2],dz=h[3])
    md = Model((Band(),),zeros(1,1);κ=2.)
    st = Stepper(md,gr,box_masks(gr); selffield_bc=:open)
    for c in 1:3
        foreach(a -> fill!(a,0),st.open.buf)
        st.open.buf[c][3,3,3] = 1
        TDGL._convolve!(st.open)
        @test st.open.θ[c][4,3,3] ≈ h[c]/md.κ^2 * at((1,0,0)) rtol=1e-10
    end
end
