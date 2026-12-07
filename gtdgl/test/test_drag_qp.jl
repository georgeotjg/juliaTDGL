using Test, TDGL

@testset "Mixed-gradient conversion and energy" begin
    grid = Grid(7,6,5; dx=.5, dy=.4, dz=.6)
    for n in (2,3)
        bands = ntuple(b -> Band(g=1+.2b),n)
        coupling = [i == j ? 0. : .02*(-1)^(i+j) for i in 1:n,j in 1:n]
        exchange = n == 2 ? .1 : [i == j ? 0. : .1 for i in 1:n,j in 1:n]
        model = Model(bands,zeros(n,n);κ=2.)
        masks = box_masks(grid)
        st = Stepper(model,grid,masks; implicit=false, threads=false, rkl=false,
                     substeps=ntuple(_ -> 1,n), qp_exchange=exchange, drag=coupling)
        nodes = CartesianIndices((grid.x1+1:grid.x2,grid.y1+1:grid.y2,grid.z1+1:grid.z2))
        # With no Josephson coupling, distinct constant phases carry no gradient torque.
        s = initial_state(model,grid,masks,0.)
        for b in 1:n
            fill!(s.G[b],cis(.23b))
        end
        function torque(s,b,p)
            gr = grid
            stiff = ntuple(a -> TDGL.stiffness(bands[b],a),3)
            TDGL._conv(s.G,b,stiff,model.γ[b],st.dragν,s.Vx,s.Vy,s.Vz,masks.τx,masks.τy,masks.τz,
                       Tuple(p)...,inv(gr.dx^2),inv(gr.dy^2),inv(gr.dz^2))
        end
        @test maximum(abs(torque(s,b,p)) for p in nodes for b in 1:n) < 1e-12

        # Vary all independent phases. Their derivative must equal the QP torque
        # times the volume, including mixed gradients and the factor of two.
        direction(b,p) = sin(.5b*p[1]-.3p[2]+.4p[3])
        function texture(shift)
            state = deepcopy(s)
            for b in 1:n
                for p in nodes
                    x,y,z = Tuple(p)
                    state.G[b][p] = (.8+.05*cos(.4x+b*y))*cis(.2b+.11*cos(.6x-.3b*y+.9z)+shift*direction(b,p))
                end
                TDGL.ghosts!(state.G[b],state.Vx,state.Vy,state.Vz,grid)
            end
            state
        end
        base = texture(0.)
        expected = -2grid.dx*grid.dy*grid.dz*sum(torque(base,b,p)*direction(b,p) for p in nodes for b in 1:n)
        eps_theta = 2e-5
        slope = (free_energy(texture(eps_theta),st)-free_energy(texture(-eps_theta),st))/(2eps_theta)
        @test abs(slope-expected) < 1e-7
    end
end

@testset "Interband gradient stiffness along each spatial axis" begin
    grid = Grid(6,5,4; dx=.5)
    masks = box_masks(grid)
    make(bands, ν) = Stepper(Model(bands, zeros(length(bands),length(bands)); κ=2.),
                              grid, masks; drag=ν, implicit=false, threads=false)
    # The weak y-axis has g₂ = 1/4. Both signs have the bound |ν| ≤ 1/2.
    bands = (Band(), Band(m_axes=(1.,4.,1.)))
    for sign in (-1.,1.)
        @test make(bands, sign*.5).dragν[1][2] == sign*.5
        @test_throws ArgumentError make(bands, sign*.51)
    end
    # All 2×2 minors are positive, but the symmetric three-band mode has
    # stiffness 1 + 2ν < 0. Testing pairs alone misses this direction.
    three = (Band(), Band(), Band())
    coupling(v) = [i == j ? 0. : v for i in 1:3, j in 1:3]
    @test_throws ArgumentError make(three, coupling(-.6))
    @test make(three, coupling(-.4)).dragν[1][2] == -.4
    @test_throws ArgumentError make(bands, Inf)
end

@testset "Single-stage drag damps the shortest interior phase wave" begin
    g = Grid(10,8,8; dx=.5)
    md = Model((Band(),Band()),zeros(2,2); κ=2.)
    mk = box_masks(g)
    node = CartesianIndex(g.x1+4,g.y1+4,g.z1+4)
    for ν in (-.8,.8), scale in (.5,1.)
        st = Stepper(md,g,mk; drag=ν,dt_scale=scale,substeps=(1,1),threads=false)
        s = initial_state(md,g,mk,0.)
        for (band,G) in enumerate(s.G), i in CartesianIndices(G)
            polarization = band == 1 ? 1. : sign(ν)
            G[i] = 1 + im*1e-7*polarization*(-1)^sum(Tuple(i))
        end
        TDGL.update_bands!(s,st)
        gain = imag(s.F[1][node])/imag(s.G[1][node])
        @test abs(gain) < 1
        @test gain ≈ 1-st.dt*(1+abs(ν))*12/g.dx^2
        @test scale == .5 ? st.dt ≈ .0198 : st.limit == "coupled bands (Euler with drag)"
    end
end

@testset "Band shares sum to the current carried by active x links" begin
    g = Grid(8,6,4;dx=.5)
    md = Model((Band(m_axes=(2.,1.,1.)),Band()),zeros(2,2);κ=2.)
    st = Stepper(md,g,box_masks(g);drag=.2)
    s = initial_state(md,g,st.masks,0.)
    for b in 1:2, I in CartesianIndices(s.G[b])
        s.G[b][I] *= cis(.17b*I[1]+.033I[2])
    end
    TDGL.supercurrent!(s,st)
    i = g.x1+3
    expected = sum(s.Jx[i,j,k]*st.masks.τx[i,j,k] for j in g.y1:g.y2+1,k in g.z1:g.z2+1)*g.dy*g.dz/g.dx
    @test sum(band_currents(s,st;i)) ≈ expected rtol=1e-13
end

@testset "Frozen neighbour in a spatially varying rotating frame" begin
    G = (fill(1.0+0im,3,2,2), reshape(cis.(0.17 .* (1:12)),3,2,2))
    Ω = reshape(sin.(1:12),3,2,2)
    τ = .07
    framed = TDGL._frame_sources!(map(zero,G),G,1,Ω,τ)
    for i in 1:2
        U = cis(.4)
        transformed_link = U*cis((Ω[i+1]-Ω[i])*τ)
        @test transformed_link*framed[2][i+1]-framed[2][i] ≈ cis(-Ω[i]*τ)*(U*G[2][i+1]-G[2][i])
    end
end

@testset "Vacuum amplitudes carry zero condensation and link energy" begin
    g = Grid(40,12,12;dx=.5,buf=2)
    shape = joinpath(@__DIR__,"..","shapes","cable_notch_x.toml")
    mk = build_masks(GeomSpec(GEOM_MODE="CUSTOM",geom_file=shape),g)
    md = Model((Band(),),zeros(1,1);κ=2.)
    st = Stepper(md,g,mk;σvac=.25)
    s = initial_state(md,g,mk,0.)
    @test count(mk.vac)>0
    F0 = free_energy(s,st)
    s.G[1][mk.vac] .= 2+3im
    @test free_energy(s,st) == F0
end
