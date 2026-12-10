using TDGL, Test, LinearAlgebra
@testset "QP islands require a relative-potential reference" begin
    gr = Grid(7,6,5;dx=.5,dy=.3,dz=.125)
    cond = falses(gr.Nx+1,gr.Ny+1,gr.Nz+1); cond[4:5,4:5,4:5] .= true
    ps = TDGL.QPSolve(gr,1:gr.Ny+1,1:gr.Nz+1,cond)
    x = Float64.(ps.cond); y = similar(x)
    TDGL._qp_apply!(y,x,ps,1.,0.,gr.dx,gr.dy,gr.dz)
    @test norm(y) == 0
    @test TDGL._wdot(x,x,ps.wt) > 0 # incompatible constant conversion source
    md = Model((Band(),Band()),zeros(2,2);κ=2.)
    @test_throws r"isolated conducting component" TDGL.QPExchange(md,gr;ν=0.,cond)
    q = TDGL.QPExchange(md,gr;ν=.1,cond)
    rhs = copy(x)
    TDGL._qp_cg!(rhs,q.ps,md.σn,q.λ0,gr.dx,gr.dy,gr.dz,
                (z,r)->TDGL._qp_sep!(z,r,q,q.T1,q.T2,q.λ0))
    @test maximum(abs.(rhs[x .> 0] .+ 1/q.λ0)) < 1e-8
    @test maximum(abs,rhs[x .== 0]) == 0
    cond[1:4,4,4] .= true # connect only this island to a reservoir
    @test TDGL.QPExchange(md,gr;ν=0.,cond).ν == 0
    cond[7,7,7] = true # a second disconnected island must still be checked
    @test_throws r"isolated conducting component" TDGL.QPExchange(md,gr;ν=0.,cond)
    md3 = Model((Band(),Band(),Band()),zeros(3,3);κ=2.)
    @test_throws r"isolated conducting component" TDGL.QPExchangeN(md3,gr;ν=zeros(3,3),cond)
    rates = [.0 .1 0.; .1 0. .2; 0. .2 0.]
    @test TDGL.QPExchangeN(md3,gr;ν=rates,cond) isa TDGL.QPExchangeN
    # Regional channels: an island may be anchored by a one-fluid node or by
    # exchange elsewhere in the same connected material, not in another island.
    typ = zeros(Int8,3,3,3); typ[2,2,2] = 1
    cx=zeros(4,3,3);cy=zeros(3,2,3);cz=zeros(3,3,2);λ=zeros(3,3,3)
    var = TDGL.QPVar(typ,cx,cy,cz,λ,ones(3,3,3))
    small = TDGL.QPSolve(Grid(2,2,2;dx=.5),1:3,1:3,nothing)
    @test size(small.r) == size(typ)
    @test_throws r"isolated conducting component" TDGL._qp_check_reference(small,0.,var)
    typ[3,2,2]=2;cx[3,2,2]=1
    @test TDGL._qp_check_reference(small,0.,var) === nothing
    cx[3,2,2]=0 # a nearby held node across a cut link is not a reference
    @test_throws r"isolated conducting component" TDGL._qp_check_reference(small,0.,var)
    λ[2,2,2]=1e-15
    @test TDGL._qp_check_reference(small,0.,var) === nothing
end

@testset "Long-wave Josephson conversion timestep" begin
    gr = Grid(48,6,4;dx=.5,dy=.4,dz=.25); mk = box_masks(gr)
    md = Model((Band(),Band()),[0. 8.;8. 0.];κ=2.)
    @test_throws r"relative-phase bound" Stepper(md,gr,mk;drag=.8,qp_exchange=0.,rotframe=true)
    gains = Float64[]
    for scale in (.002,.001)
        st = Stepper(md,gr,mk;drag=.8,qp_exchange=0.,rotframe=true,dt_scale=scale,threads=false)
        s = initial_state(md,gr,mk,0.)
        for b in 1:2,I in CartesianIndices(s.G[b])
            s.G[b][I]*=cis((b==1 ? 1 : -1)*1e-7*sinpi((I[1]-1)/gr.Nx))
        end
        box=(gr.x1+1:gr.x2,gr.y1+1:gr.y2,gr.z1+1:gr.z2)
        phase(s)=angle.(conj.(s.G[1][box...]).*s.G[2][box...])
        before = norm(phase(s))
        for _ in 1:round(Int,.002/scale);step!(s,st;H=0.,HJ=0.);end
        push!(gains,norm(phase(s))/before)
    end
    @test all(0 .< gains .< 1)
    @test abs(gains[1]-gains[2]) < .005
end
